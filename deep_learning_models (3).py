"""Deep learning (1D-CNN, LSTM) vs simple baselines on 7-day windows of daily data.

Models are trained on public data only. Group data is used as external test sets.
  --task recog     recognise TODAY's activity level (steps not used as input)
  --task forecast  predict TOMORROW's activity level
  --features       speed | nospeed (include or drop the pace channel)
  --model          baselines | lstm | cnn | cnnflat

Example: python deep_learning_models.py --task recog --features speed --model lstm --seeds 5
"""

import os
import argparse
import warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score


# 1. Settings
# 7-day windows. Classes: 0 Sedentary, 1 Moderate, 2 Active.
WINDOW = 7
GAP = WINDOW                                                 # gap between train and test windows
level = lambda steps: np.digitize(steps, [5000, 10000])      # 0 Sedentary, 1 Moderate, 2 Active


# 2. Build windows
# `recog`: classify the last day of the window. `forecast`: predict the day after it.
def make_windows(df, task, use_speed):
    """Return (X, y, last): 7-day windows, the label to predict, and the previous day's label."""
    df = df.sort_values('date').reset_index(drop=True)
    y = level(df.total_steps.values)
    dates = pd.to_datetime(df.date).values
    run = np.r_[0, np.cumsum(np.diff(dates).astype('timedelta64[D]').astype(int) != 1)]   # id of each unbroken run of days
    X_list, y_list, last_list = [], [], []

    if task == 'recog':                                      # window ends on the day we classify
        cols = ['active_min', 'distance', 'burn_calories'] + (['speed'] if use_speed else [])
        X = df[cols].values.astype('float32')
        for i in range(WINDOW - 1, len(df)):
            if run[i - WINDOW + 1] == run[i]:                # skip windows that span a missing day
                X_list.append(X[i - WINDOW + 1:i + 1]); y_list.append(y[i]); last_list.append(y[i])
    else:                                                    # window ends the day before the target
        dow = pd.to_datetime(df.date).dt.dayofweek
        feats = pd.DataFrame({'steps': np.log1p(df.total_steps), 'active_min': df.active_min,
                              'distance': df.distance, 'burn_calories': df.burn_calories})
        if use_speed:
            feats['speed'] = df.speed
        feats['dow_sin'] = np.sin(2 * np.pi * dow / 7)
        feats['dow_cos'] = np.cos(2 * np.pi * dow / 7)
        X = feats.values.astype('float32')
        for i in range(WINDOW, len(df)):
            if run[i - WINDOW] == run[i]:
                X_list.append(X[i - WINDOW:i]); y_list.append(y[i]); last_list.append(y[i - 1])
    return np.array(X_list), np.array(y_list), np.array(last_list)


# 3. Train / val / test split
# By time, not shuffled. A 7-window gap keeps train and test days apart.
def build_task(task, use_speed, public='public_clean.csv', group='group_clean_daily_anonymised.csv'):
    pub = pd.read_csv(public, parse_dates=['date'])
    pub = pub[pub.date >= '2024-09-01'].reset_index(drop=True)          # first row is a duplicate of the next day
    grp = pd.read_csv(group, parse_dates=['date'])

    X, y, last = make_windows(pub, task, use_speed)
    n = len(y)
    test_start = int(n * 0.75)                                          # time-ordered split: train, validation, test
    train_end = test_start - GAP
    val_start = int(train_end * 0.85)
    train = (X[:val_start], y[:val_start])
    val = (X[val_start:train_end], y[val_start:train_end])

    tests = {'Public test (last 25%)': (X[test_start:], y[test_start:], last[test_start:])}
    tests['M3'] = make_windows(grp[grp.member == 'M3'], task, use_speed)
    short = [make_windows(grp[grp.member == m], task, use_speed) for m in ['M1', 'M2']]
    tests['M1+M2'] = tuple(np.concatenate([s[i] for s in short]) for i in range(3))
    return train, val, tests


# 4. Scaling
# Scaler is fitted on train only.
def scale_fit(X):
    return StandardScaler().fit(X.reshape(-1, X.shape[2]))

def scale(scaler, X):
    return scaler.transform(X.reshape(-1, X.shape[2])).reshape(X.shape).astype('float32')


# 5. Models
# CNN (average pool), CNN (flatten), LSTM. All small.
def cnn(n_features, seed):
    tf.keras.utils.set_random_seed(seed)
    L = tf.keras.layers
    return tf.keras.Sequential([L.Input((WINDOW, n_features)),
                                L.Conv1D(16, 3, activation='relu'), L.Conv1D(16, 3, activation='relu'),
                                L.GlobalAveragePooling1D(), L.Dropout(0.3), L.Dense(3, activation='softmax')])

def cnn_flat(n_features, seed):                                 # flatten keeps the order of the days
    tf.keras.utils.set_random_seed(seed)
    L = tf.keras.layers
    return tf.keras.Sequential([L.Input((WINDOW, n_features)),
                                L.Conv1D(16, 3, activation='relu'), L.Conv1D(16, 3, activation='relu'),
                                L.Flatten(), L.Dropout(0.3), L.Dense(3, activation='softmax')])

def lstm(n_features, seed):
    tf.keras.utils.set_random_seed(seed)
    L = tf.keras.layers
    return tf.keras.Sequential([L.Input((WINDOW, n_features)),
                                L.LSTM(16), L.Dropout(0.3), L.Dense(3, activation='softmax')])

MODELS = {'cnn': ('1D-CNN', cnn), 'cnnflat': ('1D-CNN (flatten head)', cnn_flat), 'lstm': ('LSTM', lstm)}


# 6. Training and scoring
# Class weights for rare Active days, early stopping. Metrics: accuracy, macro-F1, Active recall.
def train_model(build, X_train, y_train, X_val, y_val, seed):
    model = build(X_train.shape[2], seed)
    model.compile('adam', 'sparse_categorical_crossentropy')
    weights = len(y_train) / (3 * np.maximum(np.bincount(y_train, minlength=3), 1))   # Active days are rare
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=200, batch_size=32, verbose=0,
              class_weight={i: float(w) for i, w in enumerate(weights)},
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)])
    return model

def score(y, pred):
    active_recall = recall_score(y, pred, labels=[2], average=None, zero_division=0)[0] if (y == 2).any() else np.nan
    return dict(acc=accuracy_score(y, pred),
                f1=f1_score(y, pred, average='macro', labels=[0, 1, 2], zero_division=0),
                rec_act=active_recall)


# 7. Run
# Baselines or a deep model, then save results to CSV.
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--task', choices=['recog', 'forecast'], required=True)
    p.add_argument('--features', choices=['speed', 'nospeed'], required=True)
    p.add_argument('--model', choices=['baselines', 'cnn', 'cnnflat', 'lstm'], required=True)
    p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--out', default='results')
    args = p.parse_args()

    use_speed = args.features == 'speed'
    tag = 'with speed' if use_speed else 'no speed'
    (X_train, y_train), (X_val, y_val), tests = build_task(args.task, use_speed)
    scaler = scale_fit(X_train)
    S = lambda X: scale(scaler, X)
    flat = lambda X: S(X).reshape(len(X), -1)
    print(f'{args.task} | {tag} | train {len(y_train)} val {len(y_val)} | ' +
          ' | '.join(f'{k}: {len(v[1])}' for k, v in tests.items()))

    rows = []
    if args.model == 'baselines':
        majority = np.bincount(y_train).argmax()
        balance = 'balanced' if args.task == 'forecast' else None
        lr_win = LogisticRegression(max_iter=2000, class_weight=balance, random_state=0).fit(flat(X_train), y_train)
        rf_win = RandomForestClassifier(300, class_weight=balance, random_state=0).fit(flat(X_train), y_train)
        baselines = {'Majority class': lambda X, last: np.full(len(X), majority)}
        if args.task == 'forecast':
            baselines['Persistence (tomorrow = today)'] = lambda X, last: last
            baselines['Logistic Regression'] = lambda X, last: lr_win.predict(flat(X))
            baselines['Random Forest'] = lambda X, last: rf_win.predict(flat(X))
        else:
            today = lambda X: S(X)[:, -1, :]                     # only the last day of each window
            lr_today = LogisticRegression(max_iter=2000, random_state=0).fit(today(X_train), y_train)
            rf_today = RandomForestClassifier(300, random_state=0).fit(today(X_train), y_train)
            baselines['Logistic Regression (today only)'] = lambda X, last: lr_today.predict(today(X))
            baselines['Random Forest (today only)'] = lambda X, last: rf_today.predict(today(X))
            baselines['Logistic Regression (7-day window)'] = lambda X, last: lr_win.predict(flat(X))
            baselines['Random Forest (7-day window)'] = lambda X, last: rf_win.predict(flat(X))
        for name, predict in baselines.items():
            for test_name, (X, y, last) in tests.items():
                rows.append(dict(task=args.task, features=tag, model=name, set=test_name, seed=-1, n=len(y),
                                 **score(y, predict(X, last))))
    else:
        name, build = MODELS[args.model]
        for seed in range(args.seeds):
            model = train_model(build, S(X_train), y_train, S(X_val), y_val, seed)
            for test_name, (X, y, last) in tests.items():
                pred = model.predict(S(X), verbose=0).argmax(1)
                rows.append(dict(task=args.task, features=tag, model=name, set=test_name, seed=seed, n=len(y),
                                 **score(y, pred)))

    os.makedirs(args.out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(f'{args.out}/dl_{args.task}_{args.features}_{args.model}.csv', index=False)
    print(df.groupby(['set', 'model'])[['acc', 'f1', 'rec_act']].mean().round(3).to_string())
