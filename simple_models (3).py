"""Simple models: train on 14 public days, test on each member's data.

Label: activity level from daily steps. Steps are not used as a feature (avoids label leakage).
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score


# 1. Settings
# Label = steps band. Features = the 4 channels that are not steps. 4 small models.
SEED = 42
LEVELS = ['Sedentary', 'Moderate', 'Active']                      # <5,000 | 5,000-9,999 | 10,000+ steps
FEATURES = ['active_min', 'distance', 'speed', 'burn_calories']


def level(steps):
    return pd.cut(steps, [-np.inf, 5000, 10000, np.inf], right=False, labels=LEVELS).astype(str)


def make_models():
    return {
        'Logistic Regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
        'Decision Tree': DecisionTreeClassifier(max_depth=3, random_state=SEED),
        'Random Forest': RandomForestClassifier(n_estimators=200, random_state=SEED),
        'k-NN (k=3)': make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3)),
    }


# 2. Load data
# 14-day public training slice (1-14 Sep 2024)
pub = pd.read_csv('public_clean.csv', parse_dates=['date'])
pub = pub[(pub.date >= '2024-09-01') & (pub.date < '2024-09-15')].reset_index(drop=True)
assert len(pub) == 14
pub['label'] = level(pub.total_steps)

# group data (anonymised member IDs M1-M4)
grp = pd.read_csv('group_clean_daily_anonymised.csv', parse_dates=['date'])
grp['label'] = level(grp.total_steps)

rows = []


# 3. Check on public data
# Leave-one-day-out: each day is predicted by a model trained on the other 13.
# 1) quick check on the public data: leave one day out
for name, model in make_models().items():
    pred = cross_val_predict(model, pub[FEATURES], pub.label, cv=LeaveOneOut())
    rows.append(dict(test='Public 14 days (leave-one-out)', days=14, model=name,
                     accuracy=accuracy_score(pub.label, pred),
                     macro_f1=f1_score(pub.label, pred, average='macro'),
                     majority_baseline=pub.label.value_counts(normalize=True).max()))


# 4. Test on group members
# Fit once on the 14 days, predict each member with no re-fitting.
# 2) train once on the public slice, test on each member (no re-fitting)
fitted = {name: model.fit(pub[FEATURES], pub.label) for name, model in make_models().items()}
tests = {m: grp[grp.member == m] for m in ['M1', 'M2', 'M3', 'M4']}
tests['Pooled (M1-M4)'] = grp

for test_name, data in tests.items():
    for name, model in fitted.items():
        pred = model.predict(data[FEATURES])
        rows.append(dict(test=test_name, days=len(data), model=name,
                         accuracy=accuracy_score(data.label, pred),
                         macro_f1=f1_score(data.label, pred, average='macro'),
                         majority_baseline=data.label.value_counts(normalize=True).max()))


# 5. Results
# Compare accuracy with `majority_baseline` and `macro_f1`.
results = pd.DataFrame(rows).round(3)
results.to_csv('results/simple_model_results.csv', index=False)
print(results.pivot(index='test', columns='model', values='accuracy').to_string())
