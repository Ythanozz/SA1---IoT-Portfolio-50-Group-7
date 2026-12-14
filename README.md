# SA1 – IoT Portfolio (50%) · Group 7

**Module:** Securing the Internet of Things (Future Education World) · CYS6002-20J · SEP-FC · TRI1 · 2026–2027
**Assessment:** SA1 – IoT Portfolio (50% of module mark)

Classifying and forecasting daily physical-activity level from smartwatch data (Samsung Health). A small set of classical models and two small deep-learning models (1D-CNN, LSTM) are trained on a public wearable dataset and tested, without re-fitting, on data collected by the group's own members.

---

## Contents

1. [Project overview](#1-project-overview)
2. [Repository contents](#2-repository-contents)
3. [Data](#3-data)
4. [Method](#4-method)
5. [Running the code](#5-running-the-code)
6. [Known limitations](#6-known-limitations)
7. [Missing files and open items](#7-missing-files-and-open-items)
8. [Appendix: raw export inventory](#8-appendix-raw-export-inventory)

---

## 1. Project overview

Group members exported their personal Samsung Health data (steps, active time, distance, speed, calories). The exports were cleaned, merged into one daily table and anonymised as `M1`–`M4`. Two questions are asked of that data:

| Task | Question | Input | Target |
|---|---|---|---|
| **Recognition** (`recog`) | What was *today's* activity level? | Active minutes, distance, calories, (optional) speed. **Steps are not used as input.** | Today's activity level |
| **Forecast** (`forecast`) | What will *tomorrow's* activity level be? | Past 7 days, including log-steps and day-of-week | Tomorrow's activity level |

Leaving steps out of the recognition features matters, because the label is derived directly from steps. Using steps as an input would leak the answer.

**Activity levels** (from daily steps):

| Label | Steps per day |
|---|---|
| `Sedentary` | < 5,000 |
| `Moderate` | 5,000 – 9,999 |
| `Active` | ≥ 10,000 |

**Design principle:** train on public data only; use the group data purely as an external test set. This checks whether a model learned from one person's wearable generalises to other people and devices.

```mermaid
flowchart LR
    A[Public Samsung Health data<br/>2024–2026] --> B[public_clean.csv]
    C[Member exports<br/>Samsung Health] --> D[group_clean_daily_anonymised.csv<br/>M1–M4]
    B --> E[Train / validate]
    E --> F[Fitted models]
    D --> G[External test sets]
    F --> G
    G --> H[results/*.csv]
```

---

## 2. Repository contents

```text
SA1 - IoT Portfolio (50_) Group 7/
├── README.md                                  Original one-line project title
├── group_clean_daily_anonymised.csv           Cleaned, anonymised group data (962 rows)
├── simple_models (3).py                       Classical ML models
├── deep_learning_models (3).py                1D-CNN / LSTM + baselines
├── archive.zip                                Public dataset: v1 and v2 CSVs
├── Alen-…zip      Josh-…zip      Mark-…zip    Raw Samsung Health exports,
├── Stephin-…zip   Ythan-…zip                  one archive per contributor
├── .gitattributes                             Line-ending normalisation
└── .git/                                      Single "Initial commit"
```

| File | Purpose |
|---|---|
| `simple_models (3).py` | Trains Logistic Regression, Decision Tree, Random Forest and k-NN on 14 public days; tests on each member and pooled. |
| `deep_learning_models (3).py` | Builds 7-day windows, trains 1D-CNN / 1D-CNN (flatten) / LSTM, and compares them with baselines. Command-line driven. |
| `group_clean_daily_anonymised.csv` | One row per member per day. The only group file intended for sharing. |
| `archive.zip` | Public dataset (`samsung health data v1.csv`, `Samsung Health Data v2.csv`). |
| `<Name>-…-001.zip` | Raw per-person Samsung Health exports. **Contain personal data; do not publish.** |

> The two Python files carry a ` (3)` suffix from the download. Rename them to `simple_models.py` and `deep_learning_models.py` for cleaner commands.

---

## 3. Data

### 3.1 Public training data

Source: `archive.zip` → two CSV files from one person's Samsung Health export.

| File | Rows | Date range |
|---|---|---|
| `samsung health data v1.csv` | 1,137 | 31 Aug 2024 – 22 Mar 2026 |
| `Samsung Health Data v2.csv` | 1,253 | 31 Aug 2024 – 19 May 2026 |

Columns: `time` (`DD/MM/YYYY`), `total_steps`, `walk_step_count`, `run_step_count`, `active_time` (**milliseconds**), `distance` (m), `speed` (m/s), `burn_calories` (kcal).

Quality notes:

- Almost every date appears **twice** in both files. In `v2`, 566 of the 626 repeated dates are exact duplicate rows and the other 60 differ in at least one value; in `v1`, 519 of 568 are exact duplicates. `v2` has 627 unique dates and `v1` has 569.
- The first row (31 Aug 2024) duplicates the next day's values. The scripts drop it by filtering to `date >= 2024-09-01`.
- Mean daily steps are about **7,150**, with a median of about 6,200 and a maximum of 25,453.

The scripts read a derived file, `public_clean.csv`, which has `date`, `total_steps`, `active_min`, `distance`, `speed`, `burn_calories`. This file is **not in the zip** (see [section 7](#7-missing-files-and-open-items)).

### 3.2 Group data (cleaned and anonymised)

File: `group_clean_daily_anonymised.csv` · **962 rows**, no missing values, no duplicate member-days.

| Column | Type | Unit | Description |
|---|---|---|---|
| `member` | string | – | Anonymised ID: `M1`–`M4` |
| `date` | date | ISO `YYYY-MM-DD` | Calendar day |
| `total_steps` | int | steps | Daily step count |
| `active_min` | float | minutes | Daily active time |
| `distance` | float | metres | Daily distance |
| `speed` | float | m/s | Average speed |
| `burn_calories` | float | kcal | Calories burned |
| `label` | string | – | `Sedentary` / `Moderate` / `Active` (from steps) |

**Per-member summary**

| Member | Days | Period | Gaps | Mean steps | Median steps | Max steps | Sedentary | Moderate | Active |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| M1 | 16 | 26 Oct – 10 Nov 2026 | 0 | 6,213 | 6,157 | 14,467 | 6 | 7 | 3 |
| M2 | 16 | 26 Oct – 10 Nov 2026 | 0 | 5,055 | 5,336 | 10,997 | 8 | 6 | 2 |
| M3 | 540 | 20 May 2025 – 11 Nov 2026 | 1 | 2,309 | 706 | 24,151 | 447 | 83 | 10 |
| M4 | 390 | 16 Oct 2025 – 9 Nov 2026 | 0 | 778 | 330 | 5,793 | 389 | 1 | 0 |
| **All** | **962** | | | **1,799** | **533** | **24,151** | **850** | **97** | **15** |

**Pooled feature distribution**

| Feature | Mean | Median | Min | Max |
|---|---:|---:|---:|---:|
| `total_steps` | 1,799 | 533 | 6 | 24,151 |
| `active_min` | 16.5 | 5.3 | 0.02 | 204.4 |
| `distance` (m) | 1,421 | 421 | 4.2 | 20,651 |
| `speed` (m/s) | 1.39 | 1.38 | 0.46 | 6.94 |
| `burn_calories` (kcal) | 61.2 | 19.2 | 0.19 | 883.3 |

**Class balance (pooled):** Sedentary 88.4% · Moderate 10.1% · Active 1.6%. A model that always predicts `Sedentary` scores about **88% accuracy**, so accuracy alone is misleading here (see [section 4.3](#43-evaluation-metrics)).

### 3.3 Raw member exports

Each contributor supplied a Samsung Health export (files named `com.samsung.shealth.*` and `com.samsung.health.*`). The tables used for cleaning are the daily ones: `activity.day_summary`, `calories_burned.details`, `step_daily_trend` and `tracker.pedometer_day_summary`. A full inventory is in the [appendix](#8-appendix-raw-export-inventory).

### 3.4 Privacy and handling

- Raw exports include `user_profile`, `device_profile` and fine-grained `pedometer_step_count` records. They are personal data and should stay out of any public repository or submission.
- Share only `group_clean_daily_anonymised.csv`. The mapping from `M1`–`M4` to real people is intentionally not recorded here.
- Dates in the anonymised file are still exact. Together with other context they could help re-identify a person, which is worth a sentence in the portfolio's security and privacy discussion.

---

## 4. Method

### 4.1 Simple models (`simple_models (3).py`)

Trained on **14 public days (1–14 Sep 2024)**. Features: `active_min`, `distance`, `speed`, `burn_calories`.

| Model | Configuration |
|---|---|
| Logistic Regression | `StandardScaler` → LR, `max_iter=1000` |
| Decision Tree | `max_depth=3` |
| Random Forest | 200 trees |
| k-NN | `StandardScaler` → k = 3 |

Two evaluations:

1. **Public sanity check:** leave-one-day-out cross-validation on the 14 days.
2. **External test:** fit once on the 14 days; predict M1, M2, M3, M4 and the pooled group with no re-fitting.

Each result row reports `accuracy`, `macro_f1` and `majority_baseline`, and is written to `results/simple_model_results.csv`.

### 4.2 Deep-learning models (`deep_learning_models (3).py`)

**Windows:** 7 consecutive days. Windows that span a missing day are skipped.

| Task | Window ends on | Features per day | Predicts |
|---|---|---|---|
| `recog` | The day being classified | `active_min`, `distance`, `burn_calories`, optional `speed` | That day's level |
| `forecast` | The day before the target | log(1 + steps), `active_min`, `distance`, `burn_calories`, optional `speed`, `sin/cos` of day-of-week | The next day's level |

**Split:** time-ordered, never shuffled.

- The first 75% of public windows form train + validation, and the last 25% form the public test set.
- A **7-window gap** separates train from test so overlapping windows do not leak.
- The last 15% of the training portion is held out for validation.
- A `StandardScaler` is fitted on training data only.
- External test sets: **M3** (long history) and **M1 + M2** (combined, 16 days each). **M4 is not used** in this script.

**Architectures** (all small, 3-class softmax output, dropout 0.3):

| Key | Model | Layers |
|---|---|---|
| `cnn` | 1D-CNN | Conv1D(16, 3) → Conv1D(16, 3) → GlobalAveragePooling |
| `cnnflat` | 1D-CNN (flatten head) | Conv1D(16, 3) → Conv1D(16, 3) → Flatten (keeps day order) |
| `lstm` | LSTM | LSTM(16) |

**Training:** Adam, sparse categorical cross-entropy, up to 200 epochs, batch size 32, early stopping (patience 15, best weights restored), and **class weights** to offset rare `Active` days. Each deep model is repeated over several seeds (default 5).

**Baselines** (`--model baselines`):

| Task | Baselines |
|---|---|
| `recog` | Majority class; Logistic Regression and Random Forest on *today only*; the same two on the *7-day window* |
| `forecast` | Majority class; **Persistence** (tomorrow = today); Logistic Regression and Random Forest on the 7-day window (class-balanced) |

### 4.3 Evaluation metrics

| Metric | Why it is used |
|---|---|
| Accuracy | Easy to read, but inflated by class imbalance |
| **Macro-F1** | Averages F1 across the three classes equally, so rare classes count |
| **Active recall** | How many truly active days are caught. `NaN` when a test set has none |
| Majority baseline | The score of always predicting the most common class. Any useful model must beat it |

---

## 5. Running the code

### 5.1 Requirements

- Python 3.9+
- `numpy`, `pandas`, `scikit-learn`, `tensorflow` (the deep-learning script only)

```bash
pip install numpy pandas scikit-learn tensorflow
```

### 5.2 Prepare the folder

Place these side by side in one working directory:

```text
public_clean.csv                      (see section 7)
group_clean_daily_anonymised.csv
simple_models.py
deep_learning_models.py
results/                              (create it: mkdir results)
```

### 5.3 Simple models

```bash
mkdir -p results
python simple_models.py
```

Prints an accuracy table (test set × model) and writes `results/simple_model_results.csv`.

### 5.4 Deep-learning models

```bash
python deep_learning_models.py --task recog --features speed --model lstm --seeds 5
```

| Argument | Values | Meaning |
|---|---|---|
| `--task` | `recog`, `forecast` | Classify today, or predict tomorrow |
| `--features` | `speed`, `nospeed` | Include or drop the pace channel |
| `--model` | `baselines`, `cnn`, `cnnflat`, `lstm` | What to run |
| `--seeds` | integer, default `5` | Repetitions for deep models |
| `--out` | path, default `results` | Output folder |

Each run writes `results/dl_<task>_<features>_<model>.csv` and prints mean accuracy, macro-F1 and Active recall per test set.

**Run the full grid:**

```bash
for task in recog forecast; do
  for feat in speed nospeed; do
    for model in baselines cnn cnnflat lstm; do
      python deep_learning_models.py --task $task --features $feat --model $model --seeds 5
    done
  done
done
```

That is 16 runs. Results can then be compared across tasks, feature sets and models.

---

## 6. Known limitations

1. **Tiny simple-model training set.** The classical models see only 14 days from one person.
2. **Strong class imbalance in the group data.** 88% of days are Sedentary and only 15 days are Active. M4 has one non-Sedentary day in 390, so per-member accuracy there says very little. Read results against `majority_baseline` and macro-F1.
3. **Domain shift.** The public person averages about 7,150 steps a day. The group averages about 1,800. Models are tested on people who behave very differently from the training data, which is deliberate but makes scores harder to interpret.
4. **Short M1 and M2 series.** Sixteen days each is too few for 7-day-window statistics. They are pooled as `M1+M2` in the deep-learning script.
5. **Possible artefacts.** The pooled maximum speed of 6.94 m/s is implausible for walking and probably comes from very short activity bursts. Check whether such rows should be filtered.
6. **Public data are duplicated** (almost every date appears twice, and some pairs disagree) and the cleaning step is not documented.
7. **Unit mismatch to watch.** Public `active_time` is in milliseconds, while the cleaned files use `active_min`. Confirm the conversion in `public_clean.csv`.
8. **Label from steps.** `label` is a deterministic function of steps. Strong recognition accuracy shows that other sensor channels track steps, not that activity was detected independently.

---

## 7. Missing files and open items

| Item | Status | Needed for |
|---|---|---|
| `public_clean.csv` | Not in the zip. Presumably built from `archive.zip` | Both scripts |
| `results/` folder and result CSVs | Not included. Scripts expect `results/` to exist (`simple_models` does not create it) | Reporting |
| Cleaning / merging script or notebook | Not included | Reproducibility of `group_clean_daily_anonymised.csv` |
| `requirements.txt` | Not included | Environment setup |
| Five raw exports vs four anonymised members | The cleaned file has `M1`–`M4`. Confirm which export was left out and why | Method write-up |
| Provenance of one raw file | One file in the raw exports has a name indicating it was generated with an external AI tool and uses placeholder IDs rather than device UUIDs | Data integrity. Confirm it is genuine export data before relying on it |
| Report and discussion | Not in the repository | Portfolio submission |

---

## 8. Appendix: raw export inventory

Samsung Health exports are CSV files with a metadata line first and the column header on line two. Each table is named `com.samsung.shealth.<table>.<export-id>.csv`.

| Table | What it holds | Present for |
|---|---|---|
| `activity.day_summary` | Daily activity summary | All five |
| `calories_burned.details` | Daily calories | All five |
| `step_daily_trend` | Daily step trend | All five |
| `tracker.pedometer_day_summary` | Daily pedometer totals (steps, distance, speed, active time) | Four of five |
| `tracker.pedometer_step_count` | Fine-grained step records | Three of five |
| `exercise` | Logged workouts | Two of five |
| `badge`, `best_records`, `report` | Achievements and records | Partial |
| `tracker.floors_day_summary` | Floors climbed | Two of five |
| `preferences`, `service_preferences`, `social.service_status` | App settings | Partial |
| `user_profile`, `device_profile` | **Personal and device details** | Partial. Handle with care |

| Contributor export | Files | Notes |
|---|---:|---|
| Alen | 15 | Most complete export, with exercise logs |
| Josh | 9 | Includes fine-grained step records |
| Mark | 13 | Includes step records, floors and best records |
| Stephin | 4 | Daily tables only |
| Ythan | 4 | Daily tables plus exercise; the step-trend file has a non-standard name |
