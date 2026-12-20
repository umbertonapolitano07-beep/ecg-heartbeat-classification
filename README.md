# ECG Heartbeat Classification with Machine Learning

First AI-in-medicine project by Umberto, first-year Biomedical Engineering student at Politecnico di Milano.
Goal: classify ECG heartbeats as normal or abnormal using the public MIT-BIH Arrhythmia Database (PhysioNet).

> Learning project only: this is not a diagnostic tool.

## What I did
1. `01_esplora_ecg.py` - Downloaded and plotted an ECG recording (record 100: 650,000 samples at 360 Hz, about 30 minutes).
2. `02_picchi_e_battiti.py` - Read expert beat annotations and computed heart rate (mean 75.9 bpm on record 100).
3. `03_estrai_battiti.py` - Extracted signal windows around each R peak from 8 records: 17,235 beats (11,949 normal, 5,286 abnormal), 180 samples each.
4. `04_addestra_modello.py` - Trained a Random Forest classifier (scikit-learn) with an 80/20 stratified split.
5. `05_valutazione_pazienti_nuovi.py` - Ran an inter-patient evaluation: leave-one-record-out, so the model is always tested on a patient it has never seen.

## Results

| Evaluation | Accuracy | Abnormal-beat recall |
|---|---:|---:|
| Random beat-level split (same patients in train and test) | 99% | 0.99 (1,042 of 1,057 abnormal beats detected) |
| Leave-one-patient-out (unseen patients) | 74.4% | 53.2% (2,812 of 5,286 abnormal beats detected) |

Confusion matrix, random split: `[[2387, 3], [15, 1042]]`

Confusion matrix, leave-one-patient-out: `[[10006, 1943], [2474, 2812]]`

## Key lessons

### Class imbalance
In record 100, abnormal beats were only 34 out of 2,273. A model predicting "always normal" would reach about 98% accuracy while learning nothing, which is why recall on the abnormal class matters more than raw accuracy.

### A great-looking number can hide patient leakage
The 99% came from a random beat-level split: beats from the same patients were in both train and test, so the model could partly recognise the patients instead of abnormality in general. Most "abnormal" beats in this dataset come from just two records (109 and 111) and are left bundle branch block beats — about 87% of all abnormal beats. On unseen patients, accuracy dropped to 74.4% and abnormal recall to 53.2%. In medical AI, how you split the data matters as much as the model.

## Limitation and next step
This project uses only 8 records and a binary normal/abnormal label, and the abnormal class is dominated by left bundle branch block beats from two patients. Next steps: use more records, separate the abnormal classes instead of grouping them together, and add features that generalise across patients (for example RR-interval features and per-record normalisation).

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate.bat   # Windows
pip install -r requirements.txt
python 01_esplora_ecg.py
python 02_picchi_e_battiti.py
python 03_estrai_battiti.py
python 04_addestra_modello.py
python 05_valutazione_pazienti_nuovi.py
```

## CardioScope
[Open CardioScope](cardioscope/index.html), an in-browser ECG viewer for CSV/TXT files. Data is processed locally in your browser; this tool is not for diagnosis.
