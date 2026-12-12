# ECG Heartbeat Classification with Machine Learning

First AI-in-medicine project by Umberto, first-year Biomedical Engineering student.
Goal: classify ECG heartbeats as normal or abnormal using the public MIT-BIH Arrhythmia Database (PhysioNet).

> Learning project only: this is not a diagnostic tool.

## What I did
1. `01_esplora_ecg.py` - Downloaded and plotted an ECG recording (record 100: 650,000 samples at 360 Hz, about 30 minutes).
2. `02_picchi_e_battiti.py` - Read expert beat annotations and computed heart rate (mean 75.9 bpm on record 100).
3. `03_estrai_battiti.py` - Extracted signal windows around each R peak from 8 records: 17,235 beats (11,949 normal, 5,286 abnormal), 180 samples each.
4. `04_addestra_modello.py` - Trained a Random Forest classifier (scikit-learn) with an 80/20 stratified split.

## Results
- Accuracy: 99%
- Abnormal-beat recall: 0.99 (1,042 of 1,057 abnormal beats detected)
- Confusion matrix: [[2387, 3], [15, 1042]]

## Key lesson: class imbalance
In record 100, abnormal beats were only 34 out of 2,273. A model predicting "always normal" would reach about 98% accuracy while learning nothing, which is why recall on the abnormal class matters more than raw accuracy.

## Limitation and next step
The random beat-level split includes beats from the same patients in train and test sets. The next step is an inter-patient evaluation: train on some records and test on completely unseen patients.

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate.bat   # Windows
pip install -r requirements.txt
python 01_esplora_ecg.py
python 02_picchi_e_battiti.py
python 03_estrai_battiti.py
python 04_addestra_modello.py
```
