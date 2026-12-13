"""Quinto passo: valutazione onesta su pazienti mai visti (inter-patient).

Finora train e test contenevano battiti degli stessi pazienti, quindi il 99%
era un po' "facile". Qui invece, a turno, ogni record fa da test e il modello
si addestra solo sugli altri 7: nessun battito del paziente di test e' mai
stato visto in addestramento.

Nota: battiti.npz non salva da quale record viene ogni battito, quindi questo
script riestrae le finestre tenendo anche il nome del record.
"""
import numpy as np
import wfdb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

RECORDS = ["100", "101", "103", "105", "106", "108", "109", "111"]
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ")
WINDOW_BEFORE = 90   # campioni prima del picco R (0.25 s a 360 Hz)
WINDOW_AFTER = 90    # campioni dopo il picco R

X, y, groups = [], [], []
for name in RECORDS:
    record = wfdb.rdrecord(name, pn_dir="mitdb")
    annotation = wfdb.rdann(name, "atr", pn_dir="mitdb")
    signal = record.p_signal[:, 0]
    kept = 0
    for sample, symbol in zip(annotation.sample, annotation.symbol):
        if symbol not in BEAT_SYMBOLS:
            continue
        start, end = sample - WINDOW_BEFORE, sample + WINDOW_AFTER
        if start < 0 or end > len(signal):
            continue
        X.append(signal[start:end])
        y.append(0 if symbol == "N" else 1)  # 0 = normale, 1 = anomalo
        groups.append(name)
        kept += 1
    print(f"Record {name}: {kept} battiti estratti")

X = np.array(X)
y = np.array(y)
groups = np.array(groups)
print(f"\nDataset: {X.shape[0]} battiti ({(y == 0).sum()} normali, {(y == 1).sum()} anomali)")

# Leave-one-record-out: ogni record, a turno, e' il paziente mai visto.
y_true_all, y_pred_all = [], []
for test_record in RECORDS:
    test_mask = groups == test_record
    model = RandomForestClassifier(
        n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=42
    )
    model.fit(X[~test_mask], y[~test_mask])
    y_pred = model.predict(X[test_mask])
    y_true = y[test_mask]
    y_true_all.extend(y_true)
    y_pred_all.extend(y_pred)
    abnormal = (y_true == 1).sum()
    found = ((y_true == 1) & (y_pred == 1)).sum()
    recall = found / abnormal if abnormal else float("nan")
    accuracy = (y_pred == y_true).mean()
    print(
        f"Test sul record {test_record} (mai visto): "
        f"accuratezza {accuracy:.1%}, anomali trovati {found}/{abnormal} "
        f"(recall {recall:.1%})"
    )

y_true_all = np.array(y_true_all)
y_pred_all = np.array(y_pred_all)
print("\n=== Risultato complessivo su pazienti mai visti ===")
print("Matrice di confusione (righe = vero, colonne = predetto):")
print(confusion_matrix(y_true_all, y_pred_all))
print(f"Accuratezza: {(y_pred_all == y_true_all).mean():.1%}")
abnormal = (y_true_all == 1).sum()
found = ((y_true_all == 1) & (y_pred_all == 1)).sum()
print(f"Recall sugli anomali: {found}/{abnormal} = {found / abnormal:.1%}")
print(
    "\nConfrontalo con il 99% dello split casuale: la differenza e' quanto "
    "il modello aveva imparato dai pazienti specifici invece che dai battiti."
)
