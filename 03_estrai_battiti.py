"""Terzo passo: estrai finestre di segnale intorno a ogni battito da piu' record."""
import numpy as np
import wfdb

RECORDS = ["100", "101", "103", "105", "106", "108", "109", "111"]
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ")
WINDOW_BEFORE = 90   # campioni prima del picco R (0.25 s a 360 Hz)
WINDOW_AFTER = 90    # campioni dopo il picco R

X, y = [], []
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
        kept += 1
    print(f"Record {name}: {kept} battiti estratti")

X = np.array(X)
y = np.array(y)
print(f"\nDataset: {X.shape[0]} battiti, {X.shape[1]} campioni ciascuno")
print(f"Normali: {(y == 0).sum()}, anomali: {(y == 1).sum()}")
np.savez("battiti.npz", X=X, y=y)
print("Salvato in battiti.npz")
