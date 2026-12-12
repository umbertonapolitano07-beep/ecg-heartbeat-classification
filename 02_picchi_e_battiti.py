"""Secondo passo: leggi le annotazioni dei battiti e calcola la frequenza cardiaca."""
from collections import Counter

import numpy as np
import wfdb

record = wfdb.rdrecord("100", pn_dir="mitdb")
annotation = wfdb.rdann("100", "atr", pn_dir="mitdb")

fs = record.fs
samples = annotation.sample
symbols = annotation.symbol

print(f"Annotazioni totali: {len(symbols)}")
print("Tipi di battito (simbolo: conteggio):")
for symbol, count in Counter(symbols).most_common():
    print(f"  {symbol}: {count}")

# Intervalli tra battiti consecutivi (RR) in secondi
rr_seconds = np.diff(samples) / fs
bpm = 60 / rr_seconds
print(f"\nFrequenza cardiaca media: {np.mean(bpm):.1f} bpm")
print(f"Frequenza cardiaca mediana: {np.median(bpm):.1f} bpm")
