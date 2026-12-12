"""Primo passo: scarica un tracciato ECG dal dataset MIT-BIH e visualizzalo."""
import matplotlib.pyplot as plt
import wfdb

# Scarica il record 100 del dataset MIT-BIH da PhysioNet
record = wfdb.rdrecord("100", pn_dir="mitdb")
signal = record.p_signal[:, 0]  # primo canale
fs = record.fs  # frequenza di campionamento (Hz)

print(f"Campioni: {len(signal)}")
print(f"Frequenza di campionamento: {fs} Hz")
print(f"Durata: {len(signal) / fs:.1f} secondi")

# Visualizza i primi 10 secondi
seconds = 10
plt.figure(figsize=(12, 4))
plt.plot(signal[: seconds * fs])
plt.title("ECG - record 100 MIT-BIH (primi 10 secondi)")
plt.xlabel("Campioni")
plt.ylabel("Ampiezza (mV)")
plt.tight_layout()
plt.savefig("ecg_record_100.png", dpi=150)
print("Grafico salvato in ecg_record_100.png")
