"""Quarto passo: addestra un modello Random Forest per classificare i battiti."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

data = np.load("battiti.npz")
X, y = data["X"], data["y"]
print(f"Dataset: {X.shape[0]} battiti ({(y == 0).sum()} normali, {(y == 1).sum()} anomali)")

# 80% per addestrare, 20% per valutare su dati mai visti dal modello
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("\nMatrice di confusione (righe = vero, colonne = predetto):")
print(confusion_matrix(y_test, y_pred))
print("\nReport:")
print(classification_report(y_test, y_pred, target_names=["normale", "anomalo"]))
