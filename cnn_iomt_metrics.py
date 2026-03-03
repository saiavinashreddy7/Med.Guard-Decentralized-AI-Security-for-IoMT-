"""
1D-CNN for IoMT MedSec-25 dataset + performance metrics.

- Uses only numeric feature columns (drops Flow ID, IPs, Timestamp, etc.)
- Outputs:
    - Accuracy
    - Precision
    - Recall
    - F1-score
    - Confusion matrix plot
    - ROC curve plot
    - model.h5
    - SHA256 hash (for blockchain)
"""

import os
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
)

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks


# ===================== CONFIG =====================

DATA_CSV = "iomt_data.csv"
LABEL_COLUMN = "Label"    

TEST_SIZE = 0.2
VAL_SIZE = 0.2

EPOCHS = 20              
BATCH_SIZE = 256          
RANDOM_STATE = 42

MODEL_PATH = "model_iomt_1dcnn.h5"
CONF_MAT_PNG = "confusion_matrix.png"
ROC_PNG = "roc_curve.png"


# ===================== LOAD & PREPARE DATA =====================

print(f"[INFO] Loading dataset from {DATA_CSV} ...")
df = pd.read_csv(DATA_CSV)

if LABEL_COLUMN not in df.columns:
    raise ValueError(f"Label column '{LABEL_COLUMN}' not found in CSV columns: {df.columns.tolist()}")

 
y = df[LABEL_COLUMN]

 
features_df = df.drop(columns=[LABEL_COLUMN])

 
numeric_cols = features_df.select_dtypes(include=[np.number]).columns
X = features_df[numeric_cols]

print(f"[INFO] Using {len(numeric_cols)} numeric feature columns out of {features_df.shape[1]} total.")
print(f"[INFO] Numeric feature columns: {list(numeric_cols)[:10]} ... (showing first 10)")
print(f"[INFO] Dataset shape after numeric filter: X={X.shape}, y={y.shape}")
print(f"[INFO] Classes: {sorted(y.unique())}")

 
y, class_names = pd.factorize(y)
num_classes = len(class_names)
print(f"[INFO] Encoded classes: {list(enumerate(class_names))}")

 
X = X.fillna(0.0)

 


# ===================== SPLIT =====================

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=VAL_SIZE, random_state=RANDOM_STATE, stratify=y_temp
)

print(f"[INFO] Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# ===================== SCALE =====================

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)


X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]
X_test = X_test[..., np.newaxis]

input_shape = X_train.shape[1:]
print(f"[INFO] Input shape for CNN: {input_shape}")
print(f"[INFO] Number of classes: {num_classes}")


# ===================== BUILD 1D-CNN =====================

def build_1d_cnn(input_shape, num_classes):
    inp = layers.Input(shape=input_shape)

    x = layers.Conv1D(32, 7, activation="relu", padding="same")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(64, 5, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(128, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dropout(0.4)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inp, out)


model = build_1d_cnn(input_shape, num_classes)
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()


# ===================== TRAIN =====================

es = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1,
)

print("[INFO] Training started...")
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[es],
    verbose=2,
)


# ===================== EVALUATION =====================

print("[INFO] Evaluating on test set ...")
y_prob = model.predict(X_test, batch_size=BATCH_SIZE)
y_pred = np.argmax(y_prob, axis=1)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

print("\n================ PERFORMANCE METRICS ================")
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-score : {f1:.4f}\n")

print("Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=class_names))


# ===================== CONFUSION MATRIX =====================

cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix:\n", cm)

plt.figure(figsize=(6, 5))
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.tight_layout()
plt.savefig(CONF_MAT_PNG, dpi=300)
plt.close()
print(f"[INFO] Confusion Matrix saved as {CONF_MAT_PNG}")


# ===================== ROC CURVE (MICRO-AVERAGE) =====================

print("[INFO] Computing ROC curves per class ...")

 
y_test_bin = label_binarize(y_test, classes=np.arange(num_classes))

plt.figure()

for i in range(num_classes):
    fpr_i, tpr_i, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
    roc_auc_i = auc(fpr_i, tpr_i)
    label = f"{class_names[i]} (AUC = {roc_auc_i:.3f})"
    plt.plot(fpr_i, tpr_i, label=label)

 
plt.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves per Class")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(ROC_PNG, dpi=300)
plt.close()
print(f"[INFO] ROC Curve saved as {ROC_PNG}")


# ===================== SAVE MODEL + HASH =====================

print(f"[INFO] Saving model to {MODEL_PATH} ...")
model.save(MODEL_PATH)

sha256 = hashlib.sha256()
with open(MODEL_PATH, "rb") as f:
    for chunk in iter(lambda: f.read(4096), b""):
        sha256.update(chunk)

model_hash = sha256.hexdigest()

print("\n================ MODEL ARTIFACT ================")
print(f"Model saved at: {os.path.abspath(MODEL_PATH)}")
print(f"SHA256 Hash  : {model_hash}")
print("================================================")

# ================== EXTRA GRAPHS FOR REPORT ==================

import matplotlib.pyplot as plt
import pandas as pd

 
history_data = history.history

 
plt.figure()
plt.plot(history_data['accuracy'])
plt.plot(history_data['val_accuracy'])
plt.title('Training vs Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(['Train', 'Validation'])
plt.grid(True)
plt.savefig("accuracy_vs_epoch.png")
plt.close()
print("[INFO] Accuracy vs Epoch graph saved as accuracy_vs_epoch.png")

 
plt.figure()
plt.plot(history_data['loss'])
plt.plot(history_data['val_loss'])
plt.title('Training vs Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(['Train', 'Validation'])
plt.grid(True)
plt.savefig("loss_vs_epoch.png")
plt.close()
print("[INFO] Loss vs Epoch graph saved as loss_vs_epoch.png")

 
df = pd.read_csv("iomt_data.csv")
class_counts = df[LABEL_COLUMN].value_counts()

plt.figure()
class_counts.plot(kind='bar')
plt.title('Class Distribution in IoMT Dataset')
plt.xlabel('Attack Class')
plt.ylabel('Number of Samples')
plt.grid(True)
plt.savefig("class_distribution.png")
plt.close()
print("[INFO] Class distribution graph saved as class_distribution.png")

print("\n✅ All additional graphs generated successfully!")
