"""
train_model.py
--------------
Trains an MLP classifier on extracted hand landmarks.
Saves the trained model and label encoder for inference.

Usage:
    python train_model.py
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neural_network           import MLPClassifier
from sklearn.model_selection          import train_test_split
from sklearn.preprocessing            import LabelEncoder, StandardScaler
from sklearn.metrics                  import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import warnings
warnings.filterwarnings("ignore")


# ── Config ────────────────────────────────────────────────────────────────────
LANDMARKS_FILE   = "landmarks_data.pkl"
MODEL_FILE       = "static_model.pkl"
ENCODER_FILE     = "label_encoder.pkl"
SCALER_FILE      = "scaler.pkl"
TEST_SIZE        = 0.2
RANDOM_STATE     = 42

# ── MLP Hyperparameters ───────────────────────────────────────────────────────
MLP_PARAMS = {
    "hidden_layer_sizes" : (512, 256, 128),
    "activation"         : "relu",
    "solver"             : "adam",
    "max_iter"           : 1000,
    "random_state"       : RANDOM_STATE,
    "early_stopping"     : True,
    "validation_fraction": 0.1,
    "n_iter_no_change"   : 20,
    "verbose"            : True,
    "learning_rate_init" : 0.001,
    "batch_size"         : 256,
}


def load_data(filepath):
    """Load landmarks and labels from pickle file."""
    print(f"Loading data from {filepath} ...")
    with open(filepath, "rb") as f:
        dataset = pickle.load(f)
    data   = np.array(dataset["data"],   dtype=np.float32)
    labels = np.array(dataset["labels"])
    print(f"  Loaded {len(data)} samples, {len(set(labels))} classes")
    return data, labels


def plot_training_curves(model, save_path="training_curves.png"):
    """Plot training and validation loss curves."""
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(model.loss_curve_, label="Training Loss", color="steelblue")
    if hasattr(model, "validation_scores_"):
        ax2 = plt.gca().twinx()
        ax2.plot(model.validation_scores_, label="Val Accuracy",
                 color="darkorange", linestyle="--")
        ax2.set_ylabel("Validation Accuracy")
        ax2.legend(loc="lower right")
    plt.xlabel("Iterations")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    if hasattr(model, "validation_scores_"):
        plt.plot(model.validation_scores_, color="darkorange")
        plt.xlabel("Iterations")
        plt.ylabel("Validation Accuracy")
        plt.title("Validation Accuracy Curve")
        plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Training curves saved → {save_path}")


def plot_confusion_matrix(y_true, y_pred, classes, save_path="confusion_matrix.png"):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    fig_size = max(12, len(classes) // 2)
    plt.figure(figsize=(fig_size, fig_size))
    sns.heatmap(
        cm,
        annot    = True,
        fmt      = "d",
        cmap     = "Blues",
        xticklabels = classes,
        yticklabels = classes,
        linewidths  = 0.5
    )
    plt.title("Confusion Matrix", fontsize=14)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Confusion matrix saved → {save_path}")


def main():
    # ── Load ──────────────────────────────────────────────────────────────────
    X, y = load_data(LANDMARKS_FILE)

    # ── Encode labels ─────────────────────────────────────────────────────────
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    print(f"\nClasses: {list(le.classes_)}")

    # ── Scale features ────────────────────────────────────────────────────────
    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── Train / test split ────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded,
        test_size    = TEST_SIZE,
        random_state = RANDOM_STATE,
        stratify     = y_encoded
    )
    print(f"\nTrain samples : {len(X_train)}")
    print(f"Test  samples : {len(X_test)}")

    # ── Train ─────────────────────────────────────────────────────────────────
    print(f"\nTraining MLP classifier ...")
    print(f"Architecture: {MLP_PARAMS['hidden_layer_sizes']}")
    model = MLPClassifier(**MLP_PARAMS)
    model.fit(X_train, y_train)
    print(f"Training complete. Iterations: {model.n_iter_}")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    y_pred      = model.predict(X_test)
    test_acc    = accuracy_score(y_test, y_pred)
    train_acc   = accuracy_score(y_train, model.predict(X_train))

    print(f"\n{'─'*50}")
    print(f"Train Accuracy : {train_acc*100:.2f}%")
    print(f"Test  Accuracy : {test_acc*100:.2f}%")
    print(f"{'─'*50}\n")
    print("Per-class Report:")
    print(classification_report(
        y_test, y_pred,
        target_names = le.classes_
    ))

    # ── Save model ────────────────────────────────────────────────────────────
    with open(MODEL_FILE,   "wb") as f: pickle.dump(model,  f)
    with open(ENCODER_FILE, "wb") as f: pickle.dump(le,     f)
    with open(SCALER_FILE,  "wb") as f: pickle.dump(scaler, f)
    print(f"Model   saved → {MODEL_FILE}")
    print(f"Encoder saved → {ENCODER_FILE}")
    print(f"Scaler  saved → {SCALER_FILE}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_training_curves(model)
    plot_confusion_matrix(y_test, y_pred, list(range(len(le.classes_))))


if __name__ == "__main__":
    main()
