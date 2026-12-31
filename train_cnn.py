import json
import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
X_PATH = os.path.join(BASE_DIR, "X_mfcc.npy")
Y_PATH = os.path.join(BASE_DIR, "y_mfcc.npy")

SAMPLES_PER_CLASS = 4000
SEED = 42
BATCH_SIZE = 32
EPOCHS = 15


def set_seeds(seed=SEED):
    # تثبيت البذور لضمان تكرار التجربة بنفس النتائج
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_balanced_subset(x_path, y_path, n_per_class=SAMPLES_PER_CLASS, seed=SEED):
    # قراءة المصفوفة بـ mmap لتقليل استهلاك الرام
    X_mm = np.load(x_path, mmap_mode="r")
    y = np.load(y_path)

    fake_idx = np.where(y == 0)[0]
    real_idx = np.where(y == 1)[0]

    if len(fake_idx) < n_per_class or len(real_idx) < n_per_class:
        raise ValueError(
            f"Not enough samples per class: fake={len(fake_idx)}, real={len(real_idx)}"
        )

    rng = np.random.default_rng(seed)
    chosen_fake = rng.choice(fake_idx, size=n_per_class, replace=False)
    chosen_real = rng.choice(real_idx, size=n_per_class, replace=False)

    selected_idx = np.concatenate([chosen_fake, chosen_real])
    rng.shuffle(selected_idx)

    X_sub = np.array(X_mm[selected_idx], dtype=np.float32)
    y_sub = y[selected_idx].astype(np.int64)
    return X_sub, y_sub


def build_cnn(input_shape):
    # بنية CNN بسيطة ومناسبة لمدخلات (120, 301, 1)
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(16, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.15),

        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),

        layers.Dropout(0.30),
        layers.Dense(64, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def main():
    set_seeds(SEED)

    if not (os.path.exists(X_PATH) and os.path.exists(Y_PATH)):
        print("ERROR: X_mfcc.npy or y_mfcc.npy not found.")
        return

    X, y = load_balanced_subset(X_PATH, Y_PATH, SAMPLES_PER_CLASS, SEED)
    print(f"Loaded subset : {X.shape}, counts={np.bincount(y, minlength=2).tolist()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )

    model = build_cnn(X.shape[1:])
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.15,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    test_loss, test_acc, test_auc = model.evaluate(X_test, y_test, verbose=0)
    y_prob = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=["fake_spoof_0", "real_bonafide_1"], output_dict=True
    )

    model_out = os.path.join(BASE_DIR, "cnn_mfcc_4k_balanced.keras")
    metrics_out = os.path.join(BASE_DIR, "cnn_mfcc_4k_metrics.json")
    model.save(model_out)

    summary = {
        "samples_per_class": SAMPLES_PER_CLASS,
        "total_subset_samples": int(len(y)),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "test_auc": float(test_auc),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "epochs_ran": len(history.history["loss"]),
    }

    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_acc:.4f}")
    print(f"Test AUC      : {test_auc:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print(f"Saved model   : {model_out}")
    print(f"Saved metrics : {metrics_out}")


if __name__ == "__main__":
    main()