import os
import json
import numpy as np
import tensorflow as tf

# Define centers in RGB (0..255).
# Tambah/kurangi warna di sini sesuai kebutuhan.
COLOR_CENTERS = {
    "merah":   (220,  40,  40),
    "kuning":  (240, 220,  60),
    "hijau":   ( 60, 200,  80),
    "biru":    ( 60, 120, 230),
    "oranye":  (245, 150,  60),
    "ungu":    (160, 100, 220),
    "hitam":   ( 30,  30,  30),
    "putih":   (245, 245, 245),
    "cokelat": (160, 110,  70),
    "pink":    (245, 120, 190),
}

OUT_DIR = "models"
TFLITE_PATH = os.path.join(OUT_DIR, "color_model.tflite")
LABELS_PATH = os.path.join(OUT_DIR, "labels.json")


def _apply_variations(rgb: np.ndarray) -> np.ndarray:
    """
    rgb: float array Nx3 in 0..255
    Add brightness/gamma/noise to mimic camera variability.
    """
    # brightness scale
    scale = np.random.uniform(0.75, 1.25, size=(rgb.shape[0], 1))
    rgb = rgb * scale

    # gamma (simulate exposure / curves)
    gamma = np.random.uniform(0.8, 1.2, size=(rgb.shape[0], 1))
    rgb = 255.0 * np.power(np.clip(rgb, 0, 255) / 255.0, gamma)

    # gaussian noise
    noise = np.random.normal(0, 10.0, size=rgb.shape)
    rgb = rgb + noise

    return np.clip(rgb, 0, 255)


def make_synthetic_dataset(n_per_class: int = 3000, seed: int = 42):
    rng = np.random.default_rng(seed)
    labels = list(COLOR_CENTERS.keys())

    xs = []
    ys = []
    for i, name in enumerate(labels):
        center = np.array(COLOR_CENTERS[name], dtype=np.float32)
        # Sample around center
        jitter = rng.normal(0, 18.0, size=(n_per_class, 3)).astype(np.float32)
        rgb = center + jitter
        rgb = _apply_variations(rgb)
        xs.append(rgb)
        ys.append(np.full((n_per_class,), i, dtype=np.int32))

    X = np.vstack(xs).astype(np.float32) / 255.0  # normalize 0..1
    y = np.concatenate(ys)

    # Shuffle
    idx = rng.permutation(len(X))
    X = X[idx]
    y = y[idx]
    return X, y, labels


def build_model(num_classes: int):
    # Lightweight MLP (sangat cepat) untuk fitur mean RGB
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(3,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_export():
    os.makedirs(OUT_DIR, exist_ok=True)
    X, y, labels = make_synthetic_dataset(n_per_class=2500, seed=123)  # ~25k sampel

    # Split train/val
    n = len(X)
    n_train = int(n * 0.9)
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]

    model = build_model(num_classes=len(labels))

    cb = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
    ]
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=256,
        verbose=0
    )

    # Export labels
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump({"labels": labels}, f, ensure_ascii=False, indent=2)

    # Convert to TFLite (optimized)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    with open(TFLITE_PATH, "wb") as f:
        f.write(tflite_model)

    return TFLITE_PATH, LABELS_PATH


def ensure_tflite_model():
    """Create model if missing."""
    if os.path.exists(TFLITE_PATH) and os.path.exists(LABELS_PATH):
        return
    train_and_export()


if __name__ == "__main__":
    p1, p2 = train_and_export()
    print("Saved:", p1, p2)
