import os
import json
import time
import random
from dataclasses import dataclass
from typing import Dict, Tuple, List

import numpy as np
import tensorflow as tf

# Warna untuk highlight UI (hex)
UI_COLORS: Dict[str, str] = {
    "merah": "#FF4D4D",
    "kuning": "#FFE066",
    "hijau": "#69DB7C",
    "biru": "#4DABF7",
    "oranye": "#FFA94D",
    "ungu": "#B197FC",
    "hitam": "#343A40",
    "putih": "#F8F9FA",
    "cokelat": "#C08B5C",
    "pink": "#FF8CCB",
}

MODEL_PATH = os.path.join("models", "color_model.tflite")
LABELS_PATH = os.path.join("models", "labels.json")


def safe_say(text: str):
    """Optional offline TTS; if not installed or fails, just ignore."""
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", 170)
        engine.say(text)
        engine.runAndWait()
    except Exception:
        return


def _gray_world_white_balance(rgb: np.ndarray) -> np.ndarray:
    """
    Simple gray-world white balance to reduce color cast.
    rgb: uint8 array HxWx3
    """
    rgb = rgb.astype(np.float32)
    mean = rgb.reshape(-1, 3).mean(axis=0) + 1e-6
    gray = mean.mean()
    scale = gray / mean
    rgb = rgb * scale
    return np.clip(rgb, 0, 255).astype(np.uint8)


@dataclass
class Prediction:
    label: str
    confidence: float
    probs: np.ndarray


class ColorRecognizer:
    """
    Real-time color recognition using TensorFlow Lite (inference only).
    Input features: normalized mean RGB of ROI.
    """
    def __init__(self, smoothing: float = 0.6, speak_cooldown_s: float = 1.2):
        if not os.path.exists(MODEL_PATH) or not os.path.exists(LABELS_PATH):
            raise FileNotFoundError("Model belum ada. Jalankan app.py (akan auto-train) atau train_color_model.py.")

        with open(LABELS_PATH, "r", encoding="utf-8") as f:
            self.labels: List[str] = json.load(f)["labels"]

        self.interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
        self.interpreter.allocate_tensors()
        self.in_details = self.interpreter.get_input_details()[0]
        self.out_details = self.interpreter.get_output_details()[0]

        self.smoothing = float(smoothing)
        self.ema_probs = np.ones((len(self.labels),), dtype=np.float32) / len(self.labels)

        # speech (optional)
        self.last_spoken_label = None
        self.last_spoken_ts = 0.0
        self.speak_cooldown_s = float(speak_cooldown_s)

    def random_label(self) -> str:
        return random.choice(self.labels)

    def _infer(self, x: np.ndarray) -> np.ndarray:
        # x shape: (1, 3), float32
        self.interpreter.set_tensor(self.in_details["index"], x.astype(np.float32))
        self.interpreter.invoke()
        y = self.interpreter.get_tensor(self.out_details["index"])[0]
        return y.astype(np.float32)

    def predict_from_bgr_roi(self, roi_bgr: np.ndarray) -> Tuple[str, float, np.ndarray]:
        """
        roi_bgr: BGR image from OpenCV.
        Returns: (label, confidence, probs)
        """
        # Convert to RGB and white-balance to reduce cast
        roi_rgb = roi_bgr[:, :, ::-1]
#        roi_rgb = _gray_world_white_balance(roi_rgb)

        # Mean RGB (very fast) -> normalize
        mean_rgb = roi_rgb.reshape(-1, 3).mean(axis=0) / 255.0
        x = mean_rgb.reshape(1, 3).astype(np.float32)

        probs = self._infer(x)

        # EMA smoothing to avoid flicker
        self.ema_probs = self.smoothing * self.ema_probs + (1.0 - self.smoothing) * probs
        self.ema_probs = self.ema_probs / (self.ema_probs.sum() + 1e-9)

        idx = int(np.argmax(self.ema_probs))
        label = self.labels[idx]
        conf = float(self.ema_probs[idx])
        return label, conf, self.ema_probs.copy()

    def maybe_speak(self, label: str):
        now = time.time()
        if label != self.last_spoken_label and (now - self.last_spoken_ts) >= self.speak_cooldown_s:
            safe_say(label)
            self.last_spoken_label = label
            self.last_spoken_ts = now
