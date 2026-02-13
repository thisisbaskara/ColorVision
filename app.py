import os
import time
import threading
import queue
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

from color_model import ColorRecognizer, UI_COLORS, safe_say
from train_color_model import ensure_tflite_model


class CameraStream:
    """Threaded OpenCV camera capture to keep UI responsive."""
    def __init__(self, cam_index: int = 0, width: int = 640, height: int = 480, fps_limit: int = 30):
        self.cam_index = cam_index
        self.width = width
        self.height = height
        self.fps_limit = fps_limit
        self.cap = None
        self.running = False
        self.lock = threading.Lock()
        self.last_frame = None
        self.last_ts = 0.0

    def start(self):
        self.cap = cv2.VideoCapture(self.cam_index)
        if not self.cap.isOpened():
            raise RuntimeError("Kamera tidak ditemukan / tidak bisa dibuka. Coba ganti index kamera.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        min_dt = 1.0 / max(1, self.fps_limit)
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.last_frame = frame
                    self.last_ts = time.time()
            time.sleep(min_dt)

    def read(self):
        with self.lock:
            if self.last_frame is None:
                return None
            return self.last_frame.copy()

    def stop(self):
        self.running = False
        time.sleep(0.05)
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class ColorKidsApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Pengenalan Warna Real‑Time (TensorFlow) - Anak Usia Dini")
        self.geometry("1024x650")
        self.minsize(900, 600)

        # State
        self.mode = tk.StringVar(value="belajar")  # belajar | game
        self.target_color = None
        self.score = 0
        self.last_correct_ts = 0.0

        # ROI config (percent of frame)
        self.roi_size = tk.DoubleVar(value=0.35)  # 0.2..0.6
        self.conf_threshold = tk.DoubleVar(value=0.80)
        self.speak_enabled = tk.BooleanVar(value=False)

        # UI
        self._build_ui()

        # Ensure model exists (fast synthetic training + TFLite export)
        try:
            self.status_var.set("Menyiapkan model TensorFlow Lite...")
            self.update_idletasks()
            ensure_tflite_model()
        except Exception as e:
            messagebox.showerror("Gagal menyiapkan model", str(e))
            raise

        self.recognizer = ColorRecognizer(smoothing=0.2)

        # Camera
        self.stream = CameraStream(cam_index=0, width=640, height=480, fps_limit=30)
        try:
            self.stream.start()
        except Exception as e:
            messagebox.showerror("Kamera error", str(e))
            raise

        # Main loop
        self._ui_update()

    def _build_ui(self):
        self.configure(bg="#f6f7fb")
        self.status_var = tk.StringVar(value="Siap")

        # Layout: left (video), right (controls)
        main = ttk.Frame(self)
        main.pack(fill="both", expand=True, padx=12, pady=12)

        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2)
        main.rowconfigure(0, weight=1)

        # Video panel
        video_card = ttk.Frame(main)
        video_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        video_card.rowconfigure(0, weight=1)
        video_card.columnconfigure(0, weight=1)

        self.video_label = ttk.Label(video_card)
        self.video_label.grid(row=0, column=0, sticky="nsew")

        # Info bar under video
        info = ttk.Frame(video_card)
        info.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        info.columnconfigure(0, weight=1)
        self.detect_label = ttk.Label(info, text="Warna: -", font=("Arial", 18, "bold"))
        self.detect_label.grid(row=0, column=0, sticky="w")
        self.conf_label = ttk.Label(info, text="Confidence: -", font=("Arial", 12))
        self.conf_label.grid(row=1, column=0, sticky="w")

        # Confidence progress
        self.conf_bar = ttk.Progressbar(info, orient="horizontal", mode="determinate", maximum=100)
        self.conf_bar.grid(row=0, column=1, rowspan=2, sticky="ew", padx=(10, 0))
        info.columnconfigure(1, weight=1)

        # Right panel
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)

        # Mode chooser
        mode_box = ttk.LabelFrame(right, text="Mode")
        mode_box.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        for i, (text, val) in enumerate([("Mode Belajar", "belajar"), ("Mode Game", "game")]):
            rb = ttk.Radiobutton(mode_box, text=text, value=val, variable=self.mode, command=self._on_mode_change)
            rb.grid(row=0, column=i, padx=8, pady=8, sticky="w")

        # Game panel
        game_box = ttk.LabelFrame(right, text="Game")
        game_box.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        game_box.columnconfigure(0, weight=1)

        self.target_label = ttk.Label(game_box, text="Target: -", font=("Arial", 18, "bold"))
        self.target_label.grid(row=0, column=0, sticky="w", padx=8, pady=(8, 2))

        self.score_label = ttk.Label(game_box, text="Skor: 0", font=("Arial", 12))
        self.score_label.grid(row=1, column=0, sticky="w", padx=8, pady=(0, 8))

        btns = ttk.Frame(game_box)
        btns.grid(row=2, column=0, sticky="ew", padx=8, pady=(0, 8))
        btns.columnconfigure(0, weight=1)
        btns.columnconfigure(1, weight=1)
        self.btn_new = ttk.Button(btns, text="Mulai / Ganti Target", command=self._new_target)
        self.btn_new.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.btn_reset = ttk.Button(btns, text="Reset Skor", command=self._reset_score)
        self.btn_reset.grid(row=0, column=1, sticky="ew", padx=(6, 0))

        # Settings panel
        set_box = ttk.LabelFrame(right, text="Pengaturan")
        set_box.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        set_box.columnconfigure(0, weight=1)

        ttk.Label(set_box, text="Ukuran kotak (ROI)").grid(row=0, column=0, sticky="w", padx=8, pady=(8, 0))
        roi = ttk.Scale(set_box, from_=0.20, to=0.60, variable=self.roi_size, orient="horizontal")
        roi.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 8))

        ttk.Label(set_box, text="Ambang confidence (benar)").grid(row=2, column=0, sticky="w", padx=8)
        conf = ttk.Scale(set_box, from_=0.60, to=0.95, variable=self.conf_threshold, orient="horizontal")
        conf.grid(row=3, column=0, sticky="ew", padx=8, pady=(0, 8))

        speak = ttk.Checkbutton(set_box, text="Aktifkan suara (opsional)", variable=self.speak_enabled)
        speak.grid(row=4, column=0, sticky="w", padx=8, pady=(0, 8))

        # Status bar
        status = ttk.Frame(right)
        status.grid(row=3, column=0, sticky="ew")
        status.columnconfigure(0, weight=1)
        ttk.Label(status, textvariable=self.status_var).grid(row=0, column=0, sticky="w")

        # Make nicer defaults (ttk theme)
        try:
            style = ttk.Style(self)
            if "clam" in style.theme_names():
                style.theme_use("clam")
        except Exception:
            pass

        self._on_mode_change()

    def _on_mode_change(self):
        if self.mode.get() == "belajar":
            self.target_label.configure(text="Target: -")
            self.status_var.set("Mode Belajar: arahkan objek ke kotak.")
        else:
            self.status_var.set("Mode Game: klik 'Mulai / Ganti Target'.")

    def _reset_score(self):
        self.score = 0
        self.score_label.configure(text=f"Skor: {self.score}")

    def _new_target(self):
        self.target_color = self.recognizer.random_label()
        self.target_label.configure(text=f"Target: {self.target_color.upper()}")
        self.status_var.set("Cari warna sesuai target dan arahkan ke kotak.")
        if self.speak_enabled.get():
            safe_say(f"Cari warna {self.target_color}")

    def _get_roi(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        s = float(self.roi_size.get())
        box = int(min(h, w) * s)
        x1 = (w - box) // 2
        y1 = (h - box) // 2
        x2 = x1 + box
        y2 = y1 + box
        roi = frame[y1:y2, x1:x2]
        return (x1, y1, x2, y2), roi

    def _ui_update(self):
        frame = self.stream.read()
        if frame is None:
            self.after(30, self._ui_update)
            return

        # Flip for selfie view
        frame = cv2.flip(frame, 1)

        (x1, y1, x2, y2), roi = self._get_roi(frame)

        # Predict color from ROI
        label, conf, probs = self.recognizer.predict_from_bgr_roi(roi)

        # Game logic (need stable + confident)
        if self.mode.get() == "game" and self.target_color is not None:
            now = time.time()
            if label == self.target_color and conf >= float(self.conf_threshold.get()):
                # simple cooldown to avoid multi-count within 1 sec
                if now - self.last_correct_ts > 1.0:
                    self.score += 1
                    self.last_correct_ts = now
                    self.score_label.configure(text=f"Skor: {self.score}")
                    self.status_var.set("Benar! 🎉")
                    if self.speak_enabled.get():
                        safe_say("Benar")
                    self._new_target()
            else:
                self.status_var.set("Ayo cari warna target!")

        # Draw ROI box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Update labels
        self.detect_label.configure(text=f"Warna: {label.upper()}")

        self.conf_label.configure(text=f"Confidence: {conf*100:.1f}%")
        self.conf_bar["value"] = conf * 100

        # Tint background based on detected color (kid-friendly visual cue)
        ui_hex = UI_COLORS.get(label, "#FFFFFF")
        try:
            self.detect_label.configure(background=ui_hex)
        except Exception:
            # ttk label may ignore bg on some themes; ignore
            pass

        # Render video to Tk
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        # Fit to label size (keep aspect)
        lbl_w = max(1, self.video_label.winfo_width())
        lbl_h = max(1, self.video_label.winfo_height())
        img = img.resize((lbl_w, lbl_h), Image.Resampling.BILINEAR)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        # Optional: speak in learning mode (throttled)
        if self.mode.get() == "belajar" and self.speak_enabled.get():
            self.recognizer.maybe_speak(label)

        self.after(30, self._ui_update)

    def on_close(self):
        try:
            self.stream.stop()
        except Exception:
            pass
        self.destroy()


def main():
    app = ColorKidsApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()


if __name__ == "__main__":
    main()
