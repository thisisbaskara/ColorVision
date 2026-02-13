# ColorVision
# Sistem Interaktif Berbasis TensorFlow untuk Pengenalan Warna Real-Time pada Anak Usia Dini (GUI)

Aplikasi ini menampilkan **kamera real-time**, mengenali **warna objek** pada kotak tengah (ROI), lalu menampilkan **teks warna + confidence** di layar. Disediakan **Mode Belajar** (untuk mengenal warna) dan **Mode Game** (tantangan mencari warna dengan skor).

Inferensi memakai **TensorFlow Lite (TFLite)** agar ringan dan responsif.

---

## 1) Fitur Utama

### Mode Belajar
- Menampilkan hasil warna secara real-time: **“Warna: MERAH”**
- Menampilkan **confidence** dan progress bar
- Opsi suara (offline) untuk menyebutkan warna (opsional)

### Mode Game
- Aplikasi memberi target warna: **“Target: BIRU”**
- Anak mencari benda sesuai warna target dan menaruhnya di ROI
- Jika benar (confidence melewati threshold) skor bertambah dan target berganti

### Optimasi Real-Time
- Kamera berjalan di **thread terpisah** agar GUI tidak lag
- Inferensi **TFLite** + fitur input super ringan (mean RGB ROI)
- Smoothing (EMA) untuk mengurangi flicker label

---

## 2) Persyaratan

- Python 3.9+ (disarankan 3.10/3.11)
- Kamera (webcam internal/USB)
- OS: Windows / Ubuntu / macOS

Dependensi utama:
- `tensorflow-cpu`
- `opencv-python`
- `pillow`
- `numpy`
- `pyttsx3` (opsional untuk suara offline)

---

## 3) Instalasi

### Buat virtual environment (disarankan)
```bash
python3 -m venv .venv
source .venv/bin/activate     # Linux/macOS
# .venv\Scripts\activate      # Windows PowerShell
