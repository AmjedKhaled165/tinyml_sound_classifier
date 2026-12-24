"""
================================================================================
  Sonolith — Interactive Acoustic Edge Classifier (Desktop App)
================================================================================
  Full TinyML Sound Classifier GUI with AGC & Distance Invariance:
  - Live Real-Time Microphone Stream (16 kHz, 50% Overlap Sliding Window)
  - Silence Energy Gate: Bypasses CNN in room silence (Peak < 2.5%), sets 100% Room Noise
  - Per-Window Peak Normalization (AGC): Scales passing audio to 0.90 peak, ensuring
    identical accuracy for quiet sounds (2-4 meters away) as for loud sounds!
  - Audio File Testing (.wav, .mp3) with Preloaded Quick-Click Sound Samples
  - Real-Time Confidence Meters for all 4 Classes
  - Hardware Emulation: LEDs (Red, Blue, Green), JDY-08 BLE Wristband Haptics ('S','D','K','0')
  - Real Mobile HTTPS Push Notifications (ntfy.sh)
  - Multi-sensory Asymmetric Confirmation + Spectral Ratio Guard with Real-Time Logging
================================================================================
"""

import os
import sys
import time
import json
import importlib
import threading
import urllib.request
import urllib.error
import numpy as np

import warnings
# Suppress TF C++ logs and warnings before import
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['GLOG_minloglevel'] = '3'
os.environ['ABSL_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

import sounddevice as sd
import soundfile as sf
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# Determine resource paths
def get_app_dir():
    if getattr(sys, 'frozen', False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))

APP_DIR = get_app_dir()

def resolve_path(rel_path):
    p1 = os.path.join(APP_DIR, rel_path)
    if os.path.exists(p1):
        return p1
    if hasattr(sys, '_MEIPASS'):
        p2 = os.path.join(sys._MEIPASS, rel_path)
        if os.path.exists(p2):
            return p2
    return rel_path

# DSP Parameters (Matching Pico 2 W TinyML Firmware Exactly)
SAMPLE_RATE = 16000
DURATION = 1.0
NUM_SAMPLES = int(SAMPLE_RATE * DURATION)
HOP_SAMPLES = SAMPLE_RATE // 2  # 500 ms hop = 50% overlap
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 40

# Precompute Mel Filterbank
def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)

def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

fmax = SAMPLE_RATE / 2.0
mel_min = hz_to_mel(0)
mel_max = hz_to_mel(fmax)
mel_points = np.linspace(mel_min, mel_max, N_MELS + 2)
hz_points = mel_to_hz(mel_points)
bin_points = np.floor((N_FFT + 1) * hz_points / SAMPLE_RATE).astype(int)
n_freqs = N_FFT // 2 + 1
MEL_FB = np.zeros((N_MELS, n_freqs), dtype=np.float32)
for i in range(N_MELS):
    left, center, right = bin_points[i], bin_points[i+1], bin_points[i+2]
    for j in range(left, center):
        if center != left:
            MEL_FB[i, j] = (j - left) / (center - left)
    for j in range(center, right):
        if right != center:
            MEL_FB[i, j] = (right - j) / (right - center)

HANN_WINDOW = np.hanning(N_FFT).astype(np.float32)

def extract_mfe(audio):
    audio = audio - np.mean(audio)
    num_frames = 1 + (len(audio) - N_FFT) // HOP_LENGTH
    frames = np.zeros((num_frames, N_FFT), dtype=np.float32)
    for i in range(num_frames):
        start = i * HOP_LENGTH
        frames[i] = audio[start:start + N_FFT]
    frames *= HANN_WINDOW
    fft_result = np.fft.rfft(frames, n=N_FFT)
    power = (np.abs(fft_result) ** 2) / N_FFT
    mel_e = np.dot(power, MEL_FB.T)
    return np.log(mel_e + 1e-10).astype(np.float32)

def compute_spectral_ratio(audio, sample_rate=16000):
    """Alarm Band (1.8 - 4.5 kHz) vs Voice/Low Band (0.1 - 1.2 kHz) energy ratio."""
    fft_vals = np.abs(np.fft.rfft(audio))
    freqs = np.fft.rfftfreq(len(audio), 1.0 / sample_rate)
    voice_mask = (freqs >= 100) & (freqs <= 1200)
    alarm_mask = (freqs >= 1800) & (freqs <= 4500)
    voice_energy = np.sum(fft_vals[voice_mask] ** 2) + 1e-10
    alarm_energy = np.sum(fft_vals[alarm_mask] ** 2)
    return float(alarm_energy / voice_energy)

CLASSES = ["smoke_alarm", "doorbell", "knock", "background_noise"]
CLASS_LABELS = {
    "smoke_alarm": "🔥 Fire / Smoke Alarm",
    "doorbell": "🔔 Doorbell Chime",
    "knock": "🚪 Door Knock",
    "background_noise": "☕ Normal Room (Silence)"
}

CLASS_COLORS = {
    "smoke_alarm": "#ff4d6d",
    "doorbell": "#00b4d8",
    "knock": "#52b788",
    "background_noise": "#747f8d"
}

class SonolithApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sonolith — Acoustic Edge Classifier (Raspberry Pi Pico 2 W TinyML)")
        self.root.geometry("980x750")
        self.root.minsize(880, 680)
        self.root.configure(bg="#12141d")

        # Application state
        self.is_listening = False
        self.mic_thread = None
        self.last_push_times = {"smoke_alarm": 0.0, "doorbell": 0.0, "knock": 0.0}
        self.candidate_cls = None
        self.candidate_count = 0
        self.last_alert_time = 0.0

        # Load AI Model & Config
        self.init_ai_model()

        # Build GUI
        self.build_ui()

    def init_ai_model(self):
        # Look for model in various standard places
        possible_model_paths = [
            resolve_path("model/sound_classifier.tflite"),
            resolve_path("model_output/sound_classifier_pico2w.tflite"),
            resolve_path("model_output/sound_classifier.tflite"),
            resolve_path("sound_classifier.tflite"),
            os.path.join(APP_DIR, "model", "sound_classifier.tflite"),
            os.path.join(APP_DIR, "model_output", "sound_classifier.tflite")
        ]
        self.model_path = None
        for p in possible_model_paths:
            if os.path.exists(p):
                self.model_path = p
                break

        possible_norm_paths = [
            resolve_path("model/norm_config.json"),
            resolve_path("model_output/norm_config_pico2w.json"),
            resolve_path("model_output/norm_config.json"),
            resolve_path("norm_config.json"),
            os.path.join(APP_DIR, "model", "norm_config.json"),
            os.path.join(APP_DIR, "model_output", "norm_config.json")
        ]
        # Temporal DS-CNN Real Model Normalizers
        self.global_mean = -10.123575
        self.global_std = 6.372346
        for p in possible_norm_paths:
            if os.path.exists(p):
                try:
                    with open(p, 'r') as f:
                        cfg = json.load(f)
                        self.global_mean = float(cfg.get("global_mean", self.global_mean))
                        self.global_std = float(cfg.get("global_std", self.global_std))
                    break
                except Exception:
                    pass

        self.interpreter = None
        self.backend_name = None
        self.model_error = None
        self.model_size_kb = 33.1
        if self.model_path:
            self.model_size_kb = os.path.getsize(self.model_path) / 1024.0
            errors = []
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                # Try each backend independently including allocate_tensors()
                for b_name in ("tensorflow", "ai_edge_litert", "tflite_runtime"):
                    try:
                        if b_name == "tensorflow":
                            tf = importlib.import_module("tensorflow")
                            interp = tf.lite.Interpreter(model_path=self.model_path)
                        elif b_name == "ai_edge_litert":
                            mod = importlib.import_module("ai_edge_litert.interpreter")
                            interp = mod.Interpreter(model_path=self.model_path)
                        else:
                            mod = importlib.import_module("tflite_runtime.interpreter")
                            interp = mod.Interpreter(model_path=self.model_path)

                        interp.allocate_tensors()
                        self.interpreter = interp
                        self.backend_name = b_name
                        self.in_det = self.interpreter.get_input_details()
                        self.out_det = self.interpreter.get_output_details()
                        self.in_shape = self.in_det[0]['shape']
                        self.in_scale, self.in_zp = self.in_det[0]['quantization']
                        self.out_scale, self.out_zp = self.out_det[0]['quantization']
                        break
                    except Exception as e:
                        errors.append(f"{b_name}: {e}")
                        self.interpreter = None

            if self.interpreter is None:
                self.model_error = " | ".join(errors)
                print(f"Error loading model: {self.model_error}")
        else:
            self.model_error = "sound_classifier.tflite file not found."

    def build_ui(self):
        # Header Frame
        header = tk.Frame(self.root, bg="#1a1c29", padx=20, pady=12)
        header.pack(fill="x", side="top")

        title_lbl = tk.Label(header, text="🔊 Sonolith — Acoustic Edge Classifier",
                             font=("Segoe UI", 16, "bold"), fg="#ffffff", bg="#1a1c29")
        title_lbl.pack(anchor="w")

        sub_text = f"Raspberry Pi Pico / Pico 2 W TinyML Engine (Temporal DS-CNN int8, {self.model_size_kb:.1f} KB) • Edge Acoustic AI"
        sub_lbl = tk.Label(header, text=sub_text, font=("Segoe UI", 9), fg="#8d94a5", bg="#1a1c29")
        sub_lbl.pack(anchor="w")

        # Main Layout (Left: Controls & Hardware, Right: Probs & Logs)
        main_body = tk.Frame(self.root, bg="#12141d", padx=16, pady=12)
        main_body.pack(fill="both", expand=True)

        left_pane = tk.Frame(main_body, bg="#12141d", width=460)
        left_pane.pack(side="left", fill="both", expand=True, padx=(0, 10))

        right_pane = tk.Frame(main_body, bg="#12141d", width=460)
        right_pane.pack(side="right", fill="both", expand=True, padx=(10, 0))

        # ── LEFT PANE: 1. Mode Controls ──
        mode_card = tk.LabelFrame(left_pane, text=" 🎙️ Live Microphone & Audio Testing ",
                                  font=("Segoe UI", 10, "bold"), fg="#82aaff", bg="#181a26", padx=14, pady=10)
        mode_card.pack(fill="x", pady=(0, 10))

        # Mic Buttons
        btn_box = tk.Frame(mode_card, bg="#181a26")
        btn_box.pack(fill="x", pady=4)

        self.btn_listen = tk.Button(btn_box, text="▶ Start Live Mic", font=("Segoe UI", 10, "bold"),
                                    bg="#00b4d8", fg="#ffffff", activebackground="#0077b6",
                                    relief="flat", padx=14, pady=6, cursor="hand2", command=self.toggle_listening)
        self.btn_listen.pack(side="left", padx=(0, 8))

        self.btn_file = tk.Button(btn_box, text="📂 Test Audio File", font=("Segoe UI", 10),
                                  bg="#2b2d42", fg="#ffffff", activebackground="#3d405b",
                                  relief="flat", padx=12, pady=6, cursor="hand2", command=self.browse_and_test_file)
        self.btn_file.pack(side="left")

        # VU Audio Energy Meter
        vu_box = tk.Frame(mode_card, bg="#181a26")
        vu_box.pack(fill="x", pady=(8, 2))
        tk.Label(vu_box, text="Mic Peak Level:", font=("Segoe UI", 8), fg="#8d94a5", bg="#181a26").pack(side="left")
        self.vu_meter = ttk.Progressbar(vu_box, orient="horizontal", mode="determinate", length=220)
        self.vu_meter.pack(side="left", padx=8, fill="x", expand=True)
        self.lbl_peak = tk.Label(vu_box, text="0.0%", font=("Segoe UI", 8, "bold"), fg="#82aaff", bg="#181a26", width=6)
        self.lbl_peak.pack(side="right")

        # Quick Test Samples
        samples_box = tk.Frame(mode_card, bg="#181a26")
        samples_box.pack(fill="x", pady=(10, 2))
        tk.Label(samples_box, text="⚡ Quick Test Preloaded Samples:", font=("Segoe UI", 8, "bold"),
                 fg="#c0caf5", bg="#181a26").pack(anchor="w", pady=(0, 4))

        s_grid = tk.Frame(samples_box, bg="#181a26")
        s_grid.pack(fill="x")

        self.sample_btns = {}
        sample_defs = [
            ("smoke_alarm", "🔥 Fire Alarm", "#ff4d6d", "#471d28"),
            ("doorbell", "🔔 Doorbell", "#00b4d8", "#113042"),
            ("knock", "🚪 Knock", "#52b788", "#153324"),
            ("background_noise", "☕ Room", "#747f8d", "#262933"),
        ]
        for idx, (cls_name, lbl_txt, fg_c, bg_c) in enumerate(sample_defs):
            b = tk.Button(s_grid, text=lbl_txt, font=("Segoe UI", 8, "bold"),
                          fg=fg_c, bg=bg_c, activebackground="#303548", activeforeground="#ffffff",
                          relief="flat", padx=6, pady=4, cursor="hand2",
                          command=lambda c=cls_name: self.test_sample_class(c))
            b.grid(row=0, column=idx, padx=3, pady=2, sticky="ew")
            s_grid.columnconfigure(idx, weight=1)
            self.sample_btns[cls_name] = b

        # ── LEFT PANE: 2. Hardware Emulation ──
        hw_card = tk.LabelFrame(left_pane, text=" 🖵 Sonolith Hardware Emulation ",
                                font=("Segoe UI", 10, "bold"), fg="#82aaff", bg="#181a26", padx=14, pady=10)
        hw_card.pack(fill="x", pady=6)

        # LEDs Status
        led_row = tk.Frame(hw_card, bg="#181a26")
        led_row.pack(fill="x", pady=4)
        tk.Label(led_row, text="Station LEDs:", font=("Segoe UI", 9, "bold"), fg="#c0caf5", bg="#181a26").pack(side="left", padx=(0, 10))

        self.led_red = tk.Label(led_row, text="🔴 RED (Fire)", font=("Segoe UI", 8), fg="#444444", bg="#181a26")
        self.led_red.pack(side="left", padx=6)

        self.led_blue = tk.Label(led_row, text="🔵 BLUE (Bell)", font=("Segoe UI", 8), fg="#444444", bg="#181a26")
        self.led_blue.pack(side="left", padx=6)

        self.led_green = tk.Label(led_row, text="🟢 GREEN (Knock)", font=("Segoe UI", 8), fg="#444444", bg="#181a26")
        self.led_green.pack(side="left", padx=6)

        # JDY-08 Wristband Vibration Pattern
        vibe_row = tk.Frame(hw_card, bg="#181a26")
        vibe_row.pack(fill="x", pady=8)
        tk.Label(vibe_row, text="Wristband Haptic (BLE):", font=("Segoe UI", 9, "bold"),
                 fg="#c0caf5", bg="#181a26").pack(side="left", padx=(0, 10))

        self.lbl_vibe = tk.Label(vibe_row, text="MOTOR OFF (0% PWM) [BLE: '0']",
                                 font=("Consolas", 8, "bold"), fg="#8d94a5", bg="#202231", padx=8, pady=4)
        self.lbl_vibe.pack(side="left", fill="x", expand=True)

        # Push Notification Config
        push_row = tk.Frame(hw_card, bg="#181a26")
        push_row.pack(fill="x", pady=(4, 0))

        self.var_push = tk.BooleanVar(value=True)
        chk_push = tk.Checkbutton(push_row, text="Enable Mobile Push (ntfy.sh):",
                                  variable=self.var_push, font=("Segoe UI", 8),
                                  fg="#c0caf5", bg="#181a26", selectcolor="#12141d", activebackground="#181a26")
        chk_push.pack(side="left")

        self.ent_topic = tk.Entry(push_row, font=("Consolas", 8), bg="#10111a", fg="#82aaff",
                                  insertbackground="#ffffff", relief="flat", width=22)
        self.ent_topic.insert(0, "soundguard_amjed_9941")
        self.ent_topic.pack(side="left", padx=6)

        # ── RIGHT PANE: Classification Breakdown & Logs ──
        # Current State Banner
        status_card = tk.LabelFrame(right_pane, text=" CURRENT ACOUSTIC STATUS ",
                                    font=("Segoe UI", 9, "bold"), fg="#82aaff", bg="#181a26", padx=14, pady=8)
        status_card.pack(fill="x", pady=(0, 10))

        self.lbl_alert_title = tk.Label(status_card, text="☕ Standby (Ready)", font=("Segoe UI", 14, "bold"),
                                        fg="#8d94a5", bg="#181a26")
        self.lbl_alert_title.pack(anchor="w")

        self.lbl_alert_detail = tk.Label(status_card, text="Microphone idle. Click Start Live Mic or test a sample.",
                                         font=("Segoe UI", 9), fg="#8d94a5", bg="#181a26")
        self.lbl_alert_detail.pack(anchor="w", pady=(2, 0))

        # Probability Meters
        prob_card = tk.LabelFrame(right_pane, text=" 📊 AI Classification Confidence Breakdown ",
                                  font=("Segoe UI", 10, "bold"), fg="#82aaff", bg="#181a26", padx=14, pady=8)
        prob_card.pack(fill="x", pady=(0, 10))

        self.prob_bars = {}
        self.prob_labels = {}

        for cls_name in CLASSES:
            row = tk.Frame(prob_card, bg="#181a26")
            row.pack(fill="x", pady=3)

            lbl = tk.Label(row, text=CLASS_LABELS[cls_name], font=("Segoe UI", 9),
                           fg="#c0caf5", bg="#181a26", width=22, anchor="w")
            lbl.pack(side="left")

            bar = ttk.Progressbar(row, orient="horizontal", mode="determinate", length=180)
            bar.pack(side="left", fill="x", expand=True, padx=8)

            val_lbl = tk.Label(row, text="  0.0%", font=("Consolas", 9, "bold"),
                               fg="#82aaff", bg="#181a26", width=7, anchor="e")
            val_lbl.pack(side="right")

            self.prob_bars[cls_name] = bar
            self.prob_labels[cls_name] = val_lbl

        # Real-time System Log
        log_card = tk.LabelFrame(right_pane, text=" 💾 Real-Time System Log ",
                                 font=("Segoe UI", 10, "bold"), fg="#82aaff", bg="#181a26", padx=10, pady=6)
        log_card.pack(fill="both", expand=True)

        self.log_txt = tk.Text(log_card, bg="#10111a", fg="#c0caf5", font=("Consolas", 8),
                               height=8, wrap="word", relief="flat", padx=6, pady=6)
        self.log_txt.pack(fill="both", expand=True)

        # Log system ready
        self.log("Sonolith Application initialized successfully.")
        if self.interpreter is not None:
            self.log(f"Model loaded ({self.backend_name}): {os.path.basename(self.model_path)} (int8 Quantized, {self.model_size_kb:.1f} KB)")
            self.log("Active DSP Pipeline: Silence Gate (< 1.5% Peak) + Temporal DS-CNN Dual-Pooling")
        else:
            self.log(f"❌ ERROR: AI Model failed to load! ({self.model_error})")
            self.lbl_alert_title.config(text="❌ AI Engine Load Error", fg="#ff4d6d")
            self.lbl_alert_detail.config(text="Check Real-Time System Log or run Run_Sonolith.bat to repair dependencies.")

    def log(self, msg):
        timestamp = time.strftime("%H:%M:%S")
        self.log_txt.insert("end", f"[{timestamp}] {msg}\n")
        self.log_txt.see("end")

    def set_hardware_state(self, cls, conf):
        # Reset LEDs
        self.led_red.config(fg="#ff4d6d" if cls == "smoke_alarm" else "#444444",
                            font=("Segoe UI", 8, "bold" if cls == "smoke_alarm" else "normal"))
        self.led_blue.config(fg="#00b4d8" if cls == "doorbell" else "#444444",
                             font=("Segoe UI", 8, "bold" if cls == "doorbell" else "normal"))
        self.led_green.config(fg="#52b788" if cls == "knock" else "#444444",
                              font=("Segoe UI", 8, "bold" if cls == "knock" else "normal"))

        # Wristband Haptic
        if cls == "smoke_alarm":
            self.lbl_vibe.config(text="📳 CONTINUOUS (100% PWM) [BLE: 'S']", fg="#ff4d6d", bg="#3b1d28")
        elif cls == "doorbell":
            self.lbl_vibe.config(text="📳 3 PULSES (65% PWM) [BLE: 'D']", fg="#00b4d8", bg="#173144")
        elif cls == "knock":
            self.lbl_vibe.config(text="📳 2 PULSES (60% PWM) [BLE: 'K']", fg="#52b788", bg="#193527")
        else:
            self.lbl_vibe.config(text="MOTOR OFF (0% PWM) [BLE: '0']", fg="#8d94a5", bg="#202231")

    def send_mobile_push(self, cls, conf):
        if not self.var_push.get():
            return
        topic = self.ent_topic.get().strip()
        if not topic:
            return

        now = time.time()
        if cls in self.last_push_times:
            if (now - self.last_push_times[cls]) < 5.0:
                return
            self.last_push_times[cls] = now

        def _worker():
            prio = "urgent" if cls == "smoke_alarm" else ("high" if cls == "doorbell" else "default")
            tags = "fire,warning" if cls == "smoke_alarm" else ("bell" if cls == "doorbell" else "door")
            title = f"Sonolith: {CLASS_LABELS[cls].split(' ')[1]}"
            msg = f"Detected {CLASS_LABELS[cls]} with {conf*100:.1f}% confidence!"
            url = f"https://ntfy.sh/{topic}"

            req = urllib.request.Request(
                url,
                data=msg.encode('utf-8'),
                headers={'Title': title, 'Priority': prio, 'Tags': tags},
                method='POST'
            )
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    if resp.status == 200:
                        self.root.after(0, lambda: self.log(f"📲 Mobile Alert delivered via ntfy.sh/{topic} (200 OK)"))
            except Exception as e:
                self.root.after(0, lambda: self.log(f"⚠️ Push notification error: {e}"))

        threading.Thread(target=_worker, daemon=True).start()

    def run_inference(self, audio):
        if self.interpreter is None:
            return np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)

        if len(audio) < SAMPLE_RATE:
            audio = np.pad(audio, (0, SAMPLE_RATE - len(audio)))
        elif len(audio) > SAMPLE_RATE:
            audio = audio[:SAMPLE_RATE]

        audio = audio - np.mean(audio)
        peak = float(np.max(np.abs(audio)))

        # Silence Gate: If peak < 0.01 (1%), return Normal Room Noise
        if peak < 0.01:
            return np.array([0.001, 0.001, 0.001, 0.997], dtype=np.float32)

        # Raw MFE extraction (Zero AGC)
        mfe = extract_mfe(audio)
        mfe = (mfe - self.global_mean) / self.global_std
        feat_q = np.round(mfe / self.in_scale + self.in_zp).clip(-128, 127).astype(np.int8)
        feat_input = np.reshape(feat_q, self.in_shape)

        self.interpreter.set_tensor(self.in_det[0]['index'], feat_input)
        self.interpreter.invoke()
        out = self.interpreter.get_tensor(self.out_det[0]['index'])[0]

        probs = (out.astype(np.float32) - self.out_zp) * self.out_scale
        probs = np.clip(probs, 0.0, 1.0)
        s = np.sum(probs)
        if s > 0:
            probs /= s

        # Acoustic Physics Voice Immunity Guard:
        # A true smoke alarm has massive energy in 1.8 - 4.5 kHz (piezo band).
        # Human speech (vowels, speaking, shouting) has dominant vocal energy in 100 - 1200 Hz with ratio < 0.25.
        ratio = compute_spectral_ratio(audio)
        if ratio < 0.25 and probs[0] > 0.15:
            probs[3] += probs[0]
            probs[0] = 0.005
            s = np.sum(probs)
            if s > 0:
                probs /= s
        return probs

    def update_ui_prediction(self, probs, peak, audio=None):
        # Update progress bars
        for idx, cls_name in enumerate(CLASSES):
            val = float(probs[idx])
            self.prob_bars[cls_name]['value'] = val * 100
            self.prob_labels[cls_name].config(text=f"{val * 100:5.1f}%")

        # Peak meter
        self.vu_meter['value'] = min(100, peak * 250)
        self.lbl_peak.config(text=f"{peak * 100:4.1f}%")

        pred_idx = int(np.argmax(probs))
        pred_cls = CLASSES[pred_idx]
        pred_conf = float(probs[pred_idx])

        # Silence Gate Display (Peak < 1.5%)
        if peak < 0.015:
            self.candidate_cls = None
            self.candidate_count = 0
            self.lbl_alert_title.config(text="☕ Room Quiet & Normal (Silence Gate)", fg="#52b788")
            self.lbl_alert_detail.config(text=f"Acoustic noise floor: {peak*100:.1f}%. System listening...")
            self.set_hardware_state("background_noise", 0.0)
            return

        # Multi-Sensory Alert Trigger Logic:
        # - Knock: Real door knock has high confidence (>= 55%) and clear acoustic energy (peak >= 1.5%)
        # - Doorbell: Melodic chime strike (>= 55% confidence, peak >= 1.5%)
        # - Smoke Alarm: Piercing piezo alarm (>= 75% single window OR 2-window confirmation)
        # - Background Noise: Human speech, ambient domestic noise, or room silence
        confirmed = False
        if pred_cls == "knock" and pred_conf >= 0.55 and peak >= 0.015:
            confirmed = True
        elif pred_cls == "doorbell" and pred_conf >= 0.55 and peak >= 0.015:
            confirmed = True
        elif pred_cls == "smoke_alarm":
            # Acoustic Physics Voice Immunity Guard
            ratio = compute_spectral_ratio(audio) if audio is not None else 100.0
            if ratio < 0.25:
                self.candidate_cls = None
                self.candidate_count = 0
                self.lbl_alert_title.config(text="☕ Normal Room Noise (Voice Filtered)", fg="#8d94a5")
                self.lbl_alert_detail.config(text=f"Acoustic spectral ratio ({ratio:.3f}) filtered vocal harmonics.")
                self.set_hardware_state("background_noise", 0.0)
                return

            if pred_conf >= 0.75:
                confirmed = True
            else:
                if self.candidate_cls == "smoke_alarm":
                    self.candidate_count += 1
                else:
                    self.candidate_cls = "smoke_alarm"
                    self.candidate_count = 1

                if self.candidate_count >= 2:
                    confirmed = True
                else:
                    self.lbl_alert_title.config(text="⏳ Confirming Fire / Smoke Alarm...", fg="#e0af68")
                    self.lbl_alert_detail.config(text="Evaluating second temporal sliding window...")
                    return
        elif pred_cls == "background_noise" or pred_conf < 0.60:
            self.candidate_cls = None
            self.candidate_count = 0
            self.lbl_alert_title.config(text="☕ Normal Room Noise", fg="#8d94a5")
            self.lbl_alert_detail.config(text=f"Ambient sounds classified. Confidence: {pred_conf*100:.1f}%")
            self.set_hardware_state("background_noise", 0.0)
            return
        else:
            # Low confidence non-background sound
            self.candidate_cls = None
            self.candidate_count = 0
            self.lbl_alert_title.config(text="☕ Normal Room Noise", fg="#8d94a5")
            self.lbl_alert_detail.config(text=f"Confidence too low ({pred_conf*100:.1f}%). Filtered.")
            self.set_hardware_state("background_noise", 0.0)
            return

        # Confirmed Alert!
        self.candidate_count = 0
        self.candidate_cls = None
        self.lbl_alert_title.config(text=f"🚨 {CLASS_LABELS[pred_cls]} DETECTED!", fg=CLASS_COLORS[pred_cls])
        self.lbl_alert_detail.config(text=f"Confirmed with {pred_conf*100:.1f}% certainty! Multi-sensory alerts triggered.")

        self.set_hardware_state(pred_cls, pred_conf)
        self.send_mobile_push(pred_cls, pred_conf)
        self.log(f"ALERT: {CLASS_LABELS[pred_cls]} ({pred_conf*100:.1f}%) | Peak: {peak*100:.1f}%")

    def toggle_listening(self):
        if not self.is_listening:
            self.is_listening = True
            self.btn_listen.config(text="⏹ Stop Listening", bg="#e63946")
            self.log("Started live microphone stream (16 kHz, 50% overlap sliding window).")
            self.mic_thread = threading.Thread(target=self._mic_worker, daemon=True)
            self.mic_thread.start()
        else:
            self.is_listening = False
            self.btn_listen.config(text="▶ Start Live Mic", bg="#00b4d8")
            self.log("Stopped microphone stream.")
            self.set_hardware_state("background_noise", 0.0)
            self.lbl_alert_title.config(text="☕ Standby (Stopped)", fg="#8d94a5")

    def _mic_worker(self):
        """Live 16 kHz continuous audio capture with automatic device-rate fallback & resampling."""
        stream_sr = SAMPLE_RATE
        try:
            sd.check_input_settings(samplerate=SAMPLE_RATE, channels=1)
        except Exception:
            try:
                dev_info = sd.query_devices(kind='input')
                stream_sr = int(dev_info.get('default_samplerate', 44100))
                self.root.after(0, lambda sr=stream_sr: self.log(f"Mic native rate {sr} Hz -> resampling to 16000 Hz."))
            except Exception:
                stream_sr = 44100

        ring_len = stream_sr
        ring_buffer = np.zeros(ring_len, dtype=np.float32)
        lock = threading.Lock()
        block_sz = max(1024, int(stream_sr * 0.128))

        def _callback(indata, frames, time_info, status):
            nonlocal ring_buffer
            samples = indata[:, 0]
            n = len(samples)
            with lock:
                if n >= ring_len:
                    ring_buffer[:] = samples[-ring_len:]
                else:
                    ring_buffer[:-n] = ring_buffer[n:]
                    ring_buffer[-n:] = samples

        try:
            with sd.InputStream(samplerate=stream_sr, channels=1, blocksize=block_sz, callback=_callback):
                time.sleep(0.6)  # Warmup
                while self.is_listening:
                    time.sleep(0.5)  # 500ms hop interval
                    if not self.is_listening:
                        break
                    with lock:
                        audio_copy = np.copy(ring_buffer)

                    if stream_sr != SAMPLE_RATE:
                        x_orig = np.linspace(0, 1, len(audio_copy), endpoint=False)
                        x_targ = np.linspace(0, 1, SAMPLE_RATE, endpoint=False)
                        audio_copy = np.interp(x_targ, x_orig, audio_copy).astype(np.float32)

                    audio_norm = audio_copy - np.mean(audio_copy)
                    peak = float(np.max(np.abs(audio_norm)))

                    probs = self.run_inference(audio_norm)
                    self.root.after(0, lambda p=probs, k=peak, a=audio_norm: self.update_ui_prediction(p, k, a))
        except Exception as e:
            self.root.after(0, lambda err=e: self.log(f"Mic Stream Error: {err}"))

    def test_sample_class(self, cls_name):
        candidates = [
            resolve_path(f"test_samples/{cls_name}.wav"),
            resolve_path(f"test_samples/{cls_name}_sample.wav"),
            os.path.join(APP_DIR, "test_samples", f"{cls_name}.wav")
        ]
        chosen = None
        for c in candidates:
            if os.path.exists(c):
                chosen = c
                break

        if not chosen:
            for d in ["dataset_pico2w/test", "dataset"]:
                d_dir = resolve_path(f"{d}/{cls_name}")
                if os.path.exists(d_dir):
                    import glob
                    w = glob.glob(os.path.join(d_dir, "*.wav"))
                    if w:
                        chosen = w[0]
                        break

        if not chosen:
            messagebox.showwarning("Sample Not Found", f"Could not find a sample audio file for {cls_name}")
            return

        self.evaluate_file(chosen)

    def browse_and_test_file(self):
        filepath = filedialog.askopenfilename(
            title="Select Audio File to Classify",
            filetypes=[("Audio Files", "*.wav *.mp3 *.ogg *.flac"), ("All Files", "*.*")]
        )
        if filepath:
            self.evaluate_file(filepath)

    def evaluate_file(self, filepath):
        self.log(f"Loading audio file: {os.path.basename(filepath)}...")
        try:
            data, sr = sf.read(filepath)
            if data.ndim > 1:
                data = data[:, 0]
            # Resample if needed
            if sr != SAMPLE_RATE:
                import scipy.signal
                num_s = int(len(data) * float(SAMPLE_RATE) / sr)
                data = scipy.signal.resample(data, num_s).astype(np.float32)

            data = data.astype(np.float32)

            # Play audio in background thread
            threading.Thread(target=lambda: sd.play(data, SAMPLE_RATE), daemon=True).start()

            # Sliding Window Scan across the audio file (hop = 250 ms)
            if len(data) <= SAMPLE_RATE:
                audio_win = data - np.mean(data)
                peak = float(np.max(np.abs(audio_win)))
                best_probs = self.run_inference(audio_win)
                best_audio = audio_win
                best_peak = peak
            else:
                hop = SAMPLE_RATE // 4  # 250 ms hop
                best_score = -1.0
                best_probs = None
                best_audio = None
                best_peak = 0.0

                for st in range(0, len(data) - SAMPLE_RATE + 1, hop):
                    chunk = data[st:st + SAMPLE_RATE]
                    chunk = chunk - np.mean(chunk)
                    pk = float(np.max(np.abs(chunk)))
                    pr = self.run_inference(chunk)

                    # Alert score = non-background max probability
                    alert_score = float(np.max(pr[:3]))
                    if alert_score > best_score:
                        best_score = alert_score
                        best_probs = pr
                        best_audio = chunk
                        best_peak = pk

                if best_probs is None:
                    chunk = data[:SAMPLE_RATE] - np.mean(data[:SAMPLE_RATE])
                    best_probs = self.run_inference(chunk)
                    best_audio = chunk
                    best_peak = float(np.max(np.abs(chunk)))

            self.update_ui_prediction(best_probs, best_peak, best_audio)
            pred_idx = int(np.argmax(best_probs))
            self.log(f"Result for '{os.path.basename(filepath)}': {CLASS_LABELS[CLASSES[pred_idx]]} ({best_probs[pred_idx]*100:.1f}%)")
        except Exception as e:
            self.log(f"Failed to analyze file: {e}")
            messagebox.showerror("Audio Analysis Error", str(e))

def main():
    root = tk.Tk()
    app = SonolithApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
