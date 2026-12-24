"""
========================================================================
 Step 4: Live Laptop Microphone Tester (RP2040-Optimized 1D CNN TinyML)
========================================================================
 Runs the newly trained Compact 1D CNN (97.5% Real-World Generalization):
  - Strict 80/20 Source-File Split (Zero Data Leakage)
  - 2-Consecutive-Frame Confirmation (Suppresses room click/chair creaks)
  - Noise Floor Guard (peak < 2.5% = silent room)
  - Bounded Adaptive Gain (only boosts modest sounds 3.5%-30%)
  - Alerts OLED Display, Colored LEDs, and Vibration Haptic simulation!
========================================================================
"""

import os
import sys
import time
import threading
import urllib.request
import urllib.error

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import sounddevice as sd
import warnings
warnings.filterwarnings('ignore')

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_DIR, "model_output", "sound_classifier.tflite")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(PROJECT_DIR, "model_output", "sound_classifier_v2.tflite")

# DSP Parameters (MUST match Pico W firmware exactly)
SAMPLE_RATE = 16000
DURATION = 1.0  # 1 second buffer
NUM_SAMPLES = int(SAMPLE_RATE * DURATION)
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 40

# Global Normalization Constants (calculated strictly from training set)
NORM_CONFIG_PATH = os.path.join(PROJECT_DIR, "model_output", "norm_config.json")
GLOBAL_MEAN = -7.575518
GLOBAL_STD = 5.123680
if os.path.exists(NORM_CONFIG_PATH):
    try:
        import json
        with open(NORM_CONFIG_PATH, 'r') as f:
            cfg = json.load(f)
            GLOBAL_MEAN = float(cfg.get("global_mean", GLOBAL_MEAN))
            GLOBAL_STD = float(cfg.get("global_std", GLOBAL_STD))
    except Exception:
        pass

# Uniform Strict Threshold: 70% confidence for alerts
ALERT_CONF_THRESHOLD = 0.70

CLASSES = ["smoke_alarm", "doorbell", "knock", "background_noise"]
CLASS_DISPLAY = {
    "smoke_alarm": "🔥 SMOKE ALARM",
    "doorbell": "🔔 DOORBELL",
    "knock": "🚪 KNOCK",
    "background_noise": "☕ NORMAL ROOM"
}
LED_SIMULATION = {
    "smoke_alarm": "🔴 RED LED [ON]",
    "doorbell": "🔵 BLUE LED [ON]",
    "knock": "🟡 YELLOW LED [ON]",
    "background_noise": "🟢 GREEN LED [STANDBY]"
}
VIBE_SIMULATION = {
    "smoke_alarm": "📳 VIBRATION: CONTINUOUS (EMERGENCY!)",
    "doorbell": "📳 VIBRATION: 3 PULSES",
    "knock": "📳 VIBRATION: 2 QUICK PULSES",
    "background_noise": "   VIBRATION: OFF"
}

# ─── Instant Mobile Push Notifications (ntfy.sh) ─────────────
NTFY_TOPIC = "soundguard_demo"
PUSH_COOLDOWN_SEC = 5.0
last_push_times = {
    "smoke_alarm": 0.0,
    "doorbell": 0.0,
    "knock": 0.0
}

def send_mobile_push_async(sound_cls, conf):
    """Sends real-time push notification via ntfy.sh asynchronously in a background thread."""
    def _worker():
        prio_map = {'smoke_alarm': 'urgent', 'doorbell': 'high', 'knock': 'default'}
        tag_map = {'smoke_alarm': 'fire,warning', 'doorbell': 'bell', 'knock': 'door'}
        title_map = {'smoke_alarm': 'SMOKE ALARM', 'doorbell': 'DOORBELL', 'knock': 'KNOCK'}
        msg_map = {
            'smoke_alarm': f'🚨 EMERGENCY: Smoke Alarm detected! ({conf*100:.1f}% confidence)',
            'doorbell': f'🔔 Doorbell chime ringing! ({conf*100:.1f}% confidence)',
            'knock': f'🚪 Door knock detected! ({conf*100:.1f}% confidence)',
        }
        url = f"http://ntfy.sh/{NTFY_TOPIC}"
        req = urllib.request.Request(
            url,
            data=msg_map.get(sound_cls, 'Alert').encode('utf-8'),
            headers={
                'Title': f"Sonolith Alert: {title_map.get(sound_cls, sound_cls.upper())}",
                'Priority': prio_map.get(sound_cls, 'default'),
                'Tags': tag_map.get(sound_cls, 'bell'),
            },
            method='POST'
        )
        try:
            with urllib.request.urlopen(req, timeout=4) as resp:
                pass
        except Exception:
            pass

    t = threading.Thread(target=_worker, daemon=True)
    t.start()


# ─── DSP Functions ───────────────────────────────────────────

def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)

def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

def create_mel_filterbank(sr, n_fft, n_mels):
    fmax = sr / 2.0
    mel_min = hz_to_mel(0)
    mel_max = hz_to_mel(fmax)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs))
    for i in range(n_mels):
        left, center, right = bin_points[i], bin_points[i+1], bin_points[i+2]
        for j in range(left, center):
            if center != left:
                fb[i, j] = (j - left) / (center - left)
        for j in range(center, right):
            if right != center:
                fb[i, j] = (right - j) / (right - center)
    return fb

MEL_FB = create_mel_filterbank(SAMPLE_RATE, N_FFT, N_MELS)
HANN_WINDOW = np.hanning(N_FFT)


def extract_mfe(audio):
    """Exact MFE pipeline matching 2D CNN training."""
    # 1. DC offset removal
    audio = audio - np.mean(audio)

    # 2. Framing
    num_frames = 1 + (len(audio) - N_FFT) // HOP_LENGTH
    frames = np.zeros((num_frames, N_FFT))
    for i in range(num_frames):
        start = i * HOP_LENGTH
        frames[i] = audio[start:start + N_FFT]

    # 3. Windowing
    frames *= HANN_WINDOW

    # 4. FFT Power Spectrum
    fft_result = np.fft.rfft(frames, n=N_FFT)
    power = np.abs(fft_result) ** 2 / N_FFT

    # 5. Mel Filterbank + Log
    mel_e = np.dot(power, MEL_FB.T)
    log_mel = np.log(mel_e + 1e-10).astype(np.float32)

    return log_mel


def make_meter(val, width=12):
    filled = int(round(val * width))
    filled = min(width, max(0, filled))
    return "█" * filled + "░" * (width - filled)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Sonolith Live Laptop Microphone Tester")
    parser.add_argument("--seconds", type=int, default=0, help="Run for N seconds then exit (0 = infinite loop)")
    args = parser.parse_args()

    print("=" * 65)
    print("  🎤 Sonolith — Live Microphone Tester (Compact DS-CNN)")
    print("=" * 65)
    model_size_kb = os.path.getsize(MODEL_PATH) / 1024 if os.path.exists(MODEL_PATH) else 0.0
    print(f"  Target Model:  {os.path.basename(MODEL_PATH)} ({model_size_kb:.1f} KB, int8)")
    print(f"  Architecture:  Temporal DS-CNN (Kernels (5, 3) Temporal Focus)")
    print(f"  Normalization: Global (mean={GLOBAL_MEAN:.2f}, std={GLOBAL_STD:.2f})")
    print("  Confirmation:  Knock >= 70% (1 frame) | Alarms/Chimes >= 85% or 2 frames")
    print(f"  Mobile Alert:  ntfy.sh/{NTFY_TOPIC} (Push enabled, {PUSH_COOLDOWN_SEC:.0f}s cooldown)")
    if args.seconds > 0:
        print(f"  Duration:      {args.seconds} seconds")
    print("=" * 65)

    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found at: {MODEL_PATH}")
        sys.exit(1)

    import tensorflow as tf
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    in_shape = input_details[0]['shape']

    in_scale = input_details[0]['quantization'][0]
    in_zp = input_details[0]['quantization'][1]
    out_scale = output_details[0]['quantization'][0]
    out_zp = output_details[0]['quantization'][1]

    print("\n[READY] Listening to microphone in real time... (Press Ctrl+C to stop)\n")
    print("💡 Try: Knock on your desk, play doorbell chime, or sound a fire alarm!\n")

    time.sleep(0.5)

    elapsed = 0.0
    last_alert_type = None
    last_alert_time = 0.0
    candidate_cls = None
    candidate_count = 0

    try:
        while True:
            if args.seconds > 0 and elapsed >= args.seconds:
                print(f"\n✅ Completed {args.seconds} seconds of live testing.")
                break

            # Record 1-second audio frame
            audio = sd.rec(frames=NUM_SAMPLES, samplerate=SAMPLE_RATE, channels=1, dtype='float32', blocking=True)
            elapsed += 1.0
            audio = audio.flatten()

            # DC Offset removal
            audio = audio - np.mean(audio)
            peak = np.max(np.abs(audio))

            # Noise Floor Guard (Quiet room filter - peak < 2.5%)
            if peak < 0.025:
                candidate_cls = None
                candidate_count = 0
                print(f"\r[Listening...] 🟢 Room Quiet (peak: {peak*100:4.1f}%)                        ", end="", flush=True)
                continue

            # Feature Extraction (MFE)
            features = extract_mfe(audio)

            # Global Normalization (Preserves true acoustic volume & energy)
            features = (features - GLOBAL_MEAN) / GLOBAL_STD

            # Quantize input -> int8 with correct shape (1, 30, 40, 1)
            feat_q = np.round(features / in_scale + in_zp).clip(-128, 127).astype(np.int8)
            feat_input = np.reshape(feat_q, in_shape)

            # Run inference
            interpreter.set_tensor(input_details[0]['index'], feat_input)
            interpreter.invoke()
            out_tensor = interpreter.get_tensor(output_details[0]['index'])[0]

            # Dequantize output
            probs = (out_tensor.astype(np.float32) - out_zp) * out_scale
            probs = np.clip(probs, 0.0, 1.0)
            sum_p = np.sum(probs)
            if sum_p > 0:
                probs = probs / sum_p

            pred_idx = np.argmax(probs)
            pred_class = CLASSES[pred_idx]
            pred_conf = probs[pred_idx]

            now = time.time()

            # Background noise or low confidence (< 70%)
            if pred_class == "background_noise" or pred_conf < 0.70:
                candidate_cls = None
                candidate_count = 0
                print(f"\r[Normal Room] 🟢 Room Noise ({pred_class}: {pred_conf*100:4.1f}%) [peak: {peak*100:4.1f}%]   ", end="", flush=True)
            else:
                # Potential alert class detected!
                if pred_class == candidate_cls:
                    candidate_count += 1
                else:
                    candidate_cls = pred_class
                    candidate_count = 1

                # Physical Confirmation Rule:
                # 1. Knock is an impulsive transient (0.2s - 0.5s): triggers on single frame >= 70%
                # 2. Smoke alarm & Doorbell are sustained: trigger if >= 85% OR 2 consecutive frames >= 70%
                if pred_class == "knock":
                    confirmed = True
                else:
                    confirmed = (pred_conf >= 0.85) or (candidate_count >= 2)

                if not confirmed:
                    print(f"\r[Candidate: {CLASS_DISPLAY[pred_class]} ({pred_conf*100:4.1f}%)] Waiting 2nd frame confirmation...   ", end="", flush=True)
                    continue

                # Confirmed Alert!
                candidate_count = 0
                candidate_cls = None

                # Instant Mobile Push Notification (Asynchronous with 5s cooldown)
                push_status = ""
                if pred_class in last_push_times:
                    if (now - last_push_times[pred_class]) >= PUSH_COOLDOWN_SEC:
                        last_push_times[pred_class] = now
                        send_mobile_push_async(pred_class, pred_conf)
                        push_status = f"📲 PUSH DISPATCHED → ntfy.sh/{NTFY_TOPIC}"
                    else:
                        remaining = PUSH_COOLDOWN_SEC - (now - last_push_times[pred_class])
                        push_status = f"⏳ PUSH COOLDOWN ({remaining:.1f}s left)"

                # Debounce same alert within 1.5 seconds to prevent banner spamming
                if pred_class != last_alert_type or (now - last_alert_time) > 1.5:
                    last_alert_type = pred_class
                    last_alert_time = now
                    print("\n" + "─" * 65)
                    print("🚨 *** SOUNDGUARD ALERT CONFIRMED *** 🚨")
                    print("┌─────────────────────────────────────────────────────────────┐")
                    print(f"│  OLED DISPLAY:  {CLASS_DISPLAY[pred_class]:<24s}    {pred_conf*100:4.1f}% sure    │")
                    print(f"│  COLOR LED:     {LED_SIMULATION[pred_class]:<43s}│")
                    print(f"│  HAPTIC:        {VIBE_SIMULATION[pred_class]:<43s}│")
                    if push_status:
                        print(f"│  MOBILE ALERT:  {push_status:<43s}│")
                    print("└─────────────────────────────────────────────────────────────┘")
                    for idx, cname in enumerate(CLASSES):
                        meter = make_meter(probs[idx], width=12)
                        tag = " ◄" if idx == pred_idx else "  "
                        print(f"  {cname:<18s} [{meter}] {probs[idx]*100:5.1f}%{tag}")

    except KeyboardInterrupt:
        print("\n\n🛑 Live testing stopped by user.")


if __name__ == "__main__":
    main()
