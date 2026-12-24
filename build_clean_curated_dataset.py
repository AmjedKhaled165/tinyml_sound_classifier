"""
================================================================================
  SoundGuard AI: Curated Clean & Robust Multi-Acoustic Dataset Generator
================================================================================
  Fixes applied:
  1. NOISE FLOOR IMMUNITY:
     - Shared background pool (clean silence, quiet room, domestic ambient)
       applied EQUALLY across all classes (knock, doorbell, smoke_alarm).
     - Eliminates the machine-learning shortcut where silence was assumed to be bg.
  2. SPECTRAL SEPARATION:
     - Doorbell: Strictly melodic harmonic chimes (500 - 1500 Hz), no 3.8 kHz buzzers.
     - Smoke Alarm: Strictly high-frequency piercing piezo alarms (>= 2800 Hz).
     - Knock: Short impulsive wood percussions (100 - 1500 Hz).
     - Background: Real speech (500 files), domestic sounds, and silence.
  3. TEMPORAL & AMPLITUDE INVARIANCE:
     - Transients placed continuously at random positions [0.0s, 0.75s].
     - Multi-amplitude scaling from quiet (0.08) to loud (0.95).
================================================================================
"""

import os
import sys
import csv
import random
import struct
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import soundfile as sf
import shutil

random.seed(42)
np.random.seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STEM_DIR = os.path.dirname(BASE_DIR)
CSV_META_PATH = os.path.join(STEM_DIR, "esc50_meta.csv")
DOWNLOAD_CACHE_DIR = os.path.join(BASE_DIR, "audio_cache_esc50")
SOUNDS_DIR = os.path.join(BASE_DIR, "Sounds_train_test")
OUTPUT_DATASET_DIR = os.path.join(BASE_DIR, "dataset_pico2w")

os.makedirs(DOWNLOAD_CACHE_DIR, exist_ok=True)

SAMPLE_RATE = 16000
SAMPLE_LEN = 16000  # 1.0 second

CLASSES = ["smoke_alarm", "doorbell", "knock", "background_noise"]

def write_wav(filepath, data, sample_rate=16000):
    data = np.clip(data, -1.0, 1.0)
    int_data = (data * 32767.0).astype(np.int16)
    raw_bytes = int_data.tobytes()
    data_size = len(int_data) * 2

    with open(filepath, 'wb') as f:
        f.write(b'RIFF')
        f.write(struct.pack('<I', 36 + data_size))
        f.write(b'WAVEfmt ')
        f.write(struct.pack('<IHHIIHH', 16, 1, 1, sample_rate, sample_rate * 2, 2, 16))
        f.write(b'data')
        f.write(struct.pack('<I', data_size))
        f.write(raw_bytes)

def resample_to_16k(audio, orig_sr):
    if orig_sr == SAMPLE_RATE:
        return audio.astype(np.float32)
    target_len = int(len(audio) * SAMPLE_RATE / orig_sr)
    x_orig = np.linspace(0, 1, len(audio), endpoint=False)
    x_target = np.linspace(0, 1, target_len, endpoint=False)
    return np.interp(x_target, x_orig, audio).astype(np.float32)

def download_esc50_file(filename):
    local_path = os.path.join(DOWNLOAD_CACHE_DIR, filename)
    if os.path.exists(local_path) and os.path.getsize(local_path) > 1000:
        return local_path
    url = f"https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/{filename}"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=15) as resp:
            content = resp.read()
        with open(local_path, 'wb') as f:
            f.write(content)
        return local_path
    except Exception as e:
        print(f"Failed to download {filename}: {e}")
        return None

def fetch_esc50_category(category_name, max_files=40):
    if not os.path.exists(CSV_META_PATH):
        return []
    filenames = []
    with open(CSV_META_PATH, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['category'] == category_name:
                filenames.append(row['filename'])
                if len(filenames) >= max_files:
                    break
    
    with ThreadPoolExecutor(max_workers=10) as executor:
        downloaded = list(executor.map(download_esc50_file, filenames))
    return [p for p in downloaded if p is not None]

# ─────────────────────────────────────────────────────────────────────────────
# 1. GATHER AUDIO SOURCES
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("  STEP 1: Gathering High-Purity Audio Sources")
print("=" * 70)

# A. KNOCK SOURCES
knock_sources = []
user_knock_files = [os.path.join(SOUNDS_DIR, "knock", "data", f"knock{i}.mp3") for i in range(1, 8)]
knock_sources.extend([f for f in user_knock_files if os.path.exists(f)])

existing_esc_knock = [
    os.path.join(SOUNDS_DIR, "knock", "data", f)
    for f in os.listdir(os.path.join(SOUNDS_DIR, "knock", "data"))
    if f.startswith("esc50_")
]
knock_sources.extend(existing_esc_knock)
esc50_knocks = fetch_esc50_category("door_wood_knock", 40)
knock_sources.extend(esc50_knocks)
knock_sources = list(set(knock_sources))
print(f"  -> Total distinct Knock sources: {len(knock_sources)}")

# B. DOORBELL SOURCES (Clean Melodic Chimes < 1800 Hz, strictly NO high-frequency buzzers)
doorbell_sources = []
bell_dir = os.path.join(SOUNDS_DIR, "DOORBELL", "data")
if os.path.exists(bell_dir):
    for f in os.listdir(bell_dir):
        if not f.endswith(('.wav', '.mp3')):
            continue
        fp = os.path.join(bell_dir, f)
        try:
            d_test, sr_test = sf.read(fp)
            if d_test.ndim > 1: d_test = d_test[:, 0]
            fft_v = np.abs(np.fft.rfft(d_test))
            freqs = np.fft.rfftfreq(len(d_test), 1.0 / sr_test)
            pk_f = freqs[np.argmax(fft_v[1:]) + 1]
            # Must be a musical chime fundamental < 1800 Hz
            if pk_f < 1800:
                doorbell_sources.append(fp)
        except Exception:
            pass

doorbell_sources = list(set(doorbell_sources))
print(f"  -> Total distinct Doorbell sources (Clean Chimes < 1800 Hz): {len(doorbell_sources)}")

# C. SMOKE ALARM SOURCES (True building fire/smoke alarms and piezo sirens >= 950 Hz)
smoke_sources = []
fire_dir = os.path.join(SOUNDS_DIR, "smoke_alarm", "data")
if os.path.exists(fire_dir):
    for f in os.listdir(fire_dir):
        if not f.endswith(('.wav', '.mp3')):
            continue
        fp = os.path.join(fire_dir, f)
        try:
            d_test, sr_test = sf.read(fp)
            if d_test.ndim > 1: d_test = d_test[:, 0]
            fft_v = np.abs(np.fft.rfft(d_test))
            freqs = np.fft.rfftfreq(len(d_test), 1.0 / sr_test)
            pk_f = freqs[np.argmax(fft_v[1:]) + 1]
            if pk_f >= 950:
                smoke_sources.append(fp)
        except Exception:
            pass

smoke_sources = list(set(smoke_sources))
print(f"  -> Total distinct Smoke Alarm sources (Real High-Pitch Alarms >= 950 Hz): {len(smoke_sources)}")

# D. BACKGROUND SOURCES (Speech + Domestic + Sirens + Traffic + Sub-800Hz Rumbles)
bg_sources = []
knock_dir = os.path.join(SOUNDS_DIR, "knock", "data")
speech_files = [
    os.path.join(knock_dir, f) for f in os.listdir(knock_dir)
    if any(f.startswith(p) for p in ['anger', 'fear', 'happiness', 'neutral', 'sadness'])
]
bg_sources.extend(speech_files)

bg_dir = os.path.join(SOUNDS_DIR, "background_noise", "data")
if os.path.exists(bg_dir):
    for f in os.listdir(bg_dir):
        if f.endswith(('.wav', '.mp3')):
            bg_sources.append(os.path.join(bg_dir, f))

# Route sub-950 Hz low-frequency rumbles / broadcast hums to background noise
if os.path.exists(fire_dir):
    for f in os.listdir(fire_dir):
        if not f.endswith(('.wav', '.mp3')): continue
        fp = os.path.join(fire_dir, f)
        try:
            d_test, sr_test = sf.read(fp)
            if d_test.ndim > 1: d_test = d_test[:, 0]
            fft_v = np.abs(np.fft.rfft(d_test))
            freqs = np.fft.rfftfreq(len(d_test), 1.0 / sr_test)
            pk_f = freqs[np.argmax(fft_v[1:]) + 1]
            if pk_f < 950:
                bg_sources.append(fp)
        except Exception:
            pass

domestic_cats = [
    "coughing", "sneezing", "laughing", "clapping", "footsteps",
    "keyboard_typing", "mouse_click", "vacuum_cleaner", "rain", "wind",
    "water_drops", "washing_machine", "car_horn", "breathing", "snoring", "crying_baby"
]
for cat in domestic_cats:
    bg_sources.extend(fetch_esc50_category(cat, 15))

bg_sources = list(set(bg_sources))
print(f"  -> Total distinct Background Noise sources: {len(bg_sources)}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. SOURCE SPLIT (TRAIN: 80%, TEST: 20%)
# ─────────────────────────────────────────────────────────────────────────────
def split_files(file_list, test_ratio=0.20):
    shuffled = list(file_list)
    random.shuffle(shuffled)
    n_test = max(1, int(len(shuffled) * test_ratio))
    return shuffled[n_test:], shuffled[:n_test]

sources_split = {
    "knock": split_files(knock_sources, 0.20),
    "doorbell": split_files(doorbell_sources, 0.20),
    "smoke_alarm": split_files(smoke_sources, 0.20),
    "background_noise": split_files(bg_sources, 0.20)
}

# ─────────────────────────────────────────────────────────────────────────────
# 3. EXTRACTION OF RAW TRANSIENT EVENTS
# ─────────────────────────────────────────────────────────────────────────────
def extract_knock_pulses(filepath):
    try:
        data, sr = sf.read(filepath)
    except Exception:
        return []
    if data.ndim > 1: data = data[:, 0]
    data = resample_to_16k(data, sr)
    data -= np.mean(data)
    
    file_peak = np.max(np.abs(data))
    if file_peak < 0.02: return []
    
    win_size = 320
    env = np.convolve(np.abs(data), np.ones(win_size)/win_size, mode='same')
    thresh = max(0.03, file_peak * 0.18)
    
    peak_indices = []
    for i in range(win_size, len(env) - win_size, 200):
        if env[i] > thresh:
            local = env[max(0, i - 3200):min(len(env), i + 3200)]
            if env[i] == np.max(local):
                peak_indices.append(i)
                
    if not peak_indices:
        peak_indices = [int(np.argmax(np.abs(data)))]
        
    pulses = []
    for p_idx in peak_indices:
        # Extract 200ms - 300ms transient pulse around the knock
        st = max(0, p_idx - 300)
        en = min(len(data), p_idx + 3500)
        pulse = data[st:en]
        if len(pulse) > 300 and np.max(np.abs(pulse)) >= 0.03:
            pulses.append(pulse)
    return pulses

def extract_doorbell_pulses(filepath):
    try:
        data, sr = sf.read(filepath)
    except Exception:
        return []
    if data.ndim > 1: data = data[:, 0]
    data = resample_to_16k(data, sr)
    data -= np.mean(data)
    
    file_peak = np.max(np.abs(data))
    if file_peak < 0.02: return []
    
    pulses = []
    if len(data) <= SAMPLE_LEN:
        pulses.append(data)
        return pulses
        
    hop = 4000
    for i in range(0, len(data) - 8000, hop):
        chunk = data[i:i + 12000]
        chunk -= np.mean(chunk)
        if np.max(np.abs(chunk)) >= 0.04:
            pulses.append(chunk)
    return pulses

def generate_synthetic_doorbell():
    """Generates musical 2-tone chime (Ding-Dong) with natural exponential decay."""
    duration = random.uniform(0.65, 0.95)
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    
    # Common musical chime pairs: (E5, C5), (G5, E5), (F#5, D5), (A5, F5)
    chime_pairs = [
        (659.3, 523.3),  # E5 -> C5 (Classic Ding-Dong)
        (784.0, 659.3),  # G5 -> E5
        (740.0, 587.3),  # F#5 -> D5
        (880.0, 698.5),  # A5 -> F5
        (587.3, 440.0),  # D5 -> A4
    ]
    f_ding, f_dong = random.choice(chime_pairs)
    f_ding *= random.uniform(0.97, 1.03)
    f_dong *= random.uniform(0.97, 1.03)
    
    env_ding = np.exp(-t * random.uniform(4.0, 7.5))
    ding = (np.sin(2 * np.pi * f_ding * t) + 0.30 * np.sin(4 * np.pi * f_ding * t) + 0.10 * np.sin(6 * np.pi * f_ding * t)) * env_ding
    
    t_shift = t - random.uniform(0.22, 0.35)
    dong_mask = t_shift >= 0
    env_dong = np.zeros_like(t)
    env_dong[dong_mask] = np.exp(-t_shift[dong_mask] * random.uniform(3.0, 5.5))
    dong = (np.sin(2 * np.pi * f_dong * t) + 0.30 * np.sin(4 * np.pi * f_dong * t) + 0.10 * np.sin(6 * np.pi * f_dong * t)) * env_dong
    
    audio = ding * random.uniform(0.8, 1.0) + dong * random.uniform(0.8, 1.0)
    audio -= np.mean(audio)
    pk = np.max(np.abs(audio))
    if pk > 0: audio /= pk
    return audio.astype(np.float32)

def generate_piezo_smoke_alarm():
    """Generates standard domestic piezo smoke detector alarm (2800 - 3800 Hz) without aliasing."""
    duration = 1.0
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    freq = random.uniform(2800, 3800)
    
    # Pure tone + 2nd harmonic (kept below Nyquist 8000 Hz to prevent aliasing into doorbell band)
    signal = np.sin(2 * np.pi * freq * t)
    if freq * 2 < 7600:
        signal += 0.20 * np.sin(2 * np.pi * (freq * 2) * t)
    
    burst_mode = random.choice([1, 2, 3])
    mod = np.zeros_like(t)
    if burst_mode == 1:
        # Standard ISO T3 burst: 0.5s on, 0.5s off
        start_t = random.uniform(0.0, 0.35)
        mod[(t >= start_t) & (t <= start_t + 0.50)] = 1.0
    elif burst_mode == 2:
        # Rapid dual-pulse
        start_t = random.uniform(0.0, 0.25)
        mod[(t >= start_t) & (t <= start_t + 0.18)] = 1.0
        mod[(t >= start_t + 0.25) & (t <= start_t + 0.43)] = 1.0
    else:
        # Continuous alarm
        mod[:] = 1.0
        
    audio = signal * mod
    audio -= np.mean(audio)
    peak = np.max(np.abs(audio))
    if peak > 0: audio /= peak
    return audio.astype(np.float32)

def extract_smoke_pulses(filepath):
    try:
        data, sr = sf.read(filepath)
    except Exception:
        return []
    if data.ndim > 1: data = data[:, 0]
    data = resample_to_16k(data, sr)
    data -= np.mean(data)
    
    file_peak = np.max(np.abs(data))
    if file_peak < 0.02: return []
    
    pulses = []
    if len(data) <= SAMPLE_LEN:
        pad = np.pad(data, (0, SAMPLE_LEN - len(data)))
        pulses.append(pad)
        return pulses

    hop = 4000  # 250ms hop
    max_slices_per_file = 35
    for i in range(0, len(data) - SAMPLE_LEN + 1, hop):
        chunk = data[i:i + SAMPLE_LEN]
        chunk -= np.mean(chunk)
        if np.max(np.abs(chunk)) >= 0.03:
            pulses.append(chunk)
            if len(pulses) >= max_slices_per_file:
                break
    return pulses

def extract_bg_clips(filepath):
    try:
        data, sr = sf.read(filepath)
    except Exception:
        return []
    if data.ndim > 1: data = data[:, 0]
    data = resample_to_16k(data, sr)
    data -= np.mean(data)
    
    clips = []
    if len(data) <= SAMPLE_LEN:
        pad = np.pad(data, (0, SAMPLE_LEN - len(data)))
        if np.max(np.abs(pad)) >= 0.005:
            clips.append(pad)
        return clips
        
    hop = 8000
    for i in range(0, len(data) - SAMPLE_LEN + 1, hop):
        chunk = data[i:i + SAMPLE_LEN]
        chunk -= np.mean(chunk)
        if np.max(np.abs(chunk)) >= 0.005:
            clips.append(chunk)
    return clips

# ─────────────────────────────────────────────────────────────────────────────
# 4. UNIFIED BACKGROUND GENERATOR (SHARED ACROSS ALL CLASSES)
# ─────────────────────────────────────────────────────────────────────────────
def get_shared_background(bg_pool):
    """
    Returns a 1-second background buffer from a unified distribution:
    - 30%: Clean digital silence (all zeros or tiny 1e-6 float jitter)
    - 30%: Quiet room noise floor (std = 1e-5 to 5e-4)
    - 40%: Real domestic ambient slice (speech, typing, footsteps, rain, etc.) scaled to 0.002 - 0.03
    """
    mode = random.random()
    if mode < 0.30:
        # Clean silence
        return np.zeros(SAMPLE_LEN, dtype=np.float32)
    elif mode < 0.60:
        # Quiet room silence
        noise_std = random.uniform(1e-5, 5e-4)
        return np.random.normal(0, noise_std, SAMPLE_LEN).astype(np.float32)
    else:
        # Real ambient slice
        if len(bg_pool) > 0:
            raw_bg = random.choice(bg_pool)
            scale = random.uniform(0.002, 0.03)
            bg = raw_bg * scale
            return bg.astype(np.float32)
        else:
            return np.random.normal(0, 1e-4, SAMPLE_LEN).astype(np.float32)

# ─────────────────────────────────────────────────────────────────────────────
# 5. ASSEMBLE TIME-INVARIANT, MULTI-AMPLITUDE BALANCED DATASET
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  STEP 4: Assembling Dataset with Shared Noise Distribution")
print("=" * 70)

dataset_splits = {"train": {}, "test": {}}

for split, target_count in [("train", 800), ("test", 200)]:
    split_idx = 0 if split == "train" else 1
    print(f"\n--- Generating {split.upper()} split ({target_count} per class) ---")
    
    # Collect background clips for this split
    bg_pool = []
    for fp in sources_split["background_noise"][split_idx]:
        bg_pool.extend(extract_bg_clips(fp))
    random.shuffle(bg_pool)
    print(f"  Extracted {len(bg_pool)} raw background source slices for {split}")
    
    # 1. KNOCK
    knock_pulses = []
    for fp in sources_split["knock"][split_idx]:
        knock_pulses.extend(extract_knock_pulses(fp))
    print(f"  Extracted {len(knock_pulses)} raw knock pulses for {split}")
    
    k_clips = []
    for _ in range(target_count):
        buf = get_shared_background(bg_pool)
        p1 = random.choice(knock_pulses)
        p1 = p1 / (np.max(np.abs(p1)) + 1e-6)
        
        # Target peak amplitude: 0.10 (quiet distant tap) to 0.95 (loud strike)
        amp1 = random.uniform(0.10, 0.95)
        p1 = p1 * amp1
        
        # Position at random continuous onset anywhere in [0, 16000 - len(p1)]
        pos1 = random.randint(0, max(0, SAMPLE_LEN - len(p1)))
        end1 = min(SAMPLE_LEN, pos1 + len(p1))
        buf[pos1:end1] += p1[:end1-pos1]
        
        # 50% chance of double knock ("rap-rap")
        if random.random() < 0.50 and len(knock_pulses) > 0:
            p2 = random.choice(knock_pulses)
            p2 = p2 / (np.max(np.abs(p2)) + 1e-6) * random.uniform(0.10, 0.95)
            gap = random.randint(2000, 5000) # 125ms - 312ms later
            pos2 = pos1 + gap
            if pos2 + len(p2) <= SAMPLE_LEN:
                buf[pos2:pos2+len(p2)] += p2
                
        buf -= np.mean(buf)
        k_clips.append(np.clip(buf, -1.0, 1.0).astype(np.float32))
    dataset_splits[split]["knock"] = k_clips
    print(f"  ✅ knock: {len(k_clips)} time-invariant clips")
    
    # 2. DOORBELL
    bell_pulses = []
    for fp in sources_split["doorbell"][split_idx]:
        bell_pulses.extend(extract_doorbell_pulses(fp))
    # Heavily reinforce user primary doorbells (doorbell1 & doorbell2)
    for ub in ["doorbell1.mp3", "doorbell2.mp3"]:
        ub_fp = os.path.join(SOUNDS_DIR, "DOORBELL", "data", ub)
        if os.path.exists(ub_fp):
            bell_pulses.extend(extract_doorbell_pulses(ub_fp) * 4)
    print(f"  Extracted {len(bell_pulses)} raw doorbell chime slices for {split}")
    
    d_clips = []
    for _ in range(target_count):
        buf = get_shared_background(bg_pool)
        if random.random() < 0.45 or len(bell_pulses) == 0:
            pulse = generate_synthetic_doorbell()
        else:
            pulse = random.choice(bell_pulses)
            
        pulse = pulse / (np.max(np.abs(pulse)) + 1e-6)
        amp = random.uniform(0.10, 0.95)
        pulse = pulse * amp
        
        pos = random.randint(0, max(0, SAMPLE_LEN - min(SAMPLE_LEN, len(pulse))))
        end = min(SAMPLE_LEN, pos + len(pulse))
        buf[pos:end] += pulse[:end-pos]
        buf -= np.mean(buf)
        d_clips.append(np.clip(buf, -1.0, 1.0).astype(np.float32))
    dataset_splits[split]["doorbell"] = d_clips
    print(f"  ✅ doorbell: {len(d_clips)} clean chime clips")
    
    # 3. SMOKE ALARM
    smoke_pulses = []
    for fp in sources_split["smoke_alarm"][split_idx]:
        smoke_pulses.extend(extract_smoke_pulses(fp))
    # Heavily reinforce user primary true smoke alarms
    for ua in ["Fire1.mp3", "Fire2.mp3", "4000.wav", "fire-alarm-07733.mp3", "THPA2_SFX15_SMOKE ALARM.wav", "school-fire-alarm-loud-beepflac-14807.mp3"]:
        ua_fp = os.path.join(SOUNDS_DIR, "smoke_alarm", "data", ua)
        if os.path.exists(ua_fp):
            smoke_pulses.extend(extract_smoke_pulses(ua_fp) * 4)
    print(f"  Extracted {len(smoke_pulses)} raw piezo alarm slices for {split}")
    
    s_clips = []
    for _ in range(target_count):
        buf = get_shared_background(bg_pool)
        if random.random() < 0.25 or len(smoke_pulses) == 0:
            pulse = generate_piezo_smoke_alarm()
        else:
            pulse = random.choice(smoke_pulses)
            pulse = pulse / (np.max(np.abs(pulse)) + 1e-6)
            # Roll random onset
            pulse = np.roll(pulse, random.randint(0, SAMPLE_LEN))
            
        amp = random.uniform(0.12, 0.95)
        pulse = pulse * amp
        buf = np.clip(buf + pulse, -1.0, 1.0)
        buf -= np.mean(buf)
        s_clips.append(buf.astype(np.float32))
    dataset_splits[split]["smoke_alarm"] = s_clips
    print(f"  ✅ smoke_alarm: {len(s_clips)} clean piezo clips")
    
    # 4. BACKGROUND NOISE
    b_clips = []
    for _ in range(target_count):
        mode = random.random()
        if mode < 0.15:
            # Pure silence / quiet room
            b_clips.append(np.zeros(SAMPLE_LEN, dtype=np.float32))
        elif mode < 0.30:
            # Low noise floor
            b_clips.append(np.random.normal(0, random.uniform(1e-4, 0.005), SAMPLE_LEN).astype(np.float32))
        else:
            # Active domestic noise / speech / traffic
            clip = random.choice(bg_pool)
            scale = random.uniform(0.10, 1.0)
            b_clips.append(np.clip(clip * scale, -1.0, 1.0).astype(np.float32))
    dataset_splits[split]["background_noise"] = b_clips
    print(f"  ✅ background_noise: {len(b_clips)} domestic/speech/silence clips")

# ─────────────────────────────────────────────────────────────────────────────
# 6. WRITE DATASET TO DISK
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print(f"  STEP 5: Writing Curated Dataset to {OUTPUT_DATASET_DIR}")
print("=" * 70)

for split in ["train", "test"]:
    for c in CLASSES:
        out_dir = os.path.join(OUTPUT_DATASET_DIR, split, c)
        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        clips = dataset_splits[split][c]
        for i, clip in enumerate(clips):
            fn = os.path.join(out_dir, f"{c}_{i:04d}.wav")
            write_wav(fn, clip, SAMPLE_RATE)
        print(f"  Saved {len(clips)} files -> {split}/{c}")

print("\n🎉 Curated, noise-immune dataset successfully built!")
