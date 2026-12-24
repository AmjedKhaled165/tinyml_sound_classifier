"""
========================================================================
 🎤 Sonolith — Room Microphone Data Recorder (In-Domain Capture)
========================================================================
 Captures real audio directly from your laptop microphone in your room:
   - 16,000 Hz, 16-bit Mono WAV format (matching Pico W exactly)
   - Splits recordings into exact 1.0-second training slices
   - Saves into: my_room_recordings/<class_name>/
========================================================================
"""

import os
import sys
import time
import struct
import numpy as np
import sounddevice as sd

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RECORDINGS_BASE = os.path.join(PROJECT_DIR, "my_room_recordings")

SAMPLE_RATE = 16000
DURATION = 1.0  # 1-second chunks
NUM_SAMPLES = int(SAMPLE_RATE * DURATION)

CLASSES = {
    "1": ("background_noise", "☕ BACKGROUND / ROOM NOISE", "Normal quiet room, talking, typing, chair creaks, fan noise"),
    "2": ("smoke_alarm",      "🔥 SMOKE ALARM",            "Play fire alarm sound from phone at various distances/angles"),
    "3": ("doorbell",         "🔔 DOORBELL",               "Play doorbell chime from phone at various distances"),
    "4": ("knock",            "🚪 KNOCK",                  "Knock on your desk or door with varying intensity")
}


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


def record_class(cls_name, display_name, prompt_tip, target_count=45):
    folder = os.path.join(RECORDINGS_BASE, cls_name)
    os.makedirs(folder, exist_ok=True)

    existing = len([f for f in os.listdir(folder) if f.endswith('.wav')])

    print("\n" + "=" * 65)
    print(f"  Recording Target: {display_name}")
    print(f"  Target: {target_count} samples (1.0s each)")
    print(f"  Instructions: {prompt_tip}")
    print(f"  Already in folder: {existing} samples")
    print("=" * 65)

    input("\n👉 Press [ENTER] when ready to start recording (or Ctrl+C to cancel)...")
    print("\n🔴 RECORDING IN PROGRESS...")
    print("   (Keep making the sound or playing audio naturally)\n")

    saved = 0
    for i in range(target_count):
        print(f"  [{i+1:02d}/{target_count:02d}] Recording 1 sec...", end="", flush=True)
        audio = sd.rec(frames=NUM_SAMPLES, samplerate=SAMPLE_RATE, channels=1, dtype='float32', blocking=True)
        audio = audio.flatten()
        audio -= np.mean(audio)  # Remove DC offset

        peak = np.max(np.abs(audio))

        # Check signal
        if cls_name != "background_noise" and peak < 0.02:
            print(f" ⚠️ Low volume (peak: {peak*100:.1f}%) - still saved.")
        else:
            print(f" ✅ Saved (peak: {peak*100:.1f}%)")

        idx = existing + saved
        filename = f"{cls_name}_room_{idx:04d}.wav"
        write_wav(os.path.join(folder, filename), audio, SAMPLE_RATE)
        saved += 1

    total_now = existing + saved
    print(f"\n🎉 Done! Saved {saved} new samples to: {folder}")
    print(f"   Total samples in {cls_name}: {total_now}")


def show_status():
    print("\n📊 Current Room Recordings Status:")
    print("-" * 50)
    for key, (cls_name, display_name, _) in CLASSES.items():
        folder = os.path.join(RECORDINGS_BASE, cls_name)
        count = len([f for f in os.listdir(folder) if f.endswith('.wav')]) if os.path.exists(folder) else 0
        meter = "█" * min(20, count // 2) + "░" * max(0, 20 - count // 2)
        print(f"  {display_name:<25s} [{meter}] {count:3d} samples")
    print("-" * 50)


def main():
    while True:
        print("\n" + "=" * 65)
        print("  🎤 Sonolith — Room Microphone In-Domain Data Collector")
        print("=" * 65)
        print("  1. Record ☕ BACKGROUND_NOISE  (Room silence, talking, typing, chair)")
        print("  2. Record 🔥 SMOKE_ALARM        (Fire alarm sound played from phone)")
        print("  3. Record 🔔 DOORBELL           (Doorbell chime played from phone)")
        print("  4. Record 🚪 KNOCK              (Desk knocks, door knocks)")
        print("  5. Record ALL 4 Classes sequentially (~3 minutes total)")
        print("  6. Show current recorded samples count")
        print("  0. Exit")
        print("=" * 65)

        choice = input("\n👉 Choose an option (0-6): ").strip()

        if choice == "0":
            print("\n👋 Goodbye!")
            break
        elif choice in ["1", "2", "3", "4"]:
            cls_name, display_name, tip = CLASSES[choice]
            record_class(cls_name, display_name, tip, target_count=45)
        elif choice == "5":
            for k in ["1", "2", "3", "4"]:
                cls_name, display_name, tip = CLASSES[k]
                record_class(cls_name, display_name, tip, target_count=45)
                time.sleep(1.0)
            show_status()
        elif choice == "6":
            show_status()
        else:
            print("❌ Invalid choice, please try again.")


if __name__ == "__main__":
    main()
