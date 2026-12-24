# Sonolith — Pure Acoustic TinyML & IoT Assistive System for Deaf/HoH

> Comprehensive safety and acoustic assistive system for Deaf and Hard-of-Hearing individuals, powered 100% on-device by **Acoustic TinyML (Deep DS-CNN)**. Features real-time wireless synchronization via **JDY-08 BLE** with a **Wearable Smart Wristband (RP2040-Zero)** to deliver distinct tactile haptic vibrations, combined with SSD1306 OLED visual feedback, multi-color LEDs, and instant mobile HTTPS notifications.

---

## 📋 Engineering Specifications (Dual-Unit Architecture)

### 1. Central Wall Station (Raspberry Pi Pico W):
| Component | Specification & Details |
|---|---|
| **Microcontroller (MCU)** | **Raspberry Pi Pico W** (Dual ARM Cortex-M0+ @ 133 MHz, 264 KB SRAM) |
| **Digital Microphone** | **INMP441** (24-bit I2S studio-grade microphone @ 16 kHz mono) |
| **Display** | **SSD1306 OLED** 128x64 pixels via I2C (GP4 SDA / GP5 SCL) |
| **Visual Indicators** | 3x LEDs (🔴 Red: Smoke Alarm, 🔵 Blue: Doorbell, 🟢 Green: Door Knock) |
| **Wireless Transceiver** | **JDY-08 Bluetooth BLE (Master)** via Hardware UART1 (GP0 TX / GP1 RX) |
| **Cancel / Snooze Button** | Momentary push button on **GP8** (Internal pull-up) to instantly silence alerts |
| **TinyML Architecture** | **Temporal DS-CNN int8 (24.5 KB)** with (5, 3) kernels for impulse & resonance separation |
| **Inference Accuracy** | **95.5% overall test split accuracy** (100% Knock, 94.5% Smoke, 90% Bell, 97.5% Room) |

---

### 2. Wearable Smart Wristband (Wearable RP2040-Zero):
| Component | Specification & Details |
|---|---|
| **Microcontroller** | **Waveshare RP2040-Zero** (Ultra-compact dual-core RP2040 embedded in wristband) |
| **BLE Receiver** | **JDY-08 BLE (Slave)** paired with Wall Station on Hardware UART0 (GP0/GP1 @ 9600 baud) |
| **Haptic Motor** | **3V Coin Vibration Motor** driven by 2N2222 NPN transistor with non-blocking PWM (GP2) |
| **Power Supply** | Rechargeable 3.7V LiPo Battery (150-300 mAh) + TP4056 Type-C Charging Module |

---

## 🎯 Haptic Intensity Mapping (Wrist Vibration Patterns)

| Acoustic Event | Detection Engine | BLE Protocol | Vibration Duty Cycle (PWM) | Wrist Haptic Feedback Pattern |
|---|---|:---:|---|---|
| 🚪 **Door Knock** | Edge TinyML | `'K'` | **Medium (~60% PWM: 150)** | 2 distinct, comfortable pulses |
| 🔔 **Doorbell Chime** | Edge TinyML | `'D'` | **Medium (~65% PWM: 165)** | 3 rhythmic, distinguishable pulses |
| 🔥 **Smoke / Fire Alarm** | Edge TinyML | `'S'` | **MAXIMUM EMERGENCY (100% PWM: 255)** | **Continuous rapid intense vibration for life safety** |
| 🛑 **Stop / Snooze** | Hardware Button (GP8) | `'0'` | **Motor OFF (0% PWM: 0)** | Immediate shutdown (0 ms latency) |

---

## 📂 Project Repository Structure

```text
tinyml_sound_classifier/
├── soundguard_app.py                  # Full desktop GUI with real-time mic streaming & audio tester
├── launcher.py                        # Autonomous dependency checker and launcher
├── Sonolith_AI.bat                  # One-click Windows runner
├── Run_Sonolith_AI.bat              # One-click Windows runner (English)
├── requirements.txt                   # Dependency package manifest
├── build_clean_curated_dataset.py     # Clean dataset preparation (800 balanced samples per class)
├── train_robust_dscnn.py              # Temporal DS-CNN training with int8 quantization
├── 05_build_standalone_package.py     # PyInstaller standalone bundler
├── model_output/
│   ├── sound_classifier.tflite        # Fully quantized int8 model (24.5 KB)
│   └── norm_config.json               # Input normalization constants
├── test_samples/                      # Quick-test audio clips (Smoke, Bell, Knock, Room)
├── arduino_deployment/
│   ├── sound_classifier/
│   │   ├── sound_classifier.ino       # Wall Station firmware (Pico W + INMP441 + OLED + JDY-08 Master)
│   │   └── model_data.h               # Model byte array & DSP constants for C++
│   ├── wristband_receiver/
│   │   ├── wristband_receiver.ino     # Wristband firmware (RP2040-Zero + JDY-08 Slave + PWM Motor)
│   │   └── README.md                  # Wristband wiring & AT pairing guide
│   └── README.md                      # Wall Station wiring and firmware flashing guide
└── wokwi_simulation/
    └── wokwi_soundguard_demo/
        └── wokwi_soundguard_demo.ino  # Online interactive Wokwi simulation for OLED, LEDs, BLE, HTTPS
```

---

## ⚡ Quick Start & Deployment

### 1. Central Wall Station (Pico W):
1. Open `arduino_deployment/sound_classifier/sound_classifier.ino` in Arduino IDE.
2. Select **Raspberry Pi Pico W** under Earle Philhower RP2040 core.
3. Click **Upload**.

### 2. Wearable Smart Wristband (RP2040-Zero):
1. Open `arduino_deployment/wristband_receiver/wristband_receiver.ino`.
2. Select **Raspberry Pi Pico / RP2040** board.
3. Click **Upload**.

### 3. PC GUI Simulator (Sonolith):
Double-click `Sonolith_AI.bat` to launch the real-time PC classifier with live microphone monitoring, mobile push alerts (ntfy.sh), and hardware emulation.
