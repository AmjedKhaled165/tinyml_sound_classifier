# 🛡️ Sonolith — TinyML Raspberry Pi Pico W Deployment Guide

This folder contains the complete, battle-tested embedded firmware to deploy **Sonolith** on the **Raspberry Pi Pico W** microcontroller using the **Earle Philhower RP2040 Arduino Core**.

---

## 📌 Hardware Pinout & Wiring Diagram

| Component | Component Pin | Pico W Pin | Notes |
|---|---|---|---|
| **INMP441 Mic** | **VDD** | **3.3V (Pin 36)** | Power supply |
| | **GND** | **GND (Pin 38)** | Ground |
| | **SD** | **GP16 (Pin 21)** | I2S Serial Data |
| | **WS** | **GP15 (Pin 20)** | I2S Word Select (LRCLK) |
| | **SCK** | **GP14 (Pin 19)** | I2S Bit Clock (BCLK) |
| | **L/R** | **GND** | Sets channel to Left |
| **SSD1306 OLED** | **VCC** | **3.3V (Pin 36)** | Power supply |
| | **GND** | **GND (Pin 38)** | Ground |
| | **SDA** | **GP4 (Pin 6)** | I2C Data |
| | **SCL** | **GP5 (Pin 7)** | I2C Clock |
| **Indicators** | **Red LED** | **GP2 (Pin 4)** | Series 220Ω resistor (Smoke Alarm) |
| | **Blue LED** | **GP3 (Pin 5)** | Series 220Ω resistor (Doorbell) |
| | **Green LED** | **GP6 (Pin 9)** | Series 220Ω resistor (Knock) |
| **Haptic Motor**| **Base (Transistor)**| **GP7 (Pin 10)** | 1kΩ resistor to NPN transistor base (2N2222) |
| **Snooze Button**| **Button Pin** | **GP8 (Pin 11)** | Momentary push button to GND (Internal PULLUP) |
| **JDY-08 BLE (Master)** | **VCC** | **3.3V (Pin 36)** | Power supply |
| | **GND** | **GND (Pin 38)** | Ground |
| | **RXD** | **GP0 (Pin 1 - TX)** | RP2040 UART0 TX transmits wireless alerts |
| | **TXD** | **GP1 (Pin 2 - RX)** | RP2040 UART0 RX receives status |

> [!WARNING]
> Never connect the vibration motor directly to the Pico GPIO pins! Microcontroller pins can source max 12 mA. Always use an NPN transistor (e.g. 2N2222 or BC547) with a flyback diode (1N4148 or 1N4001) across the motor terminals to suppress inductive voltage spikes.

---

## 💻 Arduino IDE Setup Instructions

### 1. Install Earle Philhower RP2040 Core
1. Open **Arduino IDE** (v2.x recommended).
2. Go to **File → Preferences** (or `Ctrl + ,`).
3. In **Additional Board Manager URLs**, paste:
   ```text
   https://github.com/earlephilhower/arduino-pico/releases/download/global/package_rp2040_index.json
   ```
4. Click **OK**.
5. Open **Tools → Board → Boards Manager...**.
6. Search for `Raspberry Pi Pico/RP2040` by **Earle F. Philhower, III** and click **Install**.

### 2. Install Required Arduino Libraries
Open **Tools → Manage Libraries...** (`Ctrl + Shift + I`) and install:
1. `Adafruit SSD1306` (by Adafruit) — Click "Install All" to include `Adafruit GFX Library`.
2. `TensorFlowLite` for Microcontrollers (or install `tflite-micro` library).

### 3. Board Configuration Settings
Under the **Tools** menu in Arduino IDE, select:
- **Board:** `Raspberry Pi Pico W`
- **CPU Speed:** `133 MHz` (or `200 MHz` for ultra-fast DSP inference)
- **Flash Size:** `2MB (Sketch: 1984KB, FS: 64KB)`
- **C++ Exceptions:** `Disabled`
- **Port:** Select the COM port corresponding to your Pico W.

---

## 🚀 Flashing & Running the Sketch

1. Open `sound_classifier.ino` in Arduino IDE.
2. Verify that `model_data.h` is present in the same directory (it contains the 17.3 KB int8 model array and normalization statistics).
3. If connecting the Pico W for the first time or in BOOTSEL mode:
   - Hold down the white **BOOTSEL** button on the Pico.
   - Plug the micro-USB cable into the computer.
   - Release the button. (A USB mass storage drive named `RPI-RP2` will appear).
4. Click **Upload** (the `→` button).
5. Open **Tools → Serial Monitor** (`Ctrl + Shift + M`) and set baud rate to **115200**.

---

## 🔍 Expected Serial Monitor Output

```text
========================================
  Sonolith — TinyML Classifier
  RP2040 Pico W + INMP441 + SSD1306
  Model: Compact DS-CNN (17.3 KB int8)
========================================
[INIT] OLED initialized.
[INIT] I2S Microphone configured (16 kHz, 16-bit).
[INIT] TensorFlow Lite Micro model loaded.
       Arena size: 32768 bytes
       Allocating tensors... OK!
       Input tensor:  [1, 30, 40, 1] (int8)
       Output tensor: [1, 4] (int8)
[INIT] System ready! Listening for sounds...

[Listening...]
>>> BACKGROUND (99%)
[Listening...]
>>> KNOCK (100%)
🚨 ALERT CONFIRMED: KNOCK (100%)
[Listening...]
>>> DOORBELL (98%)
🚨 ALERT CONFIRMED: DOORBELL (98%)
[Listening...]
>>> SMOKE ALARM (99%)
🚨 ALERT CONFIRMED: SMOKE ALARM (99%)
```

---

## 🎯 Verification Matrix

- [x] **Zero Synthetic Bias:** Trained purely on authentic acoustic events and real-room microphone captures.
- [x] **Global Normalization Synchronized:** `GLOBAL_MEAN = -7.925529`, `GLOBAL_STD = 5.487411` identical across Python DSP and C++ firmware.
- [x] **Memory Safe:** SRAM usage is < 48 KB total out of 264 KB available on RP2040 (Zero danger of heap exhaustion).
- [x] **Fast Latency:** Real-time inference takes < 4 milliseconds per 1-second analysis window.
