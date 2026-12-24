# 📳 Sonolith — Wearable Smart Wristband Receiver

Complete engineering guide for wiring, assembling, and flashing the **Sonolith Wearable Smart Wristband** for Deaf and Hard-of-Hearing individuals using the ultra-compact **Raspberry Pi RP2040-Zero** and **JDY-08 Bluetooth BLE** module.

---

## 🎯 Architecture Overview

The Sonolith ecosystem is built entirely on the **Raspberry Pi RP2040** architecture (Dual-Core ARM Cortex-M0+ @ 133 MHz):
1. **Central Wall Station:**
   * Powered by **Raspberry Pi Pico W** with **INMP441** digital I2S microphone (TinyML edge classifier), **SSD1306 OLED**, status LEDs, and a **JDY-08 (Master)** BLE module over `Serial1` (GP0 TX / GP1 RX).
2. **Wearable Smart Wristband:**
   * Ultra-compact, lightweight wrist wearable.
   * Houses the **Waveshare RP2040-Zero**, **JDY-08 (Slave)** BLE module, and a **3V Coin Vibration Motor**.
   * Employs a non-blocking `millis()` state machine to produce distinct haptic pulse patterns:
     * **`'K'` (Door Knock):** Medium haptic vibration (2 quick pulses @ ~60% PWM).
     * **`'D'` (Doorbell Chime):** Medium rhythmic vibration (3 sequential pulses @ ~65% PWM).
     * **`'S'` (Smoke / Fire Alarm):** **Continuous extreme haptic vibration @ 100% full battery power** for emergency awakening and evacuation.
     * **`'0'` (Stop / Silence):** Instant motor shutoff (0 ms latency).

---

## 🔌 Hardware Wiring & Pinout (RP2040-Zero)

| RP2040-Zero Pin | Connected Component | Function & Electrical Details |
|---|---|---|
| **3V3** | **JDY-08 VCC** | Clean 3.3V power supply for BLE module |
| **GND** | **JDY-08 GND** | Common circuit ground |
| **GP0 (TX)** | **JDY-08 RXD** | Hardware UART0 TX |
| **GP1 (RX)** | **JDY-08 TXD** | Hardware UART0 RX |
| **GP2 (PWM)** | **1kΩ Resistor -> 2N2222 Base** | Non-blocking PWM control signal for transistor base |
| **Transistor Collector** | **Vibration Motor (-)** | Switched ground path for motor with 1N4148 diode across terminals |
| **Transistor Emitter** | **GND** | System ground |
| **Vibration Motor (+)** | **3.3V / 3.7V Battery** | Power supply for coin vibration motor |
| **Flyback Diode** | **1N4148 or 1N4001** | Cathode to (+), Anode to Collector (Protects MCU from back-EMF) |
| **Power Supply** | **3.7V LiPo Battery + TP4056** | TP4056 OUT+ connected to 5V/VBUS on RP2040-Zero |

---

## ⚙️ Direct USB-Serial AT Passthrough (No External FTDI Adapter Needed)

You do not need any external FTDI / USB-to-UART adapter to configure the Bluetooth modules.
The firmware [wristband_receiver.ino](file:///c:/Users/asus/Downloads/STEM/tinyml_sound_classifier/arduino_deployment/wristband_receiver/wristband_receiver.ino) includes built-in **USB-Serial Passthrough**:

### Steps to Configure Wristband BLE Module (Slave):
1. Connect the **RP2040-Zero** via USB-C to your PC.
2. Open **Serial Monitor** in Arduino IDE at **115200 baud** with **Both NL & CR**.
3. Send the following AT commands directly in the serial monitor:
   ```text
   AT+HOSTEN0      -> Set module as Slave receiver (or AT+ROLE0)
   AT+MODE0        -> Transparent data transmission mode
   AT+BAUD4        -> Set baud rate to 9600 bps
   AT+NAME Sonolith_Wrist
   AT+RESET        -> Save settings and restart module
   ```

### Steps to Configure Wall Station BLE Module (Master):
Via the primary Pico W serial port:
```text
AT+HOSTEN1      -> Set module as Master transmitter (or AT+ROLE1)
AT+MODE0        -> Transparent data transmission mode
AT+CMODE1       -> Auto-connect to available Slave device
AT+BAUD4        -> Set baud rate to 9600 bps
AT+NAME Sonolith_Master
AT+RESET
```

---

## 💡 Verification & Testing:
1. When both units (Pico W and RP2040-Zero) are powered, the Bluetooth link automatically establishes within 2 seconds (LED turns from flashing to solid blue).
2. You can manually test the haptic motor from the Arduino Serial Monitor by typing:
   - **`K`** + Enter: 2 moderate pulses (Knock).
   - **`D`** + Enter: 3 distinct pulses (Doorbell).
   - **`S`** + Enter: Continuous maximum vibration (Smoke Alarm).
   - **`0`** + Enter: Instant motor stop.
