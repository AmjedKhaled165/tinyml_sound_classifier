# 🌐 Sonolith — Wokwi Online Simulation Guide

This folder contains a complete simulation of the **Sonolith** system that you can run for free inside your browser at **[wokwi.com](https://wokwi.com)**!

---

## 🎯 What This Simulation Verifies:
1. **OLED Visual Interface:** Displays `Sonolith Listening...` and shows formatted alerts (`*** ALERT *** DOORBELL 97% sure`, `*** EMERGENCY *** SMOKE ALARM`, etc.).
2. **LED Visual Indicators:** Red, Blue, and Green LEDs light up per sound event.
3. **Stop / Snooze Button:** Pressing the red button on GP8 instantly dismisses the alert and turns off the LEDs.
4. **Real WiFi & Mobile Phone Notifications:** Wokwi connects to virtual WiFi (`Wokwi-GUEST`) and makes **real HTTP POST calls to `ntfy.sh/soundguard_demo`**, sending live notifications to your actual smartphone while you watch the simulation in your browser!

---

## 🚀 How to Run in 1 Minute on Wokwi:

1. Open your browser and go to: **[https://wokwi.com/projects/new/pi-pico-w](https://wokwi.com/projects/new/pi-pico-w)**
2. In the code editor tab (left side):
   - Replace the default code with the contents of [`wokwi_soundguard_demo.ino`](file:///c:/Users/asus/Downloads/STEM/tinyml_sound_classifier/wokwi_simulation/wokwi_soundguard_demo.ino).
3. Switch to the `diagram.json` tab (click on the tab or the 3 dots next to files):
   - Replace everything in `diagram.json` with the contents of [`diagram.json`](file:///c:/Users/asus/Downloads/STEM/tinyml_sound_classifier/wokwi_simulation/diagram.json).
4. Click the green **Play (▶)** button!
5. **Watch the magic happen:**
   - The SSD1306 OLED screen will turn on, show connecting to WiFi, and show IP.
   - The simulator will cycle between Doorbell, Smoke Alarm, and Knock.
   - The LEDs will light up with the correct colors.
   - Your smartphone (with the free `ntfy` app subscribed to `soundguard_demo`) will buzz with live notifications!
   - You can click the red button on the breadboard at any time to test the instant Stop/Snooze feature!
