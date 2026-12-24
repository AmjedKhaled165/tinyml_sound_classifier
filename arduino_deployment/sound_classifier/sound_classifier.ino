/*
- ======================================================================================
-  Sonolith — Final Tuned TinyML Sound Classifier for Raspberry Pi Pico 2 W (Base Station)
-  - Audio Input: INMP441 I2S Microphone (GP14=SCK, GP15=WS, GP16=SD, L/R=GND, VDD=3V3)
-  - External HC-05 Bluetooth (Serial1 on GP0/GP1, 9600 baud -> RP2040-Zero Wristband)
-  - No Local Vibration Motor (Haptics handled exclusively by RP2040-Zero Wristband)
-  - Pure Offline Mode (No WiFi / No ntfy.sh — Instant Boot, OLED + LEDs + BT Only)
-  - Anti-False-Alarm Spectral Guard
- ======================================================================================
 */

#include <I2S.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <math.h>

// ── TensorFlow Lite Micro Header Resolution ──
#if __has_include(<Chirale_TensorFlowLite.h>)
  #include <Chirale_TensorFlowLite.h>
#elif __has_include(<TensorFlowLite.h>)
  #include <TensorFlowLite.h>
#else
  #include <Chirale_TensorFlowLite.h>
#endif

#include <tensorflow/lite/micro/all_ops_resolver.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/schema/schema_generated.h>

// Trained DS-CNN Model and Global Normalization constants
#include "model_data.h"

// ═══════════════════════════════════════════════════════════
//  PIN DEFINITIONS
// ═══════════════════════════════════════════════════════════

#define BT_TX_PIN        0    // GP0 -> HC-05 RXD
#define BT_RX_PIN        1    // GP1 -> HC-05 TXD
#define BT_BAUD          9600

#define OLED_SDA         4    // GP4 -> OLED SDA
#define OLED_SCL         5    // GP5 -> OLED SCL
#define OLED_WIDTH       128
#define OLED_HEIGHT      64
#define OLED_ADDR        0x3C

#define LED_RED          3    // GP3 -> Smoke Alarm LED
#define LED_BLUE         8    // GP8 -> Doorbell LED
#define LED_GREEN        6    // GP6 -> Knock LED
#define BUTTON_STOP_PIN  7    // GP7 -> User Stop / Snooze Button (Active LOW)

// INMP441 I2S Microphone Pins (L/R MUST be tied to GND, VDD to 3V3)
#define I2S_SCK_PIN      14   // GP14 -> INMP441 SCK (BCLK)
// Note: INMP441 WS (LRCLK) MUST connect to GP15 (automatically BCLK + 1)
#define I2S_SD_PIN       16   // GP16 -> INMP441 SD (DOUT)

// Digital Gain Shift for INMP441 32-bit slot (calibrated from mic test):
// 16 = 1x (clean & unclipped), 15 = 2x (if mic feels too quiet)
#define MIC_GAIN_SHIFT   16

// ═══════════════════════════════════════════════════════════
//  DSP & DETECTION THRESHOLDS
// ═══════════════════════════════════════════════════════════

#define AUDIO_SR         16000
#define AUDIO_SAMPLES    16000
#define FFT_SIZE         1024
#define HOP_LEN          512
#define MEL_BINS         40
#define NUM_FRAMES       30
#define TOTAL_FEATURES   (NUM_FRAMES * MEL_BINS)
#define LOG_FLOOR        1e-10f

// Silence Gate: 1.5% of 32767 = 491
#define NOISE_FLOOR      491

// Per-class tuned thresholds
#define SMOKE_CONF_THRESH     0.75f  // Needs 2 consecutive frames >= 75%
#define SMOKE_FREQ_RATIO_MIN  0.35f  // High-freq (1.8-4.5kHz) / Low-freq (<1.2kHz) guard
#define DOORBELL_CONF_INSTANT 0.58f  // Triggers immediately on 1 frame >= 58%
#define DOORBELL_CONF_2FRAME  0.50f  // Or 2 consecutive frames >= 50%
#define KNOCK_CONF_THRESH     0.72f  // Triggers immediately on 1 frame >= 72%

#define ARENA_SIZE       (160 * 1024)

// ═══════════════════════════════════════════════════════════
//  RAM-OPTIMIZED GLOBALS
// ═══════════════════════════════════════════════════════════

I2S i2s(INPUT);
Adafruit_SSD1306 display(OLED_WIDTH, OLED_HEIGHT, &Wire, -1);

const tflite::Model*       tfl_model       = nullptr;
tflite::MicroInterpreter*  tfl_interpreter = nullptr;
TfLiteTensor*              tfl_input       = nullptr;
TfLiteTensor*              tfl_output      = nullptr;
alignas(16) uint8_t arena[ARENA_SIZE];

int16_t audio_buf[AUDIO_SAMPLES];
float features[TOTAL_FEATURES];
float frame_real[FFT_SIZE];
float frame_imag[FFT_SIZE];
float power_spec[FFT_SIZE / 2 + 1];
float hann_window[FFT_SIZE];
int bin_pts[MEL_BINS + 2];

const char* labels[] = {"SMOKE ALARM", "DOORBELL", "KNOCK", "BACKGROUND"};
const uint8_t led_pins[] = {LED_RED, LED_BLUE, LED_GREEN, 0};

bool oled_showing_listening = false;

// ═══════════════════════════════════════════════════════════
//  HC-05 UART (Serial1) WRISTBAND TRANSMITTER
// ═══════════════════════════════════════════════════════════

void send_ble_command(char cmd) {
    Serial1.write(cmd);
    Serial.print("[HC-05 UART] Wireless signal sent to wristband: '");
    Serial.print(cmd);
    Serial.println("'");
}

// ═══════════════════════════════════════════════════════════
//  FAST IN-PLACE RADIX-2 FFT
// ═══════════════════════════════════════════════════════════

static void radix2_fft(float* real, float* imag, int n) {
    int j = 0;
    for (int i = 0; i < n - 1; i++) {
        if (i < j) {
            float tr = real[i]; real[i] = real[j]; real[j] = tr;
            float ti = imag[i]; imag[i] = imag[j]; imag[j] = ti;
        }
        int k = n >> 1;
        while (k <= j) {
            j -= k;
            k >>= 1;
        }
        j += k;
    }

    for (int step = 1; step < n; step <<= 1) {
        int jump = step << 1;
        float angle_step = -(float)M_PI / (float)step;

        for (int m = 0; m < step; m++) {
            float angle = (float)m * angle_step;
            float wr = cosf(angle);
            float wi = sinf(angle);

            for (int i = m; i < n; i += jump) {
                int k = i + step;
                float tr = wr * real[k] - wi * imag[k];
                float ti = wr * imag[k] + wi * real[k];

                real[k] = real[i] - tr;
                imag[k] = imag[i] - ti;
                real[i] += tr;
                imag[i] += ti;
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════
//  COMPACT MEL FILTERBANK SETUP
// ═══════════════════════════════════════════════════════════

static float hz2mel(float hz) {
    return 2595.0f * log10f(1.0f + hz / 700.0f);
}

static float mel2hz(float mel) {
    return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f);
}

void init_dsp_tables() {
    for (int i = 0; i < FFT_SIZE; i++) {
        hann_window[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)i / (float)(FFT_SIZE - 1)));
    }

    const float fmin = 0.0f;
    const float fmax = (float)AUDIO_SR / 2.0f;
    const float mel_lo = hz2mel(fmin);
    const float mel_hi = hz2mel(fmax);

    for (int i = 0; i < MEL_BINS + 2; i++) {
        float mel = mel_lo + (mel_hi - mel_lo) * (float)i / (float)(MEL_BINS + 1);
        float hz = mel2hz(mel);
        bin_pts[i] = (int)floorf(((float)(FFT_SIZE + 1) * hz) / (float)AUDIO_SR);
        if (bin_pts[i] > (FFT_SIZE / 2)) bin_pts[i] = (FFT_SIZE / 2);
    }
}

// ═══════════════════════════════════════════════════════════
//  MFE FEATURE EXTRACTION + SPECTRAL RATIO
// ═══════════════════════════════════════════════════════════

float fire_spectral_ratio = 0.0f;

void extract_mfe() {
    float alarm_band_energy = 0.0f;
    float voice_band_energy = 0.0f;

    for (int fr = 0; fr < NUM_FRAMES; fr++) {
        int start = fr * HOP_LEN;

        for (int i = 0; i < FFT_SIZE; i++) {
            int idx = start + i;
            float sample = (idx < AUDIO_SAMPLES) ? ((float)audio_buf[idx] / 32768.0f) : 0.0f;
            frame_real[i] = sample * hann_window[i];
            frame_imag[i] = 0.0f;
        }

        radix2_fft(frame_real, frame_imag, FFT_SIZE);

        for (int k = 0; k <= (FFT_SIZE / 2); k++) {
            power_spec[k] = (frame_real[k] * frame_real[k] + frame_imag[k] * frame_imag[k]) / (float)FFT_SIZE;
        }

        for (int m = 0; m < MEL_BINS; m++) {
            int left   = bin_pts[m];
            int center = bin_pts[m + 1];
            int right  = bin_pts[m + 2];
            float energy = 0.0f;

            if (center > left) {
                float inv_up = 1.0f / (float)(center - left);
                for (int k = left; k < center; k++) {
                    energy += power_spec[k] * ((float)(k - left) * inv_up);
                }
            }
            if (right > center) {
                float inv_down = 1.0f / (float)(right - center);
                for (int k = center; k < right; k++) {
                    energy += power_spec[k] * ((float)(right - k) * inv_down);
                }
            }

            if (m <= 11) {
                voice_band_energy += energy;
            } else if (m >= 16 && m <= 34) {
                alarm_band_energy += energy;
            }

            features[fr * MEL_BINS + m] = logf(energy + LOG_FLOOR);
        }
    }

    fire_spectral_ratio = alarm_band_energy / (voice_band_energy + 1e-7f);

    for (int i = 0; i < TOTAL_FEATURES; i++) {
        features[i] = (features[i] - GLOBAL_MEAN) / GLOBAL_STD;
    }
}

bool verify_fire_alarm_frequency() {
    Serial.print("   [FIRE-FREQ-CHECK] Ratio: ");
    Serial.print(fire_spectral_ratio, 3);
    if (fire_spectral_ratio >= SMOKE_FREQ_RATIO_MIN) {
        Serial.println(" -> PASSED (High-pitched alarm tone)");
        return true;
    } else {
        Serial.println(" -> REJECTED (Normal noise / voice / knock)");
        return false;
    }
}

// ═══════════════════════════════════════════════════════════
//  STOP / SNOOZE BUTTON & LED CONTROL
// ═══════════════════════════════════════════════════════════

bool is_stop_button_pressed() {
    return (digitalRead(BUTTON_STOP_PIN) == LOW);
}

void leds_off() {
    digitalWrite(LED_RED, LOW);
    digitalWrite(LED_BLUE, LOW);
    digitalWrite(LED_GREEN, LOW);
}

bool wait_or_stop(int ms) {
    int elapsed = 0;
    while (elapsed < ms) {
        if (is_stop_button_pressed()) {
            leds_off();
            send_ble_command('0');
            oled_showing_listening = false;
            display.clearDisplay();
            display.setTextSize(1);
            display.setTextColor(SSD1306_WHITE);
            display.setCursor(20, 25);
            display.println("ALERT STOPPED");
            display.display();
            delay(400);
            return true;
        }
        delay(10);
        elapsed += 10;
    }
    return false;
}

// ═══════════════════════════════════════════════════════════
//  INMP441 I2S AUDIO CAPTURE & PREPROCESSING
// ═══════════════════════════════════════════════════════════

float last_peak_pct = 0.0f;

bool record_and_preprocess() {
    // Drain stale samples sitting in the I2S DMA buffer
    int drained = 0;
    int32_t dummy_l = 0, dummy_r = 0;
    while (i2s.available() >= 8 && drained < 2048) {
        i2s.read32(&dummy_l, &dummy_r);
        drained++;
    }

    // Record 1 second (16,000 samples @ 16 kHz) from INMP441 Left channel
    bool all_zero = true;
    for (int i = 0; i < AUDIO_SAMPLES; i++) {
        if ((i & 0xFF) == 0 && is_stop_button_pressed()) {
            return false;
        }

        int32_t l = 0, r = 0;
        i2s.read32(&l, &r);
        if (l != 0) all_zero = false;

        int32_t scaled = l >> MIC_GAIN_SHIFT;
        if (scaled > 32767)  scaled = 32767;
        if (scaled < -32768) scaled = -32768;
        audio_buf[i] = (int16_t)scaled;
    }

    if (all_zero) {
        Serial.println("[MIC WARNING] Reading all zeros! Check INMP441 wiring (VDD=3V3, L/R=GND, SCK=GP14, WS=GP15, SD=GP16).");
        delay(500);
        return false;
    }

    // DC offset removal & Peak calculation
    int64_t dc_sum = 0;
    for (int i = 0; i < AUDIO_SAMPLES; i++) {
        dc_sum += audio_buf[i];
    }
    int16_t dc_offset = (int16_t)(dc_sum / AUDIO_SAMPLES);
    int16_t max_abs = 0;

    for (int i = 0; i < AUDIO_SAMPLES; i++) {
        int32_t centered = (int32_t)audio_buf[i] - (int32_t)dc_offset;
        if (centered > 32767)  centered = 32767;
        if (centered < -32768) centered = -32768;
        audio_buf[i] = (int16_t)centered;

        int16_t abs_val = (audio_buf[i] < 0) ? -audio_buf[i] : audio_buf[i];
        if (abs_val > max_abs) max_abs = abs_val;
    }

    last_peak_pct = ((float)max_abs / 32768.0f) * 100.0f;

    if (max_abs < NOISE_FLOOR) {
        return false;
    }

    return true;
}

// ═══════════════════════════════════════════════════════════
//  TENSORFLOW LITE MICRO INFERENCE (INT8)
// ═══════════════════════════════════════════════════════════

int classify(float* confidence) {
    float   in_scale = tfl_input->params.scale;
    int32_t in_zp    = tfl_input->params.zero_point;

    int8_t* input_data = tfl_input->data.int8;
    for (int i = 0; i < TOTAL_FEATURES; i++) {
        int32_t q = (int32_t)roundf(features[i] / in_scale) + in_zp;
        if (q < -128) q = -128;
        if (q > 127)  q = 127;
        input_data[i] = (int8_t)q;
    }

    if (tfl_interpreter->Invoke() != kTfLiteOk) {
        Serial.println("[ERROR] TFLite invoke failed!");
        *confidence = 0.0f;
        return 3;
    }

    float   out_scale = tfl_output->params.scale;
    int32_t out_zp    = tfl_output->params.zero_point;

    float best_score = -999.0f;
    int   best_idx   = 0;

    Serial.print("  [Peak: ");
    Serial.print(last_peak_pct, 1);
    Serial.print("%] Scores: ");
    for (int i = 0; i < 4; i++) {
        float score = ((float)tfl_output->data.int8[i] - (float)out_zp) * out_scale;
        Serial.print(labels[i]);
        Serial.print(": ");
        Serial.print((int)(score * 100));
        Serial.print("%  ");
        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }
    Serial.print("| FreqRatio: ");
    Serial.println(fire_spectral_ratio, 2);

    *confidence = best_score;
    return best_idx;
}

// ═══════════════════════════════════════════════════════════
//  UI DISPLAY & WIRELESS WRISTBAND ALERTS
// ═══════════════════════════════════════════════════════════

void show_listening() {
    if (oled_showing_listening) return;

    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(18, 10);
    display.println("Sonolith TinyML");
    display.drawFastHLine(10, 22, 108, SSD1306_WHITE);
    display.setCursor(10, 32);
    display.println("Listening (INMP441)");
    display.setCursor(18, 46);
    display.println("Room: NORMAL (OK)");
    display.setCursor(16, 56);
    display.println("Mode: Offline (BT)");
    display.display();
    oled_showing_listening = true;
}

void trigger_alert(int cls, float conf) {
    leds_off();
    oled_showing_listening = false;

    // 1. OLED Display
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(12, 4);
    display.println(cls == 0 ? "! EMERGENCY ALERT !" : "*** SOUND ALERT ***");
    display.drawFastHLine(0, 16, 128, SSD1306_WHITE);

    display.setTextSize(2);
    if (cls == 0) {
        display.setCursor(4, 22);
        display.println("FIRE ALARM");
    } else {
        display.setCursor(10, 22);
        display.println(labels[cls]);
    }

    display.setTextSize(1);
    display.setCursor(20, 48);
    display.print("Confidence: ");
    display.print((int)(conf * 100));
    display.println("%");
    display.display();

    // 2. LED Color Indicator
    if (led_pins[cls] != 0) {
        digitalWrite(led_pins[cls], HIGH);
    }

    // 3. Send Alert to RP2040-Zero Wristband via HC-05 & Hold Alert Window
    if (cls == 0) { // SMOKE ALARM: hold 3 seconds
        send_ble_command('S');
        if (wait_or_stop(3000)) return;
        send_ble_command('0');
    } else if (cls == 1) { // DOORBELL: hold 1.5 seconds
        send_ble_command('D');
        if (wait_or_stop(1500)) return;
        send_ble_command('0');
    } else if (cls == 2) { // KNOCK: hold 0.8 seconds
        send_ble_command('K');
        if (wait_or_stop(800)) return;
        send_ble_command('0');
    }

    leds_off();
    show_listening();
}

// ═══════════════════════════════════════════════════════════
//  SETUP
// ═══════════════════════════════════════════════════════════

void setup() {
    Serial.begin(115200);
    delay(500);

    Serial.println("\n========================================================");
    Serial.println("  Sonolith — Final Tuned Classifier (Pico 2 W)");
    Serial.println("  Audio Source: INMP441 I2S Mic (GP14/GP15/GP16)");
    Serial.println("  Wireless: External HC-05 (Serial1) -> RP2040-Zero");
    Serial.println("========================================================");

    pinMode(LED_RED, OUTPUT);
    pinMode(LED_BLUE, OUTPUT);
    pinMode(LED_GREEN, OUTPUT);
    pinMode(BUTTON_STOP_PIN, INPUT_PULLUP);
    leds_off();

    Serial1.setTX(BT_TX_PIN);
    Serial1.setRX(BT_RX_PIN);
    Serial1.begin(BT_BAUD);
    Serial.println("[INIT] External HC-05 Bluetooth (Serial1 on GP0/GP1, 9600 baud) ready.");

    for (int p : {LED_RED, LED_BLUE, LED_GREEN}) {
        digitalWrite(p, HIGH); delay(120);
        digitalWrite(p, LOW);
    }

    init_dsp_tables();

    Wire.setSDA(OLED_SDA);
    Wire.setSCL(OLED_SCL);
    Wire.begin();
    if (!display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR)) {
        Serial.println("[ERROR] SSD1306 OLED not found!");
    } else {
        Serial.println("[INIT] SSD1306 OLED initialized.");
    }

    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(15, 20);
    display.println("Sonolith TinyML");
    display.setCursor(20, 35);
    display.println("Initializing...");
    display.display();

    // Initialize INMP441 I2S Microphone
    i2s.setBCLK(I2S_SCK_PIN);   // SCK = GP14, WS = GP15 (BCLK + 1)
    i2s.setDATA(I2S_SD_PIN);    // SD  = GP16
    i2s.setBitsPerSample(32);
    i2s.setFrequency(AUDIO_SR);
    i2s.setBuffers(8, 256);
    if (!i2s.begin()) {
        Serial.println("[ERROR] Failed to initialize I2S INMP441!");
    } else {
        Serial.println("[INIT] I2S INMP441 initialized (16 kHz, 32-bit, GP14/15/16).");
        delay(150); // Warm-up for INMP441 & DMA FIFO
    }

    Serial.println("[INIT] Loading TFLite Micro DS-CNN Model...");
    tfl_model = tflite::GetModel(model_data);
    if (tfl_model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("[ERROR] Model schema mismatch!");
    }

    static tflite::AllOpsResolver resolver;
    static tflite::MicroInterpreter static_interpreter(
        tfl_model, resolver, arena, ARENA_SIZE
    );
    tfl_interpreter = &static_interpreter;

    if (tfl_interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("[ERROR] AllocateTensors() failed!");
    } else {
        Serial.print("[INIT] Tensors allocated successfully! Arena size: ");
        Serial.print(ARENA_SIZE / 1024);
        Serial.println(" KB");
    }

    tfl_input  = tfl_interpreter->input(0);
    tfl_output = tfl_interpreter->output(0);

    oled_showing_listening = false;
    show_listening();
    Serial.println("\n[INIT] Sonolith System Active (INMP441 Mic Mode)!\n");
}

// ═══════════════════════════════════════════════════════════
//  MAIN LOOP
// ═══════════════════════════════════════════════════════════

void loop() {

    if (is_stop_button_pressed()) {
        leds_off();
        send_ble_command('0');
        show_listening();
        delay(200);
        return;
    }

    bool has_sound = record_and_preprocess();

    if (!has_sound) {
        leds_off();
        show_listening();
        return;
    }

    extract_mfe();

    float conf = 0.0f;
    int cls = classify(&conf);

    Serial.print(">>> DETECTED: ");
    Serial.print(labels[cls]);
    Serial.print(" (");
    Serial.print((int)(conf * 100));
    Serial.println("%)");

    static int last_candidate_cls = -1;
    static int candidate_frames = 0;

    bool is_candidate = false;
    if (cls == 0 && conf >= SMOKE_CONF_THRESH) {
        if (verify_fire_alarm_frequency()) {
            is_candidate = true;
        }
    } else if (cls == 1 && conf >= DOORBELL_CONF_2FRAME) {
        is_candidate = true;
    } else if (cls == 2 && conf >= KNOCK_CONF_THRESH) {
        is_candidate = true;
    }

    if (is_candidate) {
        if (cls == last_candidate_cls) {
            candidate_frames++;
        } else {
            last_candidate_cls = cls;
            candidate_frames = 1;
        }

        bool confirmed = false;
        if (cls == 0) {
            confirmed = (candidate_frames >= 2);
        } else if (cls == 1) {
            confirmed = (conf >= DOORBELL_CONF_INSTANT) || (candidate_frames >= 2);
        } else if (cls == 2) {
            confirmed = true;
        }

        if (confirmed) {
            Serial.print("🚨 ALERT CONFIRMED: ");
            Serial.println(labels[cls]);
            trigger_alert(cls, conf);
            candidate_frames = 0;
            last_candidate_cls = -1;
        } else {
            Serial.print("   [Candidate: ");
            Serial.print(labels[cls]);
            Serial.println("] Waiting for 2nd confirmation frame...");
        }
    } else {
        last_candidate_cls = -1;
        candidate_frames = 0;
        leds_off();
        show_listening();
    }
}