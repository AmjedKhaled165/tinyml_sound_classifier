#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>

// ── Pinout Definitions ──
#define OLED_WIDTH    128
#define OLED_HEIGHT   64
#define OLED_ADDR     0x3C
#define OLED_SDA      4
#define OLED_SCL      5

#define LED_RED       2    // Smoke Alarm
#define LED_BLUE      3    // Doorbell
#define LED_GREEN     6    // Knock
#define VIBE_PIN      7    // Vibration Motor & Wristband Indicator (GP7)
#define BTN_STOP      8    // User Stop / Snooze Button (GP8)

// ── WiFi & Mobile Push (ntfy.sh via HTTPS 443 or Cloudflare Relay) ──
const char* ssid       = "Wokwi-GUEST";
const char* password   = "";
const char* ntfy_topic = "soundguard_amjed_9941";
const char* ntfy_token = "tk_tprtw36yhl1nmfh7hztj1tw7xj63r";

// Cloudflare Worker Relay to bypass Wokwi shared-IP rate limit (HTTP 429)
// Put your worker domain here (without https:// and without trailing /)
const char* relay_host = "soundguard-relay.amjdkhald918.workers.dev";

Adafruit_SSD1306 display(OLED_WIDTH, OLED_HEIGHT, &Wire, -1);

// Global TLS client
WiFiClientSecure httpsClient;

void leds_off() {
    digitalWrite(LED_RED, LOW);
    digitalWrite(LED_BLUE, LOW);
    digitalWrite(LED_GREEN, LOW);
    analogWrite(VIBE_PIN, 0);
}

void show_listening() {
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(18, 12);
    display.println("Sonolith TinyML");
    display.drawFastHLine(10, 24, 108, SSD1306_WHITE);

    display.setCursor(22, 32);
    display.println("Listening...");
    display.setCursor(15, 46);
    display.println("Room: NORMAL (OK)");

    if (WiFi.status() == WL_CONNECTED) {
        display.setCursor(12, 56);
        display.print("WiFi: ");
        display.println(WiFi.localIP());
    }
    display.display();
}

// ── Robust Real HTTPS Push Notification with TLS Retry & Clean Buffers ──
void send_ntfy_https(const char* title, const char* message, const char* priority, const char* tags) {
    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("[NTFY] Skipped: WiFi offline.");
        return;
    }

    bool use_relay = (strlen(relay_host) > 0 && strstr(relay_host, "your-subdomain") == NULL);
    const char* target_host = use_relay ? relay_host : "ntfy.sh";
    String post_path = use_relay ? "/" : ("/" + String(ntfy_topic));

    Serial.print("\n[NTFY] Connecting via HTTPS (443) to ");
    Serial.println(target_host);

    bool connected = false;
    for (int attempt = 1; attempt <= 2; attempt++) {
        httpsClient.stop();
        if (attempt > 1) {
            delay(400);
            Serial.print("[NTFY] Retrying HTTPS connection (attempt 2)... ");
        } else {
            delay(150);
        }
        httpsClient.setInsecure();
        httpsClient.setTimeout(15000);
        httpsClient.setBufferSizes(4096, 1024);

        if (httpsClient.connect(target_host, 443)) {
            connected = true;
            break;
        }
    }

    if (connected) {
        httpsClient.print("POST " + post_path + " HTTP/1.1\r\n");
        httpsClient.print("Host: " + String(target_host) + "\r\n");
        httpsClient.print("User-Agent: Sonolith-PicoW\r\n");
        if (strlen(ntfy_token) > 0) {
            httpsClient.print("Authorization: Bearer " + String(ntfy_token) + "\r\n");
        }
        httpsClient.print("Title: " + String(title) + "\r\n");
        httpsClient.print("Priority: " + String(priority) + "\r\n");
        httpsClient.print("Tags: " + String(tags) + "\r\n");
        httpsClient.print("Content-Type: text/plain; charset=utf-8\r\n");
        httpsClient.print("Content-Length: " + String(strlen(message)) + "\r\n");
        httpsClient.print("Connection: close\r\n\r\n");
        httpsClient.print(message);

        unsigned long start = millis();
        while (!httpsClient.available() && (millis() - start < 8000)) {
            delay(50);
        }

        if (httpsClient.available()) {
            String statusLine = httpsClient.readStringUntil('\n');
            statusLine.trim();
            Serial.println("[NTFY] Server Response: " + statusLine);
            if (statusLine.indexOf("200") != -1) {
                Serial.println("[NTFY] ✅ Push notification delivered!");
            } else {
                Serial.println("[NTFY] ❌ Rejected by server (check rate limit or token).");
            }
        } else {
            Serial.println("[NTFY] ⚠️ Timeout waiting for server response.");
        }

        while (httpsClient.available()) {
            httpsClient.read();
        }
        httpsClient.stop();
    } else {
        httpsClient.stop();
        Serial.println("[NTFY] ❌ HTTPS (443) Connection failed after 2 attempts.");
    }
}

void trigger_simulated_alert(int type) {
    leds_off();
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);

    if (type == 0) { // FIRE ALARM (1)
        digitalWrite(LED_RED, HIGH);
        Serial.println("\n🚨 *** ALERT: FIRE ALARM (Sound AI 99.6% sure) ***");
        Serial.println("   [JDY-08 BLE] Sent 'S' to Wristband -> EXTREME CONTINUOUS VIBRATION (100% PWM)!");
        display.setCursor(10, 4);
        display.println("! EMERGENCY ALERT !");
        display.drawFastHLine(0, 16, 128, SSD1306_WHITE);
        display.setTextSize(2);
        display.setCursor(4, 24);
        display.println("FIRE ALARM");
        display.setTextSize(1);
        display.setCursor(16, 50);
        display.println("Confidence: 99.6%");
        display.display();

        // 1. Extreme continuous vibration (PWM 255)
        analogWrite(VIBE_PIN, 255);

        // 2. Real HTTPS Push Notification
        send_ntfy_https("Sonolith: FIRE ALARM", "🚨 Fire Alarm Sound Detected (99.6% confidence)", "urgent", "fire,warning");

    } else if (type == 1) { // DOORBELL (2)
        digitalWrite(LED_BLUE, HIGH);
        Serial.println("\n🔔 *** ALERT: DOORBELL (97.7% sure) ***");
        Serial.println("   [JDY-08 BLE] Sent 'D' to Wristband -> MEDIUM VIBRATION (3 Pulses @ 165 PWM)");
        display.setCursor(18, 4);
        display.println("*** SOUND ALERT ***");
        display.drawFastHLine(0, 16, 128, SSD1306_WHITE);
        display.setTextSize(2);
        display.setCursor(16, 24);
        display.println("DOORBELL");
        display.setTextSize(1);
        display.setCursor(16, 50);
        display.println("Confidence: 97.7%");
        display.display();

        // 1. Medium vibration: 3 pulses (260ms ON @ 165 PWM / 150ms OFF)
        for (int p = 0; p < 3; p++) {
            analogWrite(VIBE_PIN, 165);
            delay(260);
            analogWrite(VIBE_PIN, 0);
            delay(150);
            if (digitalRead(BTN_STOP) == LOW) break;
        }

        // 2. Real HTTPS Push Notification
        send_ntfy_https("Sonolith: DOORBELL", "🔔 Doorbell Chime Detected (97.7% confidence)", "high", "bell");

    } else if (type == 2) { // KNOCK (3)
        digitalWrite(LED_GREEN, HIGH);
        Serial.println("\n🚪 *** ALERT: KNOCK (100% sure) ***");
        Serial.println("   [JDY-08 BLE] Sent 'K' to Wristband -> MEDIUM VIBRATION (2 Pulses @ 150 PWM)");
        display.setCursor(18, 4);
        display.println("*** SOUND ALERT ***");
        display.drawFastHLine(0, 16, 128, SSD1306_WHITE);
        display.setTextSize(2);
        display.setCursor(32, 24);
        display.println("KNOCK");
        display.setTextSize(1);
        display.setCursor(16, 50);
        display.println("Confidence: 100%");
        display.display();

        // 1. Medium vibration: 2 pulses (150ms ON @ 150 PWM / 120ms OFF)
        for (int p = 0; p < 2; p++) {
            analogWrite(VIBE_PIN, 150);
            delay(150);
            analogWrite(VIBE_PIN, 0);
            delay(120);
            if (digitalRead(BTN_STOP) == LOW) break;
        }

        // 2. Real HTTPS Push Notification
        send_ntfy_https("Sonolith: DOOR KNOCK", "🚪 Door Knock Sound Detected (100% confidence)", "default", "door");
    }

    // Wait up to 3s, or dismiss immediately on Stop button or new Serial command
    for (int i = 0; i < 30; i++) {
        if (digitalRead(BTN_STOP) == LOW) {
            Serial.println("🛑 [BUTTON] STOP pressed! Alert dismissed.");
            leds_off();
            display.clearDisplay();
            display.setTextSize(2);
            display.setCursor(10, 24);
            display.println("DISMISSED");
            display.display();
            delay(800);
            break;
        }
        if (Serial.available()) break;
        delay(100);
    }

    leds_off();
    show_listening();
    Serial.println("[READY] Type 1 (Fire), 2 (Doorbell), or 3 (Knock) and press Enter:\n");
}

void setup() {
    Serial.begin(115200);
    delay(500);

    Serial.println("\n=================================================");
    Serial.println("  Sonolith — Wokwi RP2040 Pico W Simulator");
    Serial.println("=================================================");

    pinMode(LED_RED, OUTPUT);
    pinMode(LED_BLUE, OUTPUT);
    pinMode(LED_GREEN, OUTPUT);
    pinMode(VIBE_PIN, OUTPUT);
    pinMode(BTN_STOP, INPUT_PULLUP);
    leds_off();

    Wire.setSDA(OLED_SDA);
    Wire.setSCL(OLED_SCL);
    Wire.begin();

    if (!display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR)) {
        Serial.println("[ERROR] SSD1306 OLED initialization failed!");
    } else {
        Serial.println("[INIT] SSD1306 OLED initialized successfully.");
    }

    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(10, 20);
    display.println("Sonolith System");
    display.setCursor(10, 35);
    display.println("Connecting WiFi...");
    display.display();

    WiFi.begin(ssid, password);
    for (int i = 0; i < 20 && WiFi.status() != WL_CONNECTED; i++) {
        delay(300);
        Serial.print(".");
    }

    if (WiFi.status() == WL_CONNECTED) {
        Serial.print("\n[WIFI] Connected! IP: ");
        Serial.println(WiFi.localIP());
    } else {
        Serial.println("\n[WIFI] Offline mode.");
    }

    show_listening();
    Serial.println("\n💡 Simulator Ready! All alerts send REAL HTTPS push notifications to ntfy.sh:");
    Serial.println("   - Type '1': Fire Alarm (Red LED + Extreme 100% Vibe + Urgent HTTPS Push)");
    Serial.println("   - Type '2': Doorbell (Blue LED + 3 Pulses @ 65% Vibe + High HTTPS Push)");
    Serial.println("   - Type '3': Door Knock (Green LED + 2 Pulses @ 60% Vibe + Default HTTPS Push)");
    Serial.println("   - Press Red Button (GP8) at any time to STOP/DISMISS!\n");
}

void loop() {
    // 1. Serial Console Commands (Highest priority)
    while (Serial.available()) {
        char c = Serial.read();
        if (c == '\n' || c == '\r' || c == ' ') continue;

        // Clear trailing newline characters from buffer
        while (Serial.available() && (Serial.peek() == '\n' || Serial.peek() == '\r' || Serial.peek() == ' ')) {
            Serial.read();
        }

        Serial.print(">> [INPUT] Command received: ");
        Serial.println(c);

        if (c == '1') { trigger_simulated_alert(0); break; }
        else if (c == '2') { trigger_simulated_alert(1); break; }
        else if (c == '3') { trigger_simulated_alert(2); break; }
        
    }

    delay(20);
}
