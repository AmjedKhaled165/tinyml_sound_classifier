#define MOTOR_PIN 2

void pulse(int on_ms, int off_ms, int count) {
  for (int i = 0; i < count; i++) {
    digitalWrite(MOTOR_PIN, HIGH);
    delay(on_ms);
    digitalWrite(MOTOR_PIN, LOW);
    if (i < count - 1) delay(off_ms);
  }
}

void handleCommand(char c) {
  c = toupper(c);
  if (c == '\r' || c == '\n' || c == ' ') return;

  Serial.print("وصل أمر: ");
  Serial.println(c);

  if (c == 'S') {
    digitalWrite(MOTOR_PIN, HIGH); // هزة متواصلة (إنذار الحريق)
  } else if (c == '0') {
    digitalWrite(MOTOR_PIN, LOW);  // إيقاف فوري
  } else if (c == 'K') {
    pulse(200, 150, 2);            // نبضتين سراع (خبط الباب)
  } else if (c == 'D') {
    pulse(300, 200, 3);            // 3 نبضات متوسطة (جرس الباب)
  } else {
    pulse(250, 0, 1);              // أي حرف تاني يعمل هزة سريعة
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(MOTOR_PIN, OUTPUT);
  digitalWrite(MOTOR_PIN, LOW);

  Serial1.setTX(0); // GP0 -> HC-05 RXD
  Serial1.setRX(1); // GP1 -> HC-05 TXD
  Serial1.begin(9600);
}

void loop() {
  if (Serial1.available()) handleCommand(Serial1.read());
  if (Serial.available())  handleCommand(Serial.read());
}