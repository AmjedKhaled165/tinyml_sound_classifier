"""
Sonolith — Instant Phone Alert Tester (ntfy.sh)
Sends real-time test push notifications to your smartphone without any signup or API key.

How to receive alerts on your phone:
1. Install the free 'ntfy' app from Google Play Store or Apple App Store.
2. In the ntfy app, tap [+] to subscribe to topic: soundguard_demo
3. Run this script! Your phone will buzz and ring with the alert instantly!
"""

import sys
import urllib.request
import urllib.error

TOPIC = "soundguard_demo"

ALERTS = {
    "1": ("SMOKE ALARM", "🚨 EMERGENCY: Smoke Alarm detected! (99.6% sure)", "urgent", "fire,warning"),
    "2": ("DOORBELL",    "🔔 Doorbell chime ringing at the entrance! (97.7% sure)", "high", "bell"),
    "3": ("KNOCK",       "🚪 Someone is knocking on the door! (100% sure)", "default", "door"),
}

def send_alert(title, message, priority, tags):
    url = f"http://ntfy.sh/{TOPIC}"
    req = urllib.request.Request(
        url,
        data=message.encode("utf-8"),
        headers={
            "Title": title,
            "Priority": priority,
            "Tags": tags,
        },
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            if response.status == 200:
                print(f"✅ Alert sent successfully to topic '{TOPIC}'!")
                print(f"   📱 Title:    {title}")
                print(f"   💬 Message:  {message}")
                print(f"   ⚡ Priority: {priority} | Tags: {tags}")
                print("\n👉 Check your smartphone now! (App: ntfy -> topic: soundguard_demo)")
            else:
                print(f"⚠️ Received HTTP {response.status}")
    except Exception as e:
        print(f"❌ Error sending alert: {e}")

if __name__ == "__main__":
    print("=" * 60)
    print("  📱 Sonolith — Instant Mobile Push Alert Tester")
    print(f"  Target Topic: https://ntfy.sh/{TOPIC}")
    print("=" * 60)
    print("  1. Send 🔥 Smoke Alarm (Urgent)")
    print("  2. Send 🔔 Doorbell (High)")
    print("  3. Send 🚪 Knock (Normal)")
    print("=" * 60)

    choice = sys.argv[1] if len(sys.argv) > 1 else "1"
    if choice not in ALERTS:
        choice = "1"

    name, msg, prio, tg = ALERTS[choice]
    send_alert(f"Sonolith Alert: {name}", msg, prio, tg)
