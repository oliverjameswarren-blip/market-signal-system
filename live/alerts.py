"""Prints alerts; also posts to Telegram when TELEGRAM_TOKEN and TELEGRAM_CHAT_ID are set."""
import os


def send_alert(message):
    print(message)
    token, chat_id = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if token and chat_id:
        try:
            import requests
            requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data={"chat_id": chat_id, "text": message}, timeout=10)
        except Exception as e:
            print(f"  ! Telegram failed: {e}")
