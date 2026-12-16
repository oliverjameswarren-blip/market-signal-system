"""Prints alerts; also posts to Telegram when TELEGRAM_TOKEN and TELEGRAM_CHAT_ID are set."""
from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)


def send_alert(message: str) -> None:
    print(message)
    token, chat_id = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (token and chat_id):
        return
    import requests
    try:
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat_id, "text": message}, timeout=10).raise_for_status()
    except requests.RequestException as e:
        log.warning("Telegram failed: %s", e)
