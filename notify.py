"""
Email the short scan summary.

Settings come from environment variables (GitHub secrets), never from files in the repo:
  GMAIL_USER          sending Gmail address
  GMAIL_APP_PASSWORD  a Gmail app password (not the normal password)
  EMAIL_TO            comma-separated recipients
  SITE_URL            link to the website (optional)
"""
import os
import re
import smtplib
import sys
import time
from email.message import EmailMessage
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    user, pw, to = os.environ.get("GMAIL_USER"), os.environ.get("GMAIL_APP_PASSWORD"), os.environ.get("EMAIL_TO")
    if not (user and pw and to):
        sys.exit("Email NOT sent: GMAIL_USER, GMAIL_APP_PASSWORD or EMAIL_TO not set.")
    body = (ROOT / "output" / "scans" / "latest_short.txt").read_text()
    site = os.environ.get("SITE_URL", "")
    verdict = "SIT OUT" if "SIT OUT" in body else f"{sum(re.match(r'\d+\. (BACKUP )?SHORT ', l) is not None for l in body.splitlines())} short pick(s)"
    msg = EmailMessage()
    msg["Subject"] = f"SMG scan: {verdict}"
    msg["From"] = user
    msg["To"] = [x.strip() for x in to.split(",") if x.strip()]
    msg.set_content(body + (f"\n\nFull report: {site}" if site else "") +
                    "\n\nFake-money school simulation, not investing advice.")
    for attempt in range(3):   # a failed email fails the workflow run (red X in Actions)
        try:
            with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as s:
                s.login(user, pw)
                s.send_message(msg)
            break
        except (smtplib.SMTPException, OSError) as e:
            print(f"Email attempt {attempt + 1} failed: {e}")
            if attempt == 2:
                raise
            time.sleep(10)
    print(f"Emailed {len(msg['To'].split(','))} recipient(s): {verdict}")


if __name__ == "__main__":
    sys.exit(main())
