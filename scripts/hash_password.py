#!/usr/bin/env python3
"""Generate APP_PASSWORD_HASH and SESSION_SECRET for SixEyes Web App."""
from __future__ import annotations

import getpass
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.passwords import hash_password


def main() -> None:
    pw1 = getpass.getpass("Enter password for SixEyes web login: ")
    if not pw1:
        print("Password cannot be empty.", file=sys.stderr)
        sys.exit(1)
    pw2 = getpass.getpass("Confirm password: ")
    if pw1 != pw2:
        print("Passwords do not match.", file=sys.stderr)
        sys.exit(1)

    pw_hash = hash_password(pw1)
    session_secret = secrets.token_urlsafe(48)

    print("\nCopy these into your RunPod Template / Pod Environment Variables (or .env):\n")
    print(f"APP_PASSWORD_HASH={pw_hash}")
    print(f"SESSION_SECRET={session_secret}")
    print()


if __name__ == "__main__":
    main()
