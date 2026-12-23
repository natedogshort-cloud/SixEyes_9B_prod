from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, Request, Response, status

from .config import Settings
from .passwords import hash_password, verify_scrypt_hash


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    pad = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + pad).encode("ascii"))


def _resolve_session_secret(settings: Settings) -> bytes:
    if settings.session_secret:
        return settings.session_secret.encode("utf-8")
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    secret_file = settings.data_dir / ".session_secret"
    if secret_file.is_file():
        existing = secret_file.read_text(encoding="utf-8").strip()
        if existing:
            return existing.encode("utf-8")
    generated = secrets.token_urlsafe(48)
    secret_file.write_text(generated + "\n", encoding="utf-8")
    try:
        os.chmod(secret_file, 0o600)
    except OSError:
        pass
    return generated.encode("utf-8")


def get_client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for", "").strip()
    if xff:
        return xff.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def is_https_request(request: Request) -> bool:
    xfp = request.headers.get("x-forwarded-proto", "").strip().lower()
    if xfp:
        return xfp.split(",")[0].strip() == "https"
    return request.url.scheme == "https"


class AuthManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._secret = _resolve_session_secret(settings)
        self._rate_lock = threading.Lock()
        self._failures: dict[str, deque[float]] = {}

    @property
    def is_configured(self) -> bool:
        return bool(self.settings.app_username) and bool(
            self.settings.app_password_hash or self.settings.app_password_plain
        )

    def _check_rate_limit(self, ip: str) -> None:
        now = time.time()
        window = self.settings.login_window_sec
        max_attempts = self.settings.login_max_attempts
        with self._rate_lock:
            q = self._failures.get(ip)
            if not q:
                return
            while q and now - q[0] > window:
                q.popleft()
            if len(q) >= max_attempts:
                retry_after = max(1, int(window - (now - q[0])))
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"Too many failed login attempts. Try again in {retry_after}s.",
                    headers={"Retry-After": str(retry_after)},
                )

    def _record_failure(self, ip: str) -> None:
        now = time.time()
        window = self.settings.login_window_sec
        with self._rate_lock:
            q = self._failures.setdefault(ip, deque())
            while q and now - q[0] > window:
                q.popleft()
            q.append(now)

    def _clear_failures(self, ip: str) -> None:
        with self._rate_lock:
            self._failures.pop(ip, None)

    def authenticate(self, request: Request, username: str, password: str) -> bool:
        if not self.is_configured:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Authentication is not configured on this pod. Set APP_PASSWORD_HASH (or APP_PASSWORD).",
            )

        ip = get_client_ip(request)
        self._check_rate_limit(ip)

        user_ok = hmac.compare_digest(
            username.strip().encode("utf-8"),
            self.settings.app_username.encode("utf-8"),
        )

        if self.settings.app_password_hash:
            pass_ok = verify_scrypt_hash(password, self.settings.app_password_hash)
        else:
            pass_ok = hmac.compare_digest(
                password.encode("utf-8"),
                self.settings.app_password_plain.encode("utf-8"),
            )

        if user_ok and pass_ok:
            self._clear_failures(ip)
            return True

        self._record_failure(ip)
        time.sleep(0.25)  # minor constant delay against timing / brute force
        return False

    def create_session_token(self, username: str, remember: bool = True) -> tuple[str, int]:
        now = int(time.time())
        ttl_sec = (
            max(1, self.settings.session_ttl_days) * 86400
            if remember
            else 12 * 3600
        )
        payload = {
            "sub": username,
            "iat": now,
            "exp": now + ttl_sec,
            "v": 1,
        }
        payload_b64 = _b64url_encode(
            json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        )
        sig = hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
        token = f"{payload_b64}.{_b64url_encode(sig)}"
        return token, ttl_sec

    def verify_session_token(self, token: Optional[str]) -> Optional[str]:
        if not token or "." not in token:
            return None
        try:
            payload_b64, sig_b64 = token.split(".", 1)
            expected_sig = hmac.new(
                self._secret, payload_b64.encode("ascii"), hashlib.sha256
            ).digest()
            got_sig = _b64url_decode(sig_b64)
            if not hmac.compare_digest(expected_sig, got_sig):
                return None
            payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
            if int(payload.get("exp", 0)) < int(time.time()):
                return None
            sub = str(payload.get("sub", ""))
            if not sub or not hmac.compare_digest(sub, self.settings.app_username):
                return None
            return sub
        except Exception:
            return None

    def set_session_cookie(
        self,
        request: Request,
        response: Response,
        username: str,
        remember: bool = True,
    ) -> None:
        token, ttl_sec = self.create_session_token(username, remember=remember)
        response.set_cookie(
            key=self.settings.cookie_name,
            value=token,
            max_age=ttl_sec if remember else None,
            httponly=True,
            samesite="lax",
            secure=is_https_request(request),
            path="/",
        )

    def clear_session_cookie(self, request: Request, response: Response) -> None:
        response.delete_cookie(
            key=self.settings.cookie_name,
            httponly=True,
            samesite="lax",
            secure=is_https_request(request),
            path="/",
        )

    def current_user(self, request: Request) -> Optional[str]:
        token = request.cookies.get(self.settings.cookie_name)
        return self.verify_session_token(token)

    def require_user(self, request: Request) -> str:
        user = self.current_user(request)
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required",
            )
        return user
