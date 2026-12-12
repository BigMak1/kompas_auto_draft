"""Сессионная аутентификация (HMAC-SHA256 HttpOnly cookie) и защита от подбора паролей."""

import hashlib
import hmac
import secrets
import time
from collections import deque

from fastapi import Request, Response

HTTPS_COOKIE_NAME = "__Host-kompas_session"
HTTP_COOKIE_NAME = "kompas_session"


def is_https_request(request: Request) -> bool:
    forwarded = request.headers.get("x-forwarded-proto", "")
    first_proto = forwarded.split(",", 1)[0].strip().lower()
    return request.url.scheme == "https" or first_proto == "https"


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",", 1)[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class SessionManager:
    """Управляет проверкой логина/пароля, подписанными cookie-сессиями и rate-limit."""

    def __init__(
        self,
        *,
        auth_users: dict[str, str],
        api_key: str | None,
        session_secret: str | None,
        ttl_seconds: int = 7 * 24 * 3600,
        max_failures_per_minute: int = 10,
    ) -> None:
        self.auth_users = dict(auth_users)
        self.api_key = api_key
        self._secret = (session_secret or secrets.token_hex(32)).encode()
        self.ttl_seconds = ttl_seconds
        self.max_failures_per_minute = max_failures_per_minute
        self._failures: dict[str, deque[float]] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.auth_users) or bool(self.api_key)

    @property
    def has_login_users(self) -> bool:
        return bool(self.auth_users)

    def is_rate_limited(self, ip: str) -> bool:
        now = time.monotonic()
        bucket = self._failures.get(ip)
        if not bucket:
            return False
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        return len(bucket) >= self.max_failures_per_minute

    def record_failure(self, ip: str) -> None:
        now = time.monotonic()
        bucket = self._failures.setdefault(ip, deque())
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        bucket.append(now)

    def clear_failures(self, ip: str) -> None:
        self._failures.pop(ip, None)

    def verify_credentials(self, username: str, password: str) -> bool:
        if not username or not password:
            return False
        expected = self.auth_users.get(username)
        if expected is None:
            # Выполняем фиктивное сравнение для выравнивания времени ответа.
            hmac.compare_digest(password, "dummy-constant-time-secret")
            return False
        return hmac.compare_digest(password, expected)

    def create_token(self, username: str) -> str:
        exp = int(time.time()) + self.ttl_seconds
        payload = f"{username}:{exp}"
        sig = hmac.new(self._secret, payload.encode(), hashlib.sha256).hexdigest()
        return f"{payload}:{sig}"

    def verify_token(self, token: str | None) -> str | None:
        if not token or token.count(":") != 2:
            return None
        username, exp_str, sig = token.split(":", 2)
        if username not in self.auth_users:
            return None
        try:
            exp = int(exp_str)
        except ValueError:
            return None
        if exp <= int(time.time()):
            return None
        expected = hmac.new(self._secret, f"{username}:{exp_str}".encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        return username

    def authenticate_cookie(self, request: Request) -> str | None:
        if not self.auth_users:
            return None
        for name in (HTTPS_COOKIE_NAME, HTTP_COOKIE_NAME):
            token = request.cookies.get(name)
            if token:
                username = self.verify_token(token)
                if username:
                    return username
        return None

    def set_session_cookie(self, request: Request, response: Response, username: str) -> None:
        https = is_https_request(request)
        cookie_name = HTTPS_COOKIE_NAME if https else HTTP_COOKIE_NAME
        token = self.create_token(username)
        response.set_cookie(
            key=cookie_name,
            value=token,
            max_age=self.ttl_seconds,
            httponly=True,
            secure=https,
            samesite="lax",
            path="/",
        )

    def clear_session_cookies(self, request: Request, response: Response) -> None:
        https = is_https_request(request)
        response.delete_cookie(key=HTTP_COOKIE_NAME, path="/", samesite="lax")
        response.delete_cookie(key=HTTPS_COOKIE_NAME, path="/", secure=https, samesite="lax")
