"""Kalshi API-key auth: RSA-PSS (SHA-256) request signing (plan §7).

The signed message is ``str(timestamp_ms) + METHOD + path`` where path
excludes any query string and *includes* the API prefix, e.g.
``/trade-api/v2/portfolio/orders``. WebSocket connects sign
``GET /trade-api/ws/v2``.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa


def load_private_key(path: str | Path, password: bytes | None = None) -> rsa.RSAPrivateKey:
    data = Path(path).read_bytes()
    key = serialization.load_pem_private_key(data, password=password)
    if not isinstance(key, rsa.RSAPrivateKey):
        raise TypeError(f"expected an RSA private key in {path}, got {type(key).__name__}")
    return key


def sign_request(key: rsa.RSAPrivateKey, ts_ms: int, method: str, path: str) -> str:
    path = path.split("?", 1)[0]
    message = f"{ts_ms}{method.upper()}{path}".encode()
    signature = key.sign(
        message,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.DIGEST_LENGTH,
        ),
        hashes.SHA256(),
    )
    return base64.b64encode(signature).decode()


def auth_headers(
    key: rsa.RSAPrivateKey,
    key_id: str,
    method: str,
    path: str,
    ts_ms: int | None = None,
) -> dict[str, str]:
    if ts_ms is None:
        ts_ms = int(time.time() * 1000)
    return {
        "KALSHI-ACCESS-KEY": key_id,
        "KALSHI-ACCESS-SIGNATURE": sign_request(key, ts_ms, method, path),
        "KALSHI-ACCESS-TIMESTAMP": str(ts_ms),
    }
