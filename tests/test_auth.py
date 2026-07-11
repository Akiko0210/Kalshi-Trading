"""RSA-PSS signing (§7): timestamp+METHOD+path, query stripped, ms timestamps."""

import base64

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from dpbot.market.auth import auth_headers, sign_request

KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _verify(signature_b64: str, message: bytes) -> None:
    KEY.public_key().verify(
        base64.b64decode(signature_b64),
        message,
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                    salt_length=padding.PSS.DIGEST_LENGTH),
        hashes.SHA256(),
    )


def test_signature_verifies_over_ts_method_path():
    sig = sign_request(KEY, 1700000000123, "GET", "/trade-api/v2/portfolio/balance")
    _verify(sig, b"1700000000123GET/trade-api/v2/portfolio/balance")


def test_query_string_is_excluded():
    sig = sign_request(KEY, 42, "get", "/trade-api/v2/markets?limit=10&cursor=x")
    _verify(sig, b"42GET/trade-api/v2/markets")


def test_headers_shape():
    headers = auth_headers(KEY, "my-key-id", "POST", "/trade-api/v2/portfolio/orders",
                           ts_ms=999)
    assert headers["KALSHI-ACCESS-KEY"] == "my-key-id"
    assert headers["KALSHI-ACCESS-TIMESTAMP"] == "999"
    _verify(headers["KALSHI-ACCESS-SIGNATURE"],
            b"999POST/trade-api/v2/portfolio/orders")
