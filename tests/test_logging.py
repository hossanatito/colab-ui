import logging

from colab_bridge.logging_setup import RedactingFilter, redact


def test_redacts_secrets():
    text = ("Authorization: Bearer ya29.a0AfB_byC123-xyz token=1//0gAbCdEfGhIjKlMnOpQrStUv "
            "key cob_ABCDEFGHIJKLMNOPQRST X-Colab-Runtime-Proxy-Token: eyJhbGciOi.abc "
            "wss://host/colab/ssh?colab-runtime-proxy-token=SECRET&x=1 x-api-key=abc123")
    out = redact(text)
    for secret in ("a0AfB_byC123", "0gAbCdEfGhIjKl", "ABCDEFGHIJKLMNOPQRST", "eyJhbGciOi", "SECRET", "abc123"):
        assert secret not in out
    assert "[REDACTED]" in out


def test_filter_rewrites_record():
    rec = logging.LogRecord("x", logging.INFO, __file__, 1, "token %s", ("ya29.secretvalue",), None)
    RedactingFilter().filter(rec)
    assert "secretvalue" not in rec.getMessage()


def test_formatter_redacts_tracebacks():
    import logging

    from colab_bridge.logging_setup import RedactingFormatter
    try:
        raise RuntimeError("upstream said: Bearer ya29.secret-token-value")
    except RuntimeError:
        import sys
        record = logging.LogRecord("x", logging.ERROR, __file__, 1, "failed", None, sys.exc_info())
    out = RedactingFormatter("%(message)s").format(record)
    assert "secret-token-value" not in out and "Traceback" in out
