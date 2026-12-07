"""Helpers shared by the ops tests (imported by conftest and test modules)."""

from __future__ import annotations

from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "logs"
EXAMPLE_DIR = Path(__file__).resolve().parents[2] / "examples" / "tiny-classifier"


# Fixtures store placeholders where a log would show a credential. The fake tokens are assembled
# here, so no token-shaped string sits in a fixture file for a secret scanner to reject.
FAKE_SECRETS = {
    "<FAKE_HF_TOKEN>": "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789",
    "<FAKE_GITHUB_TOKEN>": "ghp_" + "1234567890abcdefghijABCDEFGHIJ123456",
}


def read_log(name: str) -> str:
    text = (LOG_DIR / name).read_text(encoding="utf-8")
    for placeholder, secret in FAKE_SECRETS.items():
        text = text.replace(placeholder, secret)
    return text
