"""Thin Amazon Bedrock client (Converse API).

Credentials come only from a named AWS CLI profile (default ``media``, override with
``MEDIASTUDIO_AWS_PROFILE``). No other keys in the environment are used.
"""

from __future__ import annotations

import os
from typing import Any

import boto3
from botocore.config import Config

# Amazon Ergo (open weights). It reasons before answering, so leave room in the output cap.
DEFAULT_MODEL = "us.amazon.ergo-1.0"
DEFAULT_PROFILE = "media"
REGION = "us-east-1"
DEFAULT_MAX_TOKENS = 32000


def default_model() -> str:
    return os.environ.get("MEDIASTUDIO_MODEL", DEFAULT_MODEL)


class BedrockClient:
    """Wraps ``bedrock-runtime`` Converse. Anything with the same ``converse`` method works
    in its place, which is how the tests run without AWS."""

    def __init__(self, model: str | None = None, profile: str | None = None) -> None:
        self.model = model or default_model()
        session = boto3.Session(
            profile_name=profile or os.environ.get("MEDIASTUDIO_AWS_PROFILE", DEFAULT_PROFILE),
            region_name=REGION,
        )
        self._client = session.client(
            "bedrock-runtime",
            config=Config(retries={"max_attempts": 5, "mode": "adaptive"}, read_timeout=300),
        )

    def converse(
        self,
        *,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tool_config: dict[str, Any] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> dict[str, Any]:
        """One Converse call. ``maxTokens`` is always sent: leaving it unset reserves the
        model's maximum output against the account's token quota."""
        kwargs: dict[str, Any] = {
            "modelId": self.model,
            "messages": messages,
            "inferenceConfig": {"maxTokens": max_tokens},
        }
        if system:
            kwargs["system"] = [{"text": system}]
        if tool_config:
            kwargs["toolConfig"] = tool_config
        return self._client.converse(**kwargs)
