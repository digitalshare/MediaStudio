"""Thin Amazon Bedrock client (Converse API).

Credentials come only from a named AWS CLI profile (default ``media``, override with
``MEDIASTUDIO_AWS_PROFILE``). No other keys in the environment are used.
"""

from __future__ import annotations

import os
import sys
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

DEFAULT_MODEL = "us.anthropic.claude-sonnet-4-6"
# Used when the account has no access to the default model and no model was chosen explicitly.
FALLBACK_MODEL = "us.amazon.ergo-1.0"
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
        # Fall back only when the caller left the choice to us.
        self._may_fall_back = model is None and "MEDIASTUDIO_MODEL" not in os.environ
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
        try:
            return self._client.converse(**kwargs)
        except ClientError as err:
            if not (self._may_fall_back and _no_model_access(err)):
                raise
            print(
                f"warning: no access to {self.model} ({err.response['Error']['Message']}); "
                f"using {FALLBACK_MODEL} instead",
                file=sys.stderr,
            )
            self.model = kwargs["modelId"] = FALLBACK_MODEL
            self._may_fall_back = False
            return self._client.converse(**kwargs)


def _no_model_access(err: ClientError) -> bool:
    """True when Bedrock refuses the model for the whole account (not a bad request)."""
    code = err.response["Error"]["Code"]
    message = err.response["Error"]["Message"]
    return code == "AccessDeniedException" or (
        code == "ResourceNotFoundException" and "use case details" in message
    )
