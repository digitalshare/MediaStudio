"""CLI: python -m mediastudio.breakdown <script> -o out.json [--model ...]"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError

from .bedrock import DEFAULT_MAX_TOKENS, BedrockClient, default_model
from .breakdown import BreakdownError, run_breakdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mediastudio.breakdown",
        description="Break a screenplay down into characters, locations, props, scenes, shots.",
    )
    parser.add_argument("script", type=Path, help="plain-text or Fountain screenplay")
    parser.add_argument("-o", "--output", type=Path, required=True, help="where to write the JSON")
    parser.add_argument("--model", help=f"Bedrock model id (default: {default_model()})")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    args = parser.parse_args(argv)

    client = BedrockClient(model=args.model)
    try:
        script_text = args.script.read_text(encoding="utf-8")
        result = run_breakdown(script_text, client=client, max_tokens=args.max_tokens)
    except (OSError, BreakdownError, BotoCoreError, ClientError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    b = result.breakdown
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(b.model_dump_json(indent=2) + "\n", encoding="utf-8")

    total_s = sum(shot.duration_s for shot in b.shots)
    print(f"{b.title}: {b.logline}")
    print(
        f"scenes {len(b.scenes)}  characters {len(b.characters)}  locations {len(b.locations)}  "
        f"props {len(b.props)}  shots {len(b.shots)}  est. runtime {total_s:.0f}s"
    )
    usage = result.usage
    cached = usage.get("cacheReadInputTokens", 0)
    print(
        f"model {client.model}  rounds {result.rounds}  tokens in {usage.get('inputTokens', 0)}"
        + (f" (+{cached} read from cache)" if cached else "")
        + f"  out {usage.get('outputTokens', 0)}  total {usage.get('totalTokens', 0)}"
    )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
