"""CLI: python -m mediastudio.sets <breakdown.json> --script <script> [--location ID] -o <dir>

Designs one set per location (or only the one named) and writes <dir>/<location_id>.set.json.
Build and render them with: python -m mediastudio.sets.blender <set.json> ...
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..breakdown.bedrock import BedrockClient
from ..breakdown.schema import Breakdown
from .generate import DEFAULT_MAX_TOKENS, SetError, design_set


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m mediastudio.sets", description=__doc__.split("\n")[0]
    )
    ap.add_argument("breakdown", type=Path)
    ap.add_argument("--script", type=Path, help="the screenplay, so the designer reads the scenes")
    ap.add_argument("--location", help="design only this location id")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--model")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    args = ap.parse_args(argv)
    try:
        breakdown = Breakdown.model_validate_json(args.breakdown.read_text(encoding="utf-8"))
        script = args.script.read_text(encoding="utf-8") if args.script else None
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    ids = [args.location] if args.location else [x.id for x in breakdown.locations]
    client = BedrockClient(model=args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    status = 0
    for loc_id in ids:
        try:
            result = design_set(
                breakdown, loc_id, script, client=client, max_tokens=args.max_tokens
            )
        except SetError as exc:
            print(f"error: {loc_id}: {exc}", file=sys.stderr)
            status = 1
            continue
        path = args.output / f"{loc_id}.set.json"
        path.write_text(result.spec.model_dump_json(indent=1) + "\n", encoding="utf-8")
        u = result.usage
        print(
            f"{loc_id}: {len(result.spec.elements)} elements, {len(result.spec.shots)} shot set-ups, "  # noqa: E501
            f"rounds {result.rounds}, tokens out {u.get('outputTokens', 0)} total {u.get('totalTokens', 0)} -> {path}"  # noqa: E501
        )
    return status


if __name__ == "__main__":
    raise SystemExit(main())
