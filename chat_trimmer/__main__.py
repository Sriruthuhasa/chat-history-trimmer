"""Command line: python -m chat_trimmer history.json --max-tokens 2000"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .trimmer import STRATEGIES, BudgetError, trim_history


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="chat_trimmer",
                                     description="Trim a JSON chat history to a token budget.")
    parser.add_argument("path", help="JSON file with a list of messages ('-' for stdin)")
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--keep-last", type=int, default=1)
    parser.add_argument("--strategy", choices=STRATEGIES, default="drop_oldest")
    parser.add_argument("--truncate-long", action="store_true")
    parser.add_argument("--stats", action="store_true", help="print token stats to stderr")
    args = parser.parse_args(argv)

    if args.path == "-":
        messages = json.load(sys.stdin)
    else:
        with open(args.path, encoding="utf-8") as fh:
            messages = json.load(fh)
    try:
        result = trim_history(messages, args.max_tokens, keep_last=args.keep_last,
                              strategy=args.strategy, truncate_long=args.truncate_long)
    except BudgetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    json.dump(result.messages, sys.stdout, indent=2, ensure_ascii=False)
    sys.stdout.write("\n")
    if args.stats:
        print(f"tokens {result.tokens_before} -> {result.tokens_after}, "
              f"dropped {result.dropped_count}, truncated {result.truncated}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
