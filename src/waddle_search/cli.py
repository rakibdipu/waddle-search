"""Command-line interface for WaddleSearch."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from .engine import FuzzySearcher, SearchConfig
from .metrics import SCORERS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="waddle-search",
        description="Fuzzy search lines from a file or stdin.",
    )
    parser.add_argument("query", help="Search query string.")
    parser.add_argument(
        "-f",
        "--file",
        type=Path,
        help="Path to a newline-delimited text file. Reads stdin if omitted.",
    )
    parser.add_argument(
        "-n",
        "--limit",
        type=int,
        default=10,
        help="Maximum number of results to return (default: 10).",
    )
    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=0.45,
        help="Minimum similarity score in [0.0, 1.0] (default: 0.45).",
    )
    parser.add_argument(
        "-s",
        "--scorer",
        choices=sorted(SCORERS.keys()),
        default="hybrid",
        help="Similarity algorithm to use (default: hybrid).",
    )
    parser.add_argument(
        "--case-sensitive",
        action="store_true",
        help="Enable case-sensitive matching.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.file is not None:
        if not args.file.is_file():
            print(f"Error: file not found: {args.file}", file=sys.stderr)
            return 1
        lines = [
            line.strip()
            for line in args.file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        lines = [line.strip() for line in sys.stdin if line.strip()]

    config = SearchConfig(
        scorer=args.scorer,
        threshold=args.threshold,
        case_sensitive=args.case_sensitive,
    )
    searcher = FuzzySearcher(lines, config=config)
    results = searcher.search(args.query, limit=args.limit)

    for res in results:
        print(f"{res.score:.3f}\t{res.text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
