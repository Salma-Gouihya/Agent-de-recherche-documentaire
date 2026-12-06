"""Run ingestion on the demonstration corpus or explicitly supplied sources."""

import argparse
import logging
import sys
from pathlib import Path

from document_ingestion.pipeline import DEFAULT_OUTPUT, ingest_sources

DEFAULT_SOURCE = Path("data") / "raw" / "demo"


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest sources into the processed JSONL corpus.")
    parser.add_argument(
        "sources",
        nargs="*",
        help=f"Files or directories; defaults to the demonstration corpus at {DEFAULT_SOURCE}.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    sources = args.sources or [DEFAULT_SOURCE]
    result = ingest_sources(sources, args.output)
    if result.errors:
        print(f"{len(result.errors)} source(s) failed; see log output.", file=sys.stderr)
        return 1
    if not result.documents:
        print("No non-empty documents were ingested.", file=sys.stderr)
        return 1
    print(f"Saved {len(result.documents)} document(s) to {result.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
