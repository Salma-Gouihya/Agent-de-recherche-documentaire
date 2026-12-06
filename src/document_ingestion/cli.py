"""Command-line entry point for corpus ingestion."""

import argparse
import logging
import sys
from pathlib import Path

from document_ingestion.pipeline import DEFAULT_OUTPUT, ingest_sources


def main() -> int:
    parser = argparse.ArgumentParser(description="Load and clean document sources.")
    parser.add_argument("sources", nargs="+", help="Files, directories, or HTTP(S) HTML URLs.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output JSONL path.")
    parser.add_argument("--verbose", action="store_true", help="Enable informational logs.")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    result = ingest_sources(args.sources, args.output)
    print(f"Saved {len(result.documents)} document(s) to {result.output_path}")
    if result.errors:
        print(f"{len(result.errors)} source(s) could not be ingested.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
