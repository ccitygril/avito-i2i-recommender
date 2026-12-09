"""Read parquet schemas and aggregate counts without exporting raw identifiers."""

import argparse
import json
from pathlib import Path

import polars as pl


def audit_file(path: Path) -> dict:
    frame = pl.scan_parquet(path)
    schema = frame.collect_schema()
    expressions = [pl.len().alias("rows")]
    for column in schema.names():
        expressions.append(pl.col(column).null_count().alias(f"nulls:{column}"))
        if column in {"event_time_offset_us", "anchor_view_offset_us"}:
            expressions.extend([
                pl.col(column).min().alias(f"min:{column}"),
                pl.col(column).max().alias(f"max:{column}"),
            ])
    stats = frame.select(expressions).collect(engine="streaming").row(0, named=True)
    result = {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "schema": {name: str(dtype) for name, dtype in schema.items()},
        "statistics": stats,
    }
    if "event_type" in schema:
        result["event_counts"] = (
            frame.group_by("event_type").len().sort("len", descending=True)
            .collect(engine="streaming").to_dicts()
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/data_audit.json"))
    args = parser.parse_args()
    files = sorted(args.data_dir.glob("*.parquet"))
    if not files:
        parser.error(f"No parquet files found in {args.data_dir}")
    report = {"files": [audit_file(path) for path in files]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Audit saved to {args.output}")


if __name__ == "__main__":
    main()
