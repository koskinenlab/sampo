#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Validate stratum outputs before combining a single run."""

import argparse
import json
from pathlib import Path
import re

import pandas as pd


STRATUM_ORDER = ["max", "very_long", "long", "medium", "short"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-d", "--directory", type=Path, default=Path("output"))
    parser.add_argument("-t", "--timestamp", required=True)
    parser.add_argument("--temp", type=int, help="Temperature in hundredths (e.g. 60 for 0.60)")
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--stratum-order", nargs="+", default=STRATUM_ORDER)
    parser.add_argument("--allow-partial", action="store_true",
                        help="Allow missing strata or a historical run without a manifest")
    args = parser.parse_args()
    if not args.timestamp.isdigit() or len(set(args.stratum_order)) != len(args.stratum_order):
        parser.error("Expected a numeric timestamp and a unique list of strata")

    runs = {}
    for path in args.directory.glob(f"{args.timestamp}_stratum_*_temp*.csv"):
        match = re.fullmatch(r"\d+_stratum_(.+)_temp(\d+)\.csv", path.name)
        if match:
            name, temp = match.groups()
            files = runs.setdefault(int(temp), {})
            if name in files:
                parser.error("Duplicate stratum for one temperature")
            files[name] = path
    if args.temp is None and len(runs) != 1:
        parser.error("Expected one temperature; use --temp to select a single run")
    temp = args.temp if args.temp is not None else next(iter(runs))
    files = runs.get(temp)
    if not files or not set(files).issubset(args.stratum_order):
        parser.error("No files or unexpected strata for selected run")

    manifest = args.directory / f"{args.timestamp}_strata_temp{temp}.json"
    counts, entities = {}, []
    if manifest.is_file():
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        counts, entities = metadata["counts"], metadata["entities"]
        if metadata["temperature"] != temp / 100 or not set(files).issubset(counts):
            parser.error("Files do not match the selected run manifest")
    partial = set(counts) != set(files)
    if partial and not args.allow_partial:
        parser.error("Missing manifest or strata; use --allow-partial only for incomplete recovery")

    frames = []
    for name in args.stratum_order:
        if name not in files:
            continue
        frame = pd.read_csv(files[name], dtype={"patient_id": str})
        if frame.empty or (counts and len(frame) != counts[name]):
            parser.error("Empty or truncated stratum")
        if "text_length_stratum" not in frame or not frame["text_length_stratum"].eq(name).all():
            parser.error("Stratum label mismatch")
        if "requested_temperature" in frame and not frame["requested_temperature"].eq(temp / 100).all():
            parser.error("Temperature mismatch inside stratum")
        if counts and "requested_temperature" not in frame:
            parser.error("Missing requested temperature")
        for entity in entities:
            prefix = re.sub(r"[().,]", "", entity.replace(" ", "_").replace("-", "_"))
            if not {prefix + suffix for suffix in ("_value", "_status", "_summary")}.issubset(frame):
                parser.error("Missing entity columns")
            if not frame[prefix + "_status"].isin(["success", "not_documented", "failed"]).all():
                parser.error("Missing or unknown extraction status")
        if frames and not frame.columns.equals(frames[0].columns):
            parser.error("Stratum schemas differ")
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    if "text_length" in combined:
        combined = combined.sort_values("text_length", ascending=False)
    if partial:
        combined["partial_recovery"] = True
        print("WARNING: partial or unverifiable recovery; not a complete run")
    kind = "partial" if partial else "combined"
    output = args.output or args.directory / f"{args.timestamp}_{kind}_temp{temp}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output, mode="x", index=False, encoding="utf-8")
    print(f"Joined {len(frames)} strata ({len(combined)} rows)")
    return 0


if __name__ == "__main__":
    exit(main())
