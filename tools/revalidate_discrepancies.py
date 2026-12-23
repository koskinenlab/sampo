#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Revalidation of Discrepancies - SAMPO

Reviews cases where the model prediction differs from the ground truth annotation.
Allows experts to double-check annotations and update the label if the model's
prediction is considered correct or a different value is more appropriate.

With --review-all, also reviews agreeing cases (pred == gt) for full label verification.

Usage (run from project root):
    python tools/revalidate_discrepancies.py --input output/annotated.csv --entity menopause_symptom
    python tools/revalidate_discrepancies.py --input output/annotated.csv -e infarct_type --review-all
    python tools/revalidate_discrepancies.py --input output/annotated.csv  # All entities
"""

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from config import ENTITY_DEFINITIONS
except ImportError:
    ENTITY_DEFINITIONS = {}


# =============================================================================
# COLUMN DETECTION
# =============================================================================

def get_entity_columns(df: pd.DataFrame) -> Dict[str, dict]:
    """Get column names and type for each entity in the dataframe."""
    entities = {}
    for col in df.columns:
        if col.endswith("_value"):
            entity = col.replace("_value", "")
            if entity in ENTITY_DEFINITIONS:
                entity_type = ENTITY_DEFINITIONS[entity]["type"]
            else:
                vals = df[col].dropna()
                if len(vals) == 0:
                    entity_type = "unknown"
                elif set(vals.unique().astype(int)) <= {0, 1}:
                    entity_type = "binary"
                elif vals.dtype in ["int64", "float64"] and vals.max() > 1:
                    entity_type = "categorical" if len(vals.unique()) <= 10 else "numeric"
                else:
                    entity_type = "numeric"

            gt_col = None
            for c in [f"{entity}_ground_truth", f"{entity}_true", f"{entity}_truth", f"{entity}_gt"]:
                if c in df.columns:
                    gt_col = c
                    break

            info = {
                "type": entity_type,
                "value_col": col,
                "gt_col": gt_col,
                "summary_col": f"{entity}_summary" if f"{entity}_summary" in df.columns else None,
                "severity_col": f"{entity}_severity" if f"{entity}_severity" in df.columns else None,
                "severity_gt_col": f"{entity}_severity_ground_truth"
                if f"{entity}_severity_ground_truth" in df.columns
                else None,
            }
            if info["gt_col"]:
                entities[entity] = info
    return entities


def find_rows_to_review(
    df: pd.DataFrame,
    entity: str,
    entity_info: dict,
    text_col: str,
    review_all: bool = False,
) -> pd.DataFrame:
    """
    Return rows to review. By default only discrepancies (pred != gt).
    With review_all=True, include agreements as well (for full label verification).
    """
    vcol = entity_info["value_col"]
    gtcol = entity_info["gt_col"]
    entity_type = entity_info["type"]
    sevcol = entity_info.get("severity_col")
    sevgtcol = entity_info.get("severity_gt_col")

    valid = df[[vcol, gtcol]].notna().all(axis=1)
    sub = df[valid].copy()

    pred = pd.to_numeric(sub[vcol], errors="coerce")
    truth = pd.to_numeric(sub[gtcol], errors="coerce")

    if entity_type == "numeric":
        mask = pred != truth
    else:
        pred_int = pred.fillna(-1).astype(int)
        truth_int = truth.fillna(-1).astype(int)
        mask = pred_int != truth_int

    if entity_type == "binary_with_severity" and sevcol and sevgtcol and sevgtcol in df.columns:
        pos = (truth_int == 1) & (pred_int == 1)
        if pos.any():
            psev = pd.to_numeric(sub.loc[pos, sevcol], errors="coerce")
            tsev = pd.to_numeric(sub.loc[pos, sevgtcol], errors="coerce")
            sev_mismatch = pos & (
                psev.fillna(-1).astype(int) != tsev.fillna(-1).astype(int)
            )
            mask = mask | sev_mismatch

    if review_all:
        out = sub.copy()
        out["_orig_idx"] = sub.index
        out["_is_discrepancy"] = mask.values
    else:
        out = sub[mask].copy()
        out["_orig_idx"] = sub[mask].index
        out["_is_discrepancy"] = True

    return out.reset_index(drop=True)


def wrap_text(text: str, width: int = 78) -> str:
    """Wrap text for display."""
    if pd.isna(text) or not text:
        return "[No text]"
    text = str(text)
    words = text.split()
    lines = []
    line = []
    length = 0
    for w in words:
        if length + len(w) + 1 <= width:
            line.append(w)
            length += len(w) + 1
        else:
            if line:
                lines.append(" ".join(line))
            line = [w]
            length = len(w)
    if line:
        lines.append(" ".join(line))
    return "\n".join(lines)


# =============================================================================
# INTERACTIVE REVIEW
# =============================================================================

class Revalidator:
    def __init__(
        self,
        df: pd.DataFrame,
        rows_to_review: pd.DataFrame,
        entity: str,
        entity_info: dict,
        text_col: str,
        output_path: str,
        review_all: bool = False,
    ):
        self.df = df
        self.rows_to_review = rows_to_review
        self.entity = entity
        self.entity_info = entity_info
        self.text_col = text_col
        self.output_path = output_path
        self.review_all = review_all
        self.defn = ENTITY_DEFINITIONS.get(entity, {})

    def display_case(self, row: pd.Series, case_num: int, total: int) -> None:
        """Display a single case for review."""
        vcol = self.entity_info["value_col"]
        gtcol = self.entity_info["gt_col"]
        sumcol = self.entity_info.get("summary_col")
        sevcol = self.entity_info.get("severity_col")
        sevgtcol = self.entity_info.get("severity_gt_col")
        entity_type = self.entity_info["type"]

        orig_idx = int(row.get("_orig_idx", row.name))
        pred = row[vcol]
        gt = row[gtcol]
        is_disc = row.get("_is_discrepancy", True)

        tag = "DISCREPANCY" if is_disc else "AGREEMENT"
        print("\n" + "=" * 80)
        print(f"{tag} {case_num}/{total}  (row index {orig_idx})")
        print("=" * 80)
        print(f"\nENTITY: {self.entity} ({entity_type})")
        print(f"\n  Model prediction: {pred}")
        if entity_type == "binary_with_severity" and sevcol:
            psev = row.get(sevcol, "?")
            print(f"  Model severity:   {psev}")
        print(f"  Current ground truth: {gt}")
        if entity_type == "binary_with_severity" and sevgtcol:
            tsev = row.get(sevgtcol, "?")
            print(f"  Current GT severity: {tsev}")

        if sumcol and sumcol in row and pd.notna(row.get(sumcol)):
            s = str(row[sumcol])[:300]
            if len(str(row[sumcol])) > 300:
                s += "..."
            print(f"\n  Model summary:\n    {s}")

        print(f"\n  Clinical text:\n{'-' * 40}")
        print(wrap_text(row.get(self.text_col, "")))
        print("-" * 40)

    def get_options(self, row: pd.Series) -> Tuple[List[str], str]:
        """Return (list of option descriptions, prompt suffix)."""
        entity_type = self.entity_info["type"]
        vcol = self.entity_info["value_col"]
        gtcol = self.entity_info["gt_col"]
        pred = row[vcol]

        opts = [
            "[k] Keep current label (no change)",
            "[p] Use model prediction as new label",
            "[c] Enter different value",
            "[s] Skip (no change)",
            "[b] Back to previous",
            "[q] Save and quit",
        ]

        if entity_type == "categorical":
            cats = self.defn.get("categories", {})
            if cats:
                cat_str = ", ".join(f"{k}={v[:20]}" for k, v in cats.items())
                return opts, f"  Valid codes: {list(cats.keys())} ({cat_str})"
        elif entity_type == "binary_with_severity":
            sev = self.defn.get("severity_categories", {1: "mild", 2: "severe"})
            return opts, f"  Severity: {sev}"

        return opts, ""

    def apply_choice(
        self, orig_idx: int, choice: str, custom_value: Any = None
    ) -> Optional[str]:
        """Apply user choice. Returns None on success, or 'back'/'quit'."""
        gtcol = self.entity_info["gt_col"]
        vcol = self.entity_info["value_col"]
        entity_type = self.entity_info["type"]
        sevgtcol = self.entity_info.get("severity_gt_col")

        if choice == "k" or choice == "s":
            return None
        if choice == "q":
            return "quit"
        if choice == "b":
            return "back"

        if choice == "p":
            pred = self.df.loc[orig_idx, vcol]
            if pd.notna(pred):
                self.df.loc[orig_idx, gtcol] = int(float(pred))
                if entity_type == "binary_with_severity":
                    if sevgtcol not in self.df.columns:
                        self.df[sevgtcol] = np.nan
                    sevcol = self.entity_info.get("severity_col")
                    if int(float(pred)) == 1 and sevcol and pd.notna(self.df.loc[orig_idx, sevcol]):
                        self.df.loc[orig_idx, sevgtcol] = int(float(self.df.loc[orig_idx, sevcol]))
                    else:
                        self.df.loc[orig_idx, sevgtcol] = np.nan
            return None

        if choice == "c" and custom_value is not None:
            try:
                if entity_type == "numeric":
                    self.df.loc[orig_idx, gtcol] = float(custom_value)
                else:
                    self.df.loc[orig_idx, gtcol] = int(custom_value)
                    if entity_type == "binary_with_severity" and sevgtcol:
                        if sevgtcol not in self.df.columns:
                            self.df[sevgtcol] = np.nan
                        if int(custom_value) == 1:
                            sev = input("  Enter severity (1=mild, 2=severe): ").strip()
                            if sev in ("1", "2"):
                                self.df.loc[orig_idx, sevgtcol] = int(sev)
                        else:
                            self.df.loc[orig_idx, sevgtcol] = np.nan
                return None
            except (ValueError, TypeError):
                print("  Invalid value, no change applied.")
                return None
        return None

    def run(self) -> None:
        """Run interactive revalidation."""
        total = len(self.rows_to_review)
        if total == 0:
            disc_label = "cases" if self.review_all else "discrepancies"
            print(f"\nNo {disc_label} found for this entity.")
            return

        if self.review_all:
            n_disc = self.rows_to_review["_is_discrepancy"].sum()
            n_agr = total - n_disc
            print(f"\nFound {total} cases for {self.entity} ({n_disc} discrepancies, {n_agr} agreements).")
        else:
            print(f"\nFound {total} discrepancies for {self.entity}.")
        print("Review each case and decide whether to keep or update the label.\n")

        idx = 0
        history: List[int] = []

        while idx < total:
            row = self.rows_to_review.iloc[idx]
            orig_idx = int(row.get("_orig_idx", row.name))
            self.display_case(row, idx + 1, total)
            opts, extra = self.get_options(row)
            for o in opts:
                print(o)
            if extra:
                print(extra)

            raw = input("\nYour choice: ").strip().lower()
            if not raw:
                raw = "s"

            if raw == "c":
                custom = input("  Enter new value: ").strip()
                result = self.apply_choice(orig_idx, "c", custom)
            else:
                result = self.apply_choice(orig_idx, raw)

            if result == "quit":
                self.df.to_csv(self.output_path, index=False, encoding="utf-8")
                print(f"\nProgress saved to {self.output_path}")
                return
            if result == "back":
                if history:
                    idx = history.pop()
                else:
                    idx = max(0, idx - 1)
                continue

            if raw in ("k", "p", "c") or (raw == "c" and result is None):
                history.append(idx)
            self.df.to_csv(self.output_path, index=False, encoding="utf-8")
            idx += 1

        print("\n" + "=" * 80)
        print("REVALIDATION COMPLETE")
        print("=" * 80)
        print(f"Output saved to: {self.output_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Revalidate discrepancy cases: review and optionally correct labels",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python tools/revalidate_discrepancies.py -i output/annotated.csv -e menopause_symptom
  python tools/revalidate_discrepancies.py -i output/annotated.csv -e infarct_type --review-all
  python tools/revalidate_discrepancies.py -i output/annotated.csv  # All entities, discrepancies only
        """,
    )
    parser.add_argument("--input", "-i", required=True, help="Annotated CSV file")
    parser.add_argument("--output", "-o", default=None, help="Output CSV (default: overwrite input)")
    parser.add_argument("--entity", "-e", default=None, help="Entity to review (default: all)")
    parser.add_argument(
        "--text-column",
        default="text",
        help="Column with clinical text (default: text)",
    )
    parser.add_argument(
        "--review-all",
        action="store_true",
        help="Also review agreeing cases (pred == gt) for full label verification",
    )
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"ERROR: File not found: {args.input}")
        sys.exit(1)

    output_path = args.output or args.input
    df = pd.read_csv(args.input)
    text_col = args.text_column
    if text_col not in df.columns:
        for c in ["text", "clinical_text", "note", "record"]:
            if c in df.columns:
                text_col = c
                break
        else:
            print(f"WARNING: Text column '{args.text_column}' not found. Using first column.")
            text_col = df.columns[0]

    entities = get_entity_columns(df)
    if not entities:
        print("No entities with ground truth found.")
        sys.exit(1)

    to_review = [args.entity] if args.entity else list(entities.keys())
    for entity in to_review:
        if entity not in entities:
            print(f"Entity '{entity}' not found. Available: {list(entities.keys())}")
            continue

        entity_info = entities[entity]
        rows = find_rows_to_review(
            df, entity, entity_info, text_col, review_all=args.review_all
        )
        r = Revalidator(
            df, rows, entity, entity_info, text_col, output_path,
            review_all=args.review_all,
        )
        r.run()


if __name__ == "__main__":
    main()
