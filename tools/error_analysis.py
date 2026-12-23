#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Error Analysis Tool for Clinical Extraction Pipeline

Analyzes prediction errors to help optimize prompts for:
- Binary classification (0/1)
- Numeric extraction
- Categorical classification (with rare class focus)
- Binary with severity (0/1 + mild/severe when present)

Usage (run from project root):
    python tools/error_analysis.py --input results.csv --entity seizure --type binary
    python tools/error_analysis.py --input results.csv --entity infarct_type --type categorical --focus-rare
    python tools/error_analysis.py --input results.csv --entity apgar_1 --type numeric
    python tools/error_analysis.py --input results.csv --entity menopause_symptom --type binary_with_severity

Author: Clinical NLP Pipeline
"""

import argparse
import os
import textwrap
from collections import Counter
from datetime import datetime
from typing import Optional, Dict, List, Tuple

import numpy as np
import pandas as pd


# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================

def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV data."""
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} records from {filepath}")
    return df


class ErrorLogger:
    """Logger for writing error cases to file with full texts."""
    
    def __init__(self, filepath: Optional[str] = None, entity: str = "", entity_type: str = ""):
        self.filepath = filepath
        self.entity = entity
        self.entity_type = entity_type
        self.file = None
        
        if filepath:
            # Create directory if needed
            dir_path = os.path.dirname(filepath)
            if dir_path and not os.path.exists(dir_path):
                os.makedirs(dir_path, exist_ok=True)
            self.file = open(filepath, 'w', encoding='utf-8')
            self._write_header()
    
    def _write_header(self):
        """Write log file header."""
        if not self.file:
            return
        self.file.write("=" * 80 + "\n")
        self.file.write(f"ERROR ANALYSIS LOG - {self.entity} ({self.entity_type})\n")
        self.file.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        self.file.write("=" * 80 + "\n\n")
    
    def write_section(self, title: str):
        """Write a section header."""
        if not self.file:
            return
        self.file.write("\n" + "=" * 80 + "\n")
        self.file.write(f"{title}\n")
        self.file.write("=" * 80 + "\n\n")
    
    def write_error_case(
        self, 
        index: int,
        predicted,
        actual,
        text: str,
        summary: str = "",
        error_type: str = "",
        additional_info: Dict = None
    ):
        """Write a single error case with full text."""
        if not self.file:
            return
        
        self.file.write("-" * 80 + "\n")
        self.file.write(f"CASE #{index}\n")
        self.file.write(f"Error Type: {error_type}\n")
        self.file.write(f"Predicted: {predicted}\n")
        self.file.write(f"Actual: {actual}\n")
        
        if additional_info:
            for key, value in additional_info.items():
                self.file.write(f"{key}: {value}\n")
        
        self.file.write(f"\nModel Summary:\n{summary}\n")
        self.file.write(f"\nFull Clinical Text:\n{'-' * 40}\n{text}\n{'-' * 40}\n\n")
    
    def write_summary(self, summary_dict: Dict):
        """Write analysis summary."""
        if not self.file:
            return
        self.file.write("\n" + "=" * 80 + "\n")
        self.file.write("SUMMARY\n")
        self.file.write("=" * 80 + "\n")
        for key, value in summary_dict.items():
            self.file.write(f"{key}: {value}\n")
    
    def close(self):
        """Close the log file."""
        if self.file:
            self.file.write("\n" + "=" * 80 + "\n")
            self.file.write("END OF LOG\n")
            self.file.write("=" * 80 + "\n")
            self.file.close()
            print(f"\nError log saved to: {self.filepath}")


def get_columns(
    df: pd.DataFrame, entity: str
) -> Tuple[str, str, str, str, Optional[str], Optional[str]]:
    """Get column names for entity. Returns (pred, truth, summary, text, pred_sev, truth_sev)."""
    pred_col = f"{entity}_value"
    summary_col = f"{entity}_summary"

    # Try to find ground truth column (various naming conventions)
    truth_candidates = [
        f"{entity}_true",
        f"{entity}_truth",
        f"{entity}_gt",
        f"{entity}_ground_truth",
        f"{entity}_label_true",
        f"{entity}_annotated",
        f"true_{entity}",
        f"gt_{entity}",
    ]

    truth_col = None
    for candidate in truth_candidates:
        if candidate in df.columns:
            truth_col = candidate
            break

    # Severity columns (binary_with_severity)
    pred_sev_col = f"{entity}_severity" if f"{entity}_severity" in df.columns else None
    truth_sev_candidates = [
        f"{entity}_severity_ground_truth",
        f"{entity}_severity_true",
        f"{entity}_severity_gt",
    ]
    truth_sev_col = None
    for candidate in truth_sev_candidates:
        if candidate in df.columns:
            truth_sev_col = candidate
            break

    # Find text column
    text_candidates = ["text", "clinical_text", "note", "record", "statement"]
    text_col = None
    for candidate in text_candidates:
        if candidate in df.columns:
            text_col = candidate
            break

    return pred_col, truth_col, summary_col, text_col, pred_sev_col, truth_sev_col


def analyze_binary(
    df: pd.DataFrame, 
    pred_col: str, 
    truth_col: str, 
    summary_col: str,
    text_col: str,
    show_samples: int = 3,
    logger: Optional[ErrorLogger] = None
) -> Dict:
    """Analyze binary classification errors."""
    
    print("\n" + "=" * 70)
    print("BINARY CLASSIFICATION ERROR ANALYSIS")
    print("=" * 70)
    
    # Filter to rows with both prediction and truth
    valid = df[[pred_col, truth_col]].notna().all(axis=1)
    data = df[valid].copy()
    
    pred = data[pred_col].astype(int)
    truth = data[truth_col].astype(int)
    
    # Basic stats
    total = len(data)
    correct = (pred == truth).sum()
    accuracy = correct / total if total > 0 else 0
    
    print(f"\nTotal samples: {total}")
    print(f"Correct: {correct} ({accuracy:.1%})")
    print(f"Errors: {total - correct} ({1 - accuracy:.1%})")
    
    # Confusion breakdown
    tp = ((pred == 1) & (truth == 1)).sum()
    tn = ((pred == 0) & (truth == 0)).sum()
    fp = ((pred == 1) & (truth == 0)).sum()
    fn = ((pred == 0) & (truth == 1)).sum()
    
    print(f"\n{'Confusion Matrix':^30}")
    print("-" * 30)
    print(f"{'':10} {'Pred=0':>8} {'Pred=1':>8}")
    print(f"{'True=0':10} {tn:>8} {fp:>8}")
    print(f"{'True=1':10} {fn:>8} {tp:>8}")
    
    # Calculate metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\nMetrics:")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall:    {recall:.3f}")
    print(f"  Specificity: {specificity:.3f}")
    print(f"  F1 Score:  {f1:.3f}")
    
    # Show error samples and log to file
    if fp > 0:
        print(f"\n{'FALSE POSITIVES (Predicted 1, Actually 0)':^70}")
        print("-" * 70)
        print(f"Count: {fp} - Model incorrectly says PRESENT when ABSENT")
        fp_samples = data[(pred == 1) & (truth == 0)]
        _show_samples(fp_samples, text_col, summary_col, show_samples)
        
        # Log all FP cases to file
        if logger:
            logger.write_section(f"FALSE POSITIVES - Predicted 1, Actually 0 ({fp} cases)")
            for i, (idx, row) in enumerate(fp_samples.iterrows()):
                logger.write_error_case(
                    index=i + 1,
                    predicted=1,
                    actual=0,
                    text=str(row.get(text_col, "")) if text_col else "",
                    summary=str(row.get(summary_col, "")) if summary_col else "",
                    error_type="FALSE POSITIVE"
                )
    
    if fn > 0:
        print(f"\n{'FALSE NEGATIVES (Predicted 0, Actually 1)':^70}")
        print("-" * 70)
        print(f"Count: {fn} - Model incorrectly says ABSENT when PRESENT")
        fn_samples = data[(pred == 0) & (truth == 1)]
        _show_samples(fn_samples, text_col, summary_col, show_samples)
        
        # Log all FN cases to file
        if logger:
            logger.write_section(f"FALSE NEGATIVES - Predicted 0, Actually 1 ({fn} cases)")
            for i, (idx, row) in enumerate(fn_samples.iterrows()):
                logger.write_error_case(
                    index=i + 1,
                    predicted=0,
                    actual=1,
                    text=str(row.get(text_col, "")) if text_col else "",
                    summary=str(row.get(summary_col, "")) if summary_col else "",
                    error_type="FALSE NEGATIVE"
                )
    
    # Actionable insights
    print("\n" + "=" * 70)
    print("ACTIONABLE INSIGHTS")
    print("=" * 70)
    
    if fp > fn:
        print("• Model is OVER-PREDICTING (too many false positives)")
        print("  → Consider adding stricter criteria in prompt")
        print("  → Add negative examples of what should NOT be classified as present")
    elif fn > fp:
        print("• Model is UNDER-PREDICTING (too many false negatives)")
        print("  → Consider adding more inclusive terms in prompt")
        print("  → Review false negative samples for missed patterns")
    else:
        print("• Errors are balanced between false positives and negatives")
    
    # Write summary to log
    if logger:
        logger.write_summary({
            "Total samples": total,
            "Accuracy": f"{accuracy:.3f}",
            "Precision": f"{precision:.3f}",
            "Recall": f"{recall:.3f}",
            "F1 Score": f"{f1:.3f}",
            "False Positives": fp,
            "False Negatives": fn,
        })
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fp": fp,
        "fn": fn,
    }


def analyze_numeric(
    df: pd.DataFrame,
    pred_col: str,
    truth_col: str,
    summary_col: str,
    text_col: str,
    show_samples: int = 3,
    logger: Optional[ErrorLogger] = None
) -> Dict:
    """Analyze numeric extraction errors."""
    
    print("\n" + "=" * 70)
    print("NUMERIC EXTRACTION ERROR ANALYSIS")
    print("=" * 70)
    
    # Filter to rows with both prediction and truth
    valid = df[[pred_col, truth_col]].notna().all(axis=1)
    data = df[valid].copy()
    
    pred = pd.to_numeric(data[pred_col], errors='coerce')
    truth = pd.to_numeric(data[truth_col], errors='coerce')
    
    # Basic stats
    total = len(data)
    exact_match = (pred == truth).sum()
    
    # Calculate error metrics
    errors = pred - truth
    mae = errors.abs().mean()
    rmse = np.sqrt((errors ** 2).mean())
    
    print(f"\nTotal samples: {total}")
    print(f"Exact matches: {exact_match} ({exact_match/total:.1%})")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    
    # Error distribution
    print(f"\nError Distribution:")
    print(f"  Min error: {errors.min():.2f}")
    print(f"  Max error: {errors.max():.2f}")
    print(f"  Mean error: {errors.mean():.2f}")
    print(f"  Std error: {errors.std():.2f}")
    
    # Off-by-one analysis (common in numeric extraction)
    off_by_one = ((errors.abs() > 0) & (errors.abs() <= 1)).sum()
    off_by_more = (errors.abs() > 1).sum()
    
    print(f"\nError Breakdown:")
    print(f"  Off by ≤1: {off_by_one}")
    print(f"  Off by >1: {off_by_more}")
    
    # Show error samples
    if off_by_more > 0:
        print(f"\n{'LARGE ERRORS (Off by more than 1)':^70}")
        print("-" * 70)
        large_errors = data[errors.abs() > 1].copy()
        large_errors['_error'] = (pred - truth)[errors.abs() > 1]
        large_errors = large_errors.sort_values('_error', key=abs, ascending=False)
        
        for i, (_, row) in enumerate(large_errors.head(show_samples).iterrows()):
            print(f"\n[Sample {i+1}] Predicted: {row[pred_col]}, Actual: {row[truth_col]}, Error: {row['_error']:.1f}")
            if text_col and text_col in row:
                print(f"Text: {_truncate_text(row[text_col], 300)}")
            if summary_col and summary_col in row and pd.notna(row[summary_col]):
                print(f"Summary: {row[summary_col][:100]}...")
    
    # Log all errors to file
    if logger:
        all_errors = data[errors != 0].copy()
        all_errors['_error'] = errors[errors != 0]
        all_errors = all_errors.sort_values('_error', key=abs, ascending=False)
        
        logger.write_section(f"ALL NUMERIC ERRORS ({len(all_errors)} cases)")
        for i, (idx, row) in enumerate(all_errors.iterrows()):
            logger.write_error_case(
                index=i + 1,
                predicted=row[pred_col],
                actual=row[truth_col],
                text=str(row.get(text_col, "")) if text_col else "",
                summary=str(row.get(summary_col, "")) if summary_col else "",
                error_type=f"NUMERIC ERROR (diff: {row['_error']:.1f})",
                additional_info={"Error magnitude": f"{row['_error']:.2f}"}
            )
    
    # Null analysis
    pred_nulls = df[pred_col].isna().sum()
    truth_nulls = df[truth_col].isna().sum()
    
    print(f"\nNull Values:")
    print(f"  Predictions with null: {pred_nulls}")
    print(f"  Ground truth with null: {truth_nulls}")
    
    # Actionable insights
    print("\n" + "=" * 70)
    print("ACTIONABLE INSIGHTS")
    print("=" * 70)
    
    if off_by_one > off_by_more:
        print("• Most errors are off-by-one")
        print("  → Check if prompt handles 'x/y' notation correctly")
        print("  → Verify first vs second value extraction")
    
    if errors.mean() > 0:
        print("• Model tends to OVER-ESTIMATE values")
    elif errors.mean() < 0:
        print("• Model tends to UNDER-ESTIMATE values")
    
    # Write summary to log
    if logger:
        logger.write_summary({
            "Total samples": total,
            "Exact matches": f"{exact_match} ({exact_match/total:.1%})" if total > 0 else "N/A",
            "MAE": f"{mae:.2f}",
            "RMSE": f"{rmse:.2f}",
            "Off by ≤1": off_by_one,
            "Off by >1": off_by_more,
        })
    
    return {
        "exact_match": exact_match / total if total > 0 else 0,
        "mae": mae,
        "rmse": rmse,
    }


def analyze_categorical(
    df: pd.DataFrame,
    pred_col: str,
    truth_col: str,
    summary_col: str,
    text_col: str,
    categories: Optional[Dict] = None,
    focus_rare: bool = False,
    rare_threshold: int = 10,
    show_samples: int = 3,
    logger: Optional[ErrorLogger] = None
) -> Dict:
    """Analyze categorical classification errors with rare class focus."""
    
    print("\n" + "=" * 70)
    print("CATEGORICAL CLASSIFICATION ERROR ANALYSIS")
    print("=" * 70)
    
    # Filter to rows with both prediction and truth
    valid = df[[pred_col, truth_col]].notna().all(axis=1)
    data = df[valid].copy()
    
    pred = data[pred_col].astype(int)
    truth = data[truth_col].astype(int)
    
    # Basic stats
    total = len(data)
    correct = (pred == truth).sum()
    accuracy = correct / total if total > 0 else 0
    
    print(f"\nTotal samples: {total}")
    print(f"Correct: {correct} ({accuracy:.1%})")
    print(f"Errors: {total - correct} ({1 - accuracy:.1%})")
    
    # Class distribution
    truth_counts = truth.value_counts().sort_index()
    pred_counts = pred.value_counts().sort_index()
    
    print(f"\n{'Class Distribution':^50}")
    print("-" * 50)
    print(f"{'Class':^10} {'True Count':^12} {'Pred Count':^12} {'Diff':^10}")
    
    all_classes = sorted(set(truth.unique()) | set(pred.unique()))
    rare_classes = []
    
    for cls in all_classes:
        true_n = truth_counts.get(cls, 0)
        pred_n = pred_counts.get(cls, 0)
        diff = pred_n - true_n
        diff_str = f"+{diff}" if diff > 0 else str(diff)
        
        label = ""
        if categories and cls in categories:
            label = f" ({categories[cls][:15]})"
        
        if true_n <= rare_threshold:
            rare_classes.append(cls)
            print(f"{cls:^10}{label} {true_n:^12} {pred_n:^12} {diff_str:^10} ** RARE **")
        else:
            print(f"{cls:^10}{label} {true_n:^12} {pred_n:^12} {diff_str:^10}")
    
    # Confusion matrix
    print(f"\n{'Confusion Matrix':^50}")
    print("-" * 50)
    
    # Build confusion matrix
    confusion = {}
    for t in all_classes:
        confusion[t] = {}
        for p in all_classes:
            confusion[t][p] = ((truth == t) & (pred == p)).sum()
    
    # Print header
    header = "True\\Pred"
    for p in all_classes:
        header += f" {p:>6}"
    print(header)
    
    # Print rows
    for t in all_classes:
        row = f"    {t:>4} "
        for p in all_classes:
            val = confusion[t][p]
            if t == p:
                row += f" [{val:>4}]"  # Correct predictions in brackets
            elif val > 0:
                row += f"  {val:>4} "  # Errors
            else:
                row += f"  {'·':>4} "  # Zero
        print(row)
    
    # Per-class metrics
    print(f"\n{'Per-Class Metrics':^60}")
    print("-" * 60)
    print(f"{'Class':^8} {'Precision':^10} {'Recall':^10} {'F1':^10} {'Support':^10}")
    
    class_metrics = {}
    for cls in all_classes:
        tp = confusion[cls][cls]
        fp = sum(confusion[t][cls] for t in all_classes if t != cls)
        fn = sum(confusion[cls][p] for p in all_classes if p != cls)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        support = truth_counts.get(cls, 0)
        
        class_metrics[cls] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
        
        rare_marker = " *" if cls in rare_classes else ""
        print(f"{cls:^8} {precision:^10.2f} {recall:^10.2f} {f1:^10.2f} {support:^10}{rare_marker}")
    
    # Error analysis by confusion pair
    print(f"\n{'Error Patterns (Predicted → Actual)':^70}")
    print("-" * 70)
    
    error_pairs = []
    for t in all_classes:
        for p in all_classes:
            if t != p and confusion[t][p] > 0:
                error_pairs.append((t, p, confusion[t][p]))
    
    # Sort by frequency
    error_pairs.sort(key=lambda x: x[2], reverse=True)
    
    for true_cls, pred_cls, count in error_pairs:
        true_label = categories.get(true_cls, str(true_cls)) if categories else str(true_cls)
        pred_label = categories.get(pred_cls, str(pred_cls)) if categories else str(pred_cls)
        
        print(f"\n[{count} cases] Model predicted {pred_cls} ({pred_label}) but actual was {true_cls} ({true_label})")
        
        # Show samples
        error_samples = data[(pred == pred_cls) & (truth == true_cls)]
        _show_samples(error_samples, text_col, summary_col, min(show_samples, count))
        
        # Log all cases for this confusion pair
        if logger:
            logger.write_section(
                f"CONFUSION: Predicted {pred_cls} ({pred_label}) → Actual {true_cls} ({true_label}) - {count} cases"
            )
            for i, (idx, row) in enumerate(error_samples.iterrows()):
                logger.write_error_case(
                    index=i + 1,
                    predicted=f"{pred_cls} ({pred_label})",
                    actual=f"{true_cls} ({true_label})",
                    text=str(row.get(text_col, "")) if text_col else "",
                    summary=str(row.get(summary_col, "")) if summary_col else "",
                    error_type=f"MISCLASSIFICATION: {true_cls} → {pred_cls}"
                )
    
    # Rare class focus
    if focus_rare and rare_classes:
        print("\n" + "=" * 70)
        print("RARE CLASS FOCUS ANALYSIS")
        print("=" * 70)
        
        for cls in rare_classes:
            label = categories.get(cls, str(cls)) if categories else str(cls)
            print(f"\n{'Class ' + str(cls) + ' (' + label + ')':^70}")
            print("-" * 70)
            
            cls_metrics = class_metrics[cls]
            print(f"Support: {cls_metrics['support']}")
            print(f"Recall: {cls_metrics['recall']:.2f} (correctly identified {int(cls_metrics['recall'] * cls_metrics['support'])} of {cls_metrics['support']})")
            
            # Where are the misses going?
            print(f"\nMisclassification breakdown:")
            for p in all_classes:
                if p != cls and confusion[cls][p] > 0:
                    pred_label = categories.get(p, str(p)) if categories else str(p)
                    print(f"  → Incorrectly classified as {p} ({pred_label}): {confusion[cls][p]} cases")
            
            # Show all missed samples for rare classes
            missed = data[(truth == cls) & (pred != cls)]
            if len(missed) > 0:
                print(f"\nAll {len(missed)} missed cases for class {cls}:")
                _show_samples(missed, text_col, summary_col, len(missed))
    
    # Actionable insights
    print("\n" + "=" * 70)
    print("ACTIONABLE INSIGHTS")
    print("=" * 70)
    
    # Find biggest confusion pairs
    if error_pairs:
        top_confusion = error_pairs[0]
        true_cls, pred_cls, count = top_confusion
        true_label = categories.get(true_cls, str(true_cls)) if categories else str(true_cls)
        pred_label = categories.get(pred_cls, str(pred_cls)) if categories else str(pred_cls)
        
        print(f"• Biggest confusion: {true_cls} ({true_label}) → {pred_cls} ({pred_label}) with {count} cases")
        print(f"  → Add explicit rules to distinguish these two classes")
        print(f"  → Consider adding: 'If X, it's {true_cls}, NOT {pred_cls}'")
    
    # Rare class issues
    for cls in rare_classes:
        if class_metrics[cls]['recall'] < 0.5:
            label = categories.get(cls, str(cls)) if categories else str(cls)
            print(f"• Class {cls} ({label}) has low recall ({class_metrics[cls]['recall']:.2f})")
            print(f"  → Add more examples/terms for this class")
            print(f"  → Consider prioritizing this class in classification order")
    
    # Write summary to log
    if logger:
        summary_dict = {
            "Total samples": total,
            "Accuracy": f"{accuracy:.3f}",
            "Total errors": total - correct,
        }
        for cls in all_classes:
            label = categories.get(cls, str(cls)) if categories else str(cls)
            m = class_metrics[cls]
            summary_dict[f"Class {cls} ({label})"] = f"P={m['precision']:.2f}, R={m['recall']:.2f}, F1={m['f1']:.2f}, Support={m['support']}"
        logger.write_summary(summary_dict)
    
    return {
        "accuracy": accuracy,
        "class_metrics": class_metrics,
        "confusion": confusion,
    }


def analyze_binary_with_severity(
    df: pd.DataFrame,
    pred_col: str,
    truth_col: str,
    pred_sev_col: Optional[str],
    truth_sev_col: Optional[str],
    summary_col: str,
    text_col: str,
    severity_categories: Optional[Dict[int, str]] = None,
    show_samples: int = 3,
    logger: Optional[ErrorLogger] = None,
) -> Dict:
    """Analyze binary_with_severity errors: binary presence + severity (on positive cases only)."""
    # Part 1: Binary analysis (same as analyze_binary)
    binary_result = analyze_binary(
        df, pred_col, truth_col, summary_col, text_col, show_samples, logger
    )

    # Part 2: Severity analysis (positive cases only)
    if not pred_sev_col or pred_sev_col not in df.columns:
        print("\n[Severity columns not found - skipping severity analysis]")
        return {"binary": binary_result, "severity": None}
    if not truth_sev_col or truth_sev_col not in df.columns:
        print("\n[Severity ground truth column not found - skipping severity analysis]")
        return {"binary": binary_result, "severity": None}

    valid = df[[pred_col, truth_col, pred_sev_col, truth_sev_col]].notna().all(axis=1)
    pos_mask = (df[pred_col] == 1) & (df[truth_col] == 1) & valid
    data = df[pos_mask].copy()
    if len(data) == 0:
        print("\n[No positive cases (both pred and truth=1) - skipping severity analysis]")
        return {"binary": binary_result, "severity": None}

    pred_sev = data[pred_sev_col].astype(int)
    truth_sev = data[truth_sev_col].astype(int)

    print("\n" + "=" * 70)
    print("SEVERITY ERROR ANALYSIS (Positive Cases Only)")
    print("=" * 70)

    total_sev = len(data)
    correct_sev = (pred_sev == truth_sev).sum()
    acc_sev = correct_sev / total_sev if total_sev > 0 else 0

    print(f"\nPositive cases: {total_sev}")
    print(f"Severity correct: {correct_sev} ({acc_sev:.1%})")
    print(f"Severity errors: {total_sev - correct_sev}")

    cats = severity_categories or {1: "mild", 2: "severe"}
    all_sev = sorted(set(pred_sev) | set(truth_sev))
    confusion = {}
    for t in all_sev:
        confusion[t] = {}
        for p in all_sev:
            confusion[t][p] = ((truth_sev == t) & (pred_sev == p)).sum()

    print(f"\nSeverity confusion (rows=actual, cols=predicted):")
    print(f"{'':10}" + "".join(f"{cats.get(p, p):>12}" for p in all_sev))
    for t in all_sev:
        row = " ".join(f"{confusion[t][p]:>12}" for p in all_sev)
        print(f"{cats.get(t, t):10}{row}")

    # Show severity error samples
    sev_errors = data[pred_sev != truth_sev]
    if len(sev_errors) > 0:
        print(f"\nSeverity misclassification samples ({len(sev_errors)} total):")
        for i, (_, row) in enumerate(sev_errors.head(show_samples).iterrows()):
            p_sev = int(row[pred_sev_col])
            t_sev = int(row[truth_sev_col])
            print(f"\n  [Sample {i+1}] Predicted {p_sev} ({cats.get(p_sev, p_sev)}) → Actual {t_sev} ({cats.get(t_sev, t_sev)})")
            if text_col and text_col in row and pd.notna(row[text_col]):
                print(f"  Text: {_truncate_text(row[text_col], 200)}")
            if summary_col and summary_col in row and pd.notna(row[summary_col]):
                print(f"  Summary: {str(row[summary_col])[:120]}...")

        if logger:
            logger.write_section(f"SEVERITY MISCLASSIFICATIONS - {len(sev_errors)} cases")
            for i, (idx, row) in enumerate(sev_errors.iterrows()):
                logger.write_error_case(
                    index=i + 1,
                    predicted=f"{int(row[pred_sev_col])} ({cats.get(int(row[pred_sev_col]), '?')})",
                    actual=f"{int(row[truth_sev_col])} ({cats.get(int(row[truth_sev_col]), '?')})",
                    text=str(row.get(text_col, "")) if text_col else "",
                    summary=str(row.get(summary_col, "")) if summary_col else "",
                    error_type="SEVERITY MISCLASSIFICATION",
                )

    return {"binary": binary_result, "severity": {"accuracy": acc_sev, "n": total_sev}}


def _show_samples(df: pd.DataFrame, text_col: str, summary_col: str, n: int):
    """Show sample rows."""
    for i, (_, row) in enumerate(df.head(n).iterrows()):
        print(f"\n  [Sample {i+1}]")
        if text_col and text_col in row and pd.notna(row[text_col]):
            print(f"  Text: {_truncate_text(row[text_col], 300)}")
        if summary_col and summary_col in row and pd.notna(row[summary_col]):
            print(f"  Model summary: {str(row[summary_col])[:150]}...")


def _truncate_text(text: str, max_len: int) -> str:
    """Truncate text with ellipsis."""
    if pd.isna(text):
        return "[No text]"
    text = str(text)
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


def extract_key_terms(df: pd.DataFrame, text_col: str, pred_col: str, truth_col: str) -> None:
    """Extract potential key terms from misclassified samples."""
    
    print("\n" + "=" * 70)
    print("KEY TERM EXTRACTION FROM ERRORS")
    print("=" * 70)
    
    errors = df[df[pred_col] != df[truth_col]]
    
    if text_col not in errors.columns or len(errors) == 0:
        print("No errors to analyze or text column not found.")
        return
    
    # Common clinical terms to look for
    clinical_patterns = [
        "infarkti", "infarct", "stroke", "hemorrha", "bleed", "vuoto",
        "trombo", "thrombo", "periventri", "arterial", "venous", "sinus",
        "MCA", "ACA", "PCA", "laskimo", "valtimo", "iskemia", "ischemi"
    ]
    
    print("\nTerms found in misclassified texts:")
    term_counts = Counter()
    
    for _, row in errors.iterrows():
        text = str(row[text_col]).lower()
        for pattern in clinical_patterns:
            if pattern.lower() in text:
                term_counts[pattern] += 1
    
    for term, count in term_counts.most_common(15):
        print(f"  '{term}': {count} occurrences in error samples")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Error Analysis Tool for Clinical Extraction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          python tools/error_analysis.py --input results.csv --entity seizure --type binary
          python tools/error_analysis.py --input results.csv --entity infarct_type --type categorical --focus-rare
          python tools/error_analysis.py --input results.csv --entity apgar_1 --type numeric
          python tools/error_analysis.py --input results.csv --entity menopause_symptom --type binary_with_severity
          
        Note: Ground truth column should be named '{entity}_true' or similar.
        """)
    )
    
    parser.add_argument("--input", "-i", required=True, help="Input CSV file with predictions and ground truth")
    parser.add_argument("--entity", "-e", required=True, help="Entity name to analyze")
    parser.add_argument("--type", "-t", required=True, choices=["binary", "numeric", "categorical", "binary_with_severity"],
                        help="Entity type")
    parser.add_argument("--focus-rare", "-r", action="store_true", 
                        help="Focus analysis on rare classes (categorical only)")
    parser.add_argument("--rare-threshold", type=int, default=10,
                        help="Threshold for considering a class rare (default: 10)")
    parser.add_argument("--samples", "-s", type=int, default=3,
                        help="Number of sample texts to show per error type (default: 3)")
    parser.add_argument("--categories", "-c", type=str, default=None,
                        help="Category labels as 'code:label,code:label' (e.g., '1:AIS,2:HS,3:CSVT,4:PVI')")
    parser.add_argument("--severity-categories", type=str, default="1:mild,2:severe",
                        help="Severity labels for binary_with_severity (default: 1:mild,2:severe)")
    parser.add_argument("--truth-col", type=str, default=None,
                        help="Override ground truth column name")
    parser.add_argument("--extract-terms", action="store_true",
                        help="Extract key terms from error samples")
    parser.add_argument("--output-log", "-o", type=str, default=None,
                        help="Output log file path for full error texts (e.g., 'errors.log' or 'output/errors.txt')")
    
    args = parser.parse_args()
    
    # Load data
    df = load_data(args.input)
    
    # Get columns
    pred_col, truth_col, summary_col, text_col, pred_sev_col, truth_sev_col = get_columns(
        df, args.entity
    )
    
    # Override truth column if specified
    if args.truth_col:
        truth_col = args.truth_col
    
    # Validate columns exist
    if pred_col not in df.columns:
        print(f"ERROR: Prediction column '{pred_col}' not found in data.")
        print(f"Available columns: {list(df.columns)}")
        return
    
    if not truth_col or truth_col not in df.columns:
        print(f"ERROR: Ground truth column not found. Tried: {truth_col}")
        print(f"Please add a column like '{args.entity}_true' with ground truth labels.")
        print(f"Or specify with --truth-col")
        print(f"Available columns: {list(df.columns)}")
        return
    
    print(f"\nUsing columns:")
    print(f"  Predictions: {pred_col}")
    print(f"  Ground truth: {truth_col}")
    if pred_sev_col:
        print(f"  Severity (pred): {pred_sev_col}")
    if truth_sev_col:
        print(f"  Severity (truth): {truth_sev_col}")
    print(f"  Summary: {summary_col}")
    print(f"  Text: {text_col}")
    
    # Parse categories if provided
    categories = None
    if args.categories:
        categories = {}
        for pair in args.categories.split(","):
            code, label = pair.split(":")
            categories[int(code)] = label

    # Parse severity categories for binary_with_severity
    severity_categories = None
    if args.type == "binary_with_severity" and args.severity_categories:
        severity_categories = {}
        for pair in args.severity_categories.split(","):
            code, label = pair.split(":")
            severity_categories[int(code)] = label
    
    # Create logger if output log requested
    logger = None
    if args.output_log:
        logger = ErrorLogger(args.output_log, args.entity, args.type)
        print(f"\nLogging full error texts to: {args.output_log}")
    
    # Run analysis
    try:
        if args.type == "binary":
            analyze_binary(df, pred_col, truth_col, summary_col, text_col, args.samples, logger)
        elif args.type == "numeric":
            analyze_numeric(df, pred_col, truth_col, summary_col, text_col, args.samples, logger)
        elif args.type == "categorical":
            analyze_categorical(
                df, pred_col, truth_col, summary_col, text_col,
                categories=categories,
                focus_rare=args.focus_rare,
                rare_threshold=args.rare_threshold,
                show_samples=args.samples,
                logger=logger
            )
        elif args.type == "binary_with_severity":
            analyze_binary_with_severity(
                df, pred_col, truth_col, pred_sev_col, truth_sev_col,
                summary_col, text_col,
                severity_categories=severity_categories,
                show_samples=args.samples,
                logger=logger,
            )
        
        # Extract key terms if requested
        if args.extract_terms:
            extract_key_terms(df, text_col, pred_col, truth_col)
    finally:
        # Always close logger
        if logger:
            logger.close()
    
    print("\n" + "=" * 70)
    print("Analysis complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
