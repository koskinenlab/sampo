#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Prepare Training Data for Fine-Tuning

Converts annotated CSV data from the validation tool into training format
suitable for fine-tuning with QLoRA/LoRA. Use a separate training environment.

Supports:
- Binary classification (0/1)
- Numeric extraction
- Categorical classification
- Binary with severity (0/1 + mild/severe when present)

Usage:
    python prepare_training_data.py --input annotated.csv --entity infarct_type --output training_data.jsonl
    python prepare_training_data.py --input annotated.csv --entity seizure --output training_data.jsonl --test-split 0.2
    python prepare_training_data.py --input annotated.csv --entity menopause_symptom --test-split 0.2  # binary_with_severity

Author: SAMPO Pipeline
"""

import argparse
import json
import os
import random
import sys
import textwrap
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
import numpy as np

# Add parent directory to path to import config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from config import ENTITY_DEFINITIONS
except ImportError:
    print("Warning: Could not import ENTITY_DEFINITIONS from config.py")
    ENTITY_DEFINITIONS = {}


# =============================================================================
# INSTRUCTION TEMPLATES
# =============================================================================

BINARY_INSTRUCTION = """Analyze the clinical text and determine if {entity_description} is present.

Answer with exactly one of:
- 1 (present)
- 0 (absent)

Output only the number, nothing else."""

NUMERIC_INSTRUCTION = """Analyze the clinical text and extract the {entity_name} value.

{entity_description}

Output only the numeric value, nothing else. If the value cannot be determined, output "null"."""

CATEGORICAL_INSTRUCTION = """Analyze the clinical text and classify the {entity_name}.

{entity_description}

Valid categories:
{categories_list}

Output only the category number, nothing else."""

BINARY_WITH_SEVERITY_INSTRUCTION = """Analyze the clinical text for {entity_description}.

Step 1: Determine if the symptom/condition is present (0=absent, 1=present).
Step 2: If present, classify severity from text context.

Severity categories:
{severity_categories}

{severity_guidance}

Output format:
- If absent: 0
- If present mild: 1|mild
- If present severe: 1|severe

Output only the value as specified, nothing else."""


# =============================================================================
# DATA PREPARATION FUNCTIONS
# =============================================================================

def load_annotated_data(filepath: str) -> pd.DataFrame:
    """Load annotated CSV data."""
    print(f"Loading data from: {filepath}")
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} records")
    return df


def get_entity_info(entity_name: str) -> Dict:
    """Get entity definition from config."""
    if entity_name not in ENTITY_DEFINITIONS:
        print(f"Warning: Entity '{entity_name}' not found in config.py")
        return {"type": "unknown", "description": entity_name}
    return ENTITY_DEFINITIONS[entity_name]


# Summary text that would fail pipeline validation - do not use as training target
PLACEHOLDER_PATTERNS = [
    "<reason>", "<supporting_summary>", "...", "<summary>",
    "Brief explanation", "THE_NUMBER", "CATEGORY_CODE",
    "Where/how the value", "Evidence supporting", "explanation of"
]


def _is_placeholder_summary(s: str) -> bool:
    """Return True if summary would fail pipeline validation (placeholder text)."""
    if not s or not isinstance(s, str) or len(str(s).strip()) < 5:
        return True
    lower = str(s).strip().lower()
    return any(p.lower() in lower for p in PLACEHOLDER_PATTERNS)


def find_columns(df: pd.DataFrame, entity_name: str) -> Tuple[str, str, str, Optional[str], Optional[str]]:
    """Find the relevant columns for an entity. Returns (text_col, pred_col, gt_col, severity_gt_col or None, summary_col or None)."""
    # Find text column
    text_candidates = ["text", "clinical_text", "note", "record"]
    text_col = None
    for col in text_candidates:
        if col in df.columns:
            text_col = col
            break
    
    if text_col is None:
        raise ValueError(f"No text column found. Tried: {text_candidates}")
    
    # Find prediction column (for reference, not used in training)
    pred_col = f"{entity_name}_value"
    
    # Find ground truth column
    gt_candidates = [
        f"{entity_name}_ground_truth",
        f"{entity_name}_true",
        f"{entity_name}_truth",
        f"{entity_name}_gt",
        f"{entity_name}_annotated",
    ]
    
    gt_col = None
    for col in gt_candidates:
        if col in df.columns:
            gt_col = col
            break
    
    if gt_col is None:
        raise ValueError(f"No ground truth column found for '{entity_name}'. Tried: {gt_candidates}")
    
    # For binary_with_severity, find severity ground truth
    severity_gt_col = None
    sev_candidates = [
        f"{entity_name}_severity_ground_truth",
        f"{entity_name}_severity_true",
        f"{entity_name}_severity_gt",
    ]
    for col in sev_candidates:
        if col in df.columns:
            severity_gt_col = col
            break
    
    # Summary column (base model output that passed validation) - optional
    summary_col = f"{entity_name}_summary" if f"{entity_name}_summary" in df.columns else None
    
    return text_col, pred_col, gt_col, severity_gt_col, summary_col


def build_instruction(entity_name: str, entity_def: Dict) -> str:
    """Build the instruction string for an entity."""
    entity_type = entity_def.get("type", "binary")
    description = entity_def.get("description", entity_name)
    
    if entity_type == "binary":
        instruction = BINARY_INSTRUCTION.format(
            entity_description=description
        )
    elif entity_type == "numeric":
        instruction = NUMERIC_INSTRUCTION.format(
            entity_name=entity_name,
            entity_description=description
        )
    elif entity_type == "categorical":
        categories = entity_def.get("categories", {})
        categories_list = "\n".join([f"  {code} = {label}" for code, label in categories.items()])
        instruction = CATEGORICAL_INSTRUCTION.format(
            entity_name=entity_name,
            entity_description=description,
            categories_list=categories_list
        )
    elif entity_type == "binary_with_severity":
        severity_cats = entity_def.get("severity_categories", {1: "mild", 2: "severe"})
        severity_categories_list = "\n".join([f"  {code} = {label}" for code, label in severity_cats.items()])
        severity_guidance = entity_def.get("severity_guidance", "Classify based on text context.")
        instruction = BINARY_WITH_SEVERITY_INSTRUCTION.format(
            entity_description=description,
            severity_categories=severity_categories_list,
            severity_guidance=severity_guidance
        )
    else:
        instruction = f"Analyze the clinical text for {entity_name}.\n\n{description}"
    
    return instruction


def format_output(
    value, entity_def: Dict, output_format: str = "minimal",
    severity: Optional[Union[int, float]] = None,
    summary: Optional[str] = None
) -> str:
    """Format the output value based on entity type and format preference."""
    entity_type = entity_def.get("type", "binary")
    categories = entity_def.get("categories", {})
    severity_categories = entity_def.get("severity_categories", {})
    
    # Handle null/NaN
    if pd.isna(value):
        return "null"
    
    if output_format == "minimal":
        # For binary_with_severity: "0", "1|mild", "1|severe"
        if entity_type == "binary_with_severity":
            if int(value) == 0:
                return "0"
            if pd.isna(severity):
                return "null"  # Need severity when present
            sev_label = severity_categories.get(int(severity), str(int(severity)))
            return f"1|{sev_label}"
        # Just the value
        if entity_type in ["binary", "categorical"]:
            return str(int(value))
        elif entity_type == "numeric":
            # Keep as number, remove trailing zeros
            if float(value) == int(value):
                return str(int(value))
            return str(float(value))
        return str(value)
    
    elif output_format == "labeled":
        if entity_type == "binary_with_severity":
            if int(value) == 0:
                return "0 (absent)"
            sev_label = severity_categories.get(int(severity), str(int(severity))) if severity is not None else "?"
            return f"1 (present, {sev_label})"
        # Value with label
        if entity_type == "binary":
            return "1 (present)" if int(value) == 1 else "0 (absent)"
        elif entity_type == "categorical":
            code = int(value)
            label = categories.get(code, str(code))
            return f"{code} ({label})"
        elif entity_type == "numeric":
            if float(value) == int(value):
                return str(int(value))
            return str(float(value))
        return str(value)
    
    elif output_format == "json":
        if entity_type == "binary_with_severity":
            # Use base model summary when valid (passed validation); else fallback
            summary_text = summary if summary and not _is_placeholder_summary(summary) else "Extracted from clinical text."
            out = {"value": int(value), "summary": summary_text}
            if int(value) == 1 and severity is not None:
                out["severity"] = int(severity)
            else:
                out["severity"] = None
            return json.dumps(out)
        # Full JSON format (matching pipeline output)
        if entity_type == "binary":
            summary = "Present in clinical text" if int(value) == 1 else "Not found in clinical text"
            return json.dumps({"value": int(value), "summary": summary})
        elif entity_type == "categorical":
            code = int(value)
            label = categories.get(code, str(code))
            return json.dumps({"value": code, "summary": f"Classified as {label}"})
        elif entity_type == "numeric":
            val = int(value) if float(value) == int(value) else float(value)
            return json.dumps({"value": val, "summary": f"Extracted value: {val}"})
        return json.dumps({"value": value})
    
    return str(value)


def get_distribution_key(output: str, entity_def: Dict, output_format: str) -> str:
    """Extract value/severity key for distribution display (ignores summary for json format)."""
    entity_type = entity_def.get("type", "binary")
    severity_categories = entity_def.get("severity_categories", {1: "mild", 2: "severe"})
    
    if output_format == "json":
        try:
            parsed = json.loads(output)
            val = parsed.get("value")
            if entity_type == "binary_with_severity":
                if val == 0:
                    return "0 (absent)"
                sev = parsed.get("severity")
                if sev is not None:
                    label = severity_categories.get(int(sev), str(sev))
                    return f"1|{label}"
                return "1|?"
            elif entity_type == "binary":
                return "1 (present)" if val == 1 else "0 (absent)"
            elif entity_type == "categorical":
                categories = entity_def.get("categories", {})
                label = categories.get(int(val), str(val))
                return f"{val} ({label})"
            elif entity_type == "numeric":
                return str(val)
            return str(val)
        except (json.JSONDecodeError, TypeError):
            return output
    return output


def prepare_examples(
    df: pd.DataFrame,
    entity_name: str,
    entity_def: Dict,
    text_col: str,
    gt_col: str,
    output_format: str = "minimal",
    max_text_length: int = 8000,
    severity_gt_col: Optional[str] = None,
    summary_col: Optional[str] = None
) -> List[Dict]:
    """Prepare training examples from annotated data."""
    
    instruction = build_instruction(entity_name, entity_def)
    entity_type = entity_def.get("type", "binary")
    examples = []
    skipped = 0
    summary_from_base = 0
    summary_fallback_fpfn = 0
    
    for idx, row in df.iterrows():
        # Skip rows without ground truth
        if pd.isna(row[gt_col]):
            skipped += 1
            continue
        
        # For binary_with_severity, require severity when value=1
        if entity_type == "binary_with_severity":
            if int(row[gt_col]) == 1:
                if severity_gt_col is None or pd.isna(row.get(severity_gt_col, np.nan)):
                    skipped += 1
                    continue
                severity = row[severity_gt_col]
            else:
                severity = None
        else:
            severity = None
        
        # Get and truncate text
        text = str(row[text_col])
        if len(text) > max_text_length:
            text = text[:max_text_length] + "..."
        
        # Use base model summary when available (from annotated CSV) for json format.
        # Fallback to generic text when pred != gt (FP/FN): base model summary would describe
        # the wrong prediction, causing a harmful mismatch with ground truth.
        custom_summary = None
        if summary_col and output_format == "json" and entity_type == "binary_with_severity":
            pred_col = f"{entity_name}_value"
            pred_sev_col = f"{entity_name}_severity"
            gt_val = int(row[gt_col])
            pred_val = None
            if pred_col in row and pd.notna(row.get(pred_col)):
                try:
                    pred_val = int(row[pred_col])
                except (ValueError, TypeError):
                    pass
            pred_matches_gt = (pred_val is not None and pred_val == gt_val)
            if pred_matches_gt and gt_val == 1 and severity_gt_col and pred_sev_col in row:
                pred_sev = row.get(pred_sev_col)
                gt_sev = row.get(severity_gt_col)
                if pd.isna(pred_sev) or pd.isna(gt_sev):
                    pred_matches_gt = False
                else:
                    try:
                        pred_matches_gt = int(pred_sev) == int(gt_sev)
                    except (ValueError, TypeError):
                        pred_matches_gt = False
            if pred_matches_gt:
                raw = row.get(summary_col, "")
                if pd.notna(raw) and raw:
                    cand = str(raw).strip()
                    if not _is_placeholder_summary(cand):
                        custom_summary = cand
                        summary_from_base += 1
            else:
                summary_fallback_fpfn += 1
        
        # Format output
        output = format_output(row[gt_col], entity_def, output_format, severity=severity, summary=custom_summary)
        
        example = {
            "instruction": instruction,
            "input": text,
            "output": output
        }
        
        # Add metadata (not used in training, but useful for debugging)
        if "patient_id" in row:
            example["_patient_id"] = str(row.get("patient_id", ""))
        example["_original_index"] = int(idx)
        
        examples.append(example)
    
    print(f"Prepared {len(examples)} training examples (skipped {skipped} without ground truth)")
    if summary_col and output_format == "json" and entity_def.get("type") == "binary_with_severity":
        print(f"  JSON summaries: {summary_from_base} from base model, {summary_fallback_fpfn} fallback (pred != gt)")
    return examples


def split_data(
    examples: List[Dict],
    test_split: float = 0.2,
    seed: int = 42
) -> Tuple[List[Dict], List[Dict]]:
    """Split data into train and test sets."""
    random.seed(seed)
    shuffled = examples.copy()
    random.shuffle(shuffled)
    
    split_idx = int(len(shuffled) * (1 - test_split))
    train_data = shuffled[:split_idx]
    test_data = shuffled[split_idx:]
    
    print(f"Split: {len(train_data)} train, {len(test_data)} test ({test_split:.0%} test)")
    return train_data, test_data


def save_jsonl(examples: List[Dict], filepath: str, include_metadata: bool = False):
    """Save examples to JSONL format."""
    with open(filepath, 'w', encoding='utf-8') as f:
        for example in examples:
            # Optionally remove metadata fields
            if not include_metadata:
                example = {k: v for k, v in example.items() if not k.startswith('_')}
            f.write(json.dumps(example, ensure_ascii=False) + '\n')
    print(f"Saved {len(examples)} examples to: {filepath}")


def print_sample(examples: List[Dict], n: int = 2):
    """Print sample examples for verification."""
    print("\n" + "=" * 70)
    print("SAMPLE TRAINING EXAMPLES")
    print("=" * 70)
    
    for i, example in enumerate(examples[:n]):
        print(f"\n--- Example {i+1} ---")
        print(f"Instruction: {example['instruction'][:200]}...")
        print(f"Input: {example['input'][:300]}...")
        print(f"Output: {example['output']}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Prepare training data for fine-tuning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          python prepare_training_data.py --input annotated.csv --entity infarct_type
          python prepare_training_data.py --input annotated.csv --entity seizure --test-split 0.2
          python prepare_training_data.py --input annotated.csv --entity apgar_1 --format labeled
          
        Output formats:
          minimal  - Just the value: "2" (default, recommended for fine-tuning)
          labeled  - Value with label: "2 (HS - hemorrhagic stroke)"
          json     - Full JSON: {"value": 2, "summary": "..."}
        """)
    )
    
    parser.add_argument("--input", "-i", required=True,
                        help="Input CSV file with annotations")
    parser.add_argument("--entity", "-e", required=True,
                        help="Entity name to prepare training data for")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output JSONL file (default: {entity}_train.jsonl)")
    parser.add_argument("--test-split", "-t", type=float, default=0.0,
                        help="Fraction for test split (default: 0, no split)")
    parser.add_argument("--format", "-f", choices=["minimal", "labeled", "json"],
                        default="minimal", help="Output format (default: minimal)")
    parser.add_argument("--max-text-length", type=int, default=8000,
                        help="Maximum text length (default: 8000 chars)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for splitting (default: 42)")
    parser.add_argument("--include-metadata", action="store_true",
                        help="Include metadata fields in output")
    parser.add_argument("--show-samples", type=int, default=2,
                        help="Number of samples to display (default: 2)")
    
    args = parser.parse_args()
    
    # Load data
    df = load_annotated_data(args.input)
    
    # Get entity info
    entity_def = get_entity_info(args.entity)
    print(f"\nEntity: {args.entity}")
    print(f"Type: {entity_def.get('type', 'unknown')}")
    
    # Find columns
    try:
        text_col, pred_col, gt_col, severity_gt_col, summary_col = find_columns(df, args.entity)
        print(f"Text column: {text_col}")
        print(f"Ground truth column: {gt_col}")
        if severity_gt_col:
            print(f"Severity ground truth column: {severity_gt_col}")
        if summary_col:
            print(f"Summary column: {summary_col} (base model summaries used for json format)")
    except ValueError as e:
        print(f"ERROR: {e}")
        return
    
    # Prepare examples
    examples = prepare_examples(
        df, args.entity, entity_def,
        text_col, gt_col,
        output_format=args.format,
        max_text_length=args.max_text_length,
        severity_gt_col=severity_gt_col,
        summary_col=summary_col
    )
    
    if len(examples) == 0:
        print("ERROR: No valid examples found. Check that ground truth column has values.")
        return
    
    # Show distribution (by value/severity only, not summary)
    print("\nValue Distribution:")
    from collections import Counter
    dist_keys = [get_distribution_key(ex['output'], entity_def, args.format) for ex in examples]
    for key, count in sorted(Counter(dist_keys).items()):
        print(f"  {key}: {count} ({count/len(dist_keys):.1%})")
    
    # Show samples
    if args.show_samples > 0:
        print_sample(examples, args.show_samples)
    
    # Split data if requested
    if args.test_split > 0:
        train_data, test_data = split_data(examples, args.test_split, args.seed)
        
        # Determine output paths
        if args.output:
            base = args.output.replace('.jsonl', '').replace('.json', '')
            train_path = f"{base}_train.jsonl"
            test_path = f"{base}_test.jsonl"
        else:
            train_path = f"{args.entity}_train.jsonl"
            test_path = f"{args.entity}_test.jsonl"
        
        save_jsonl(train_data, train_path, args.include_metadata)
        save_jsonl(test_data, test_path, args.include_metadata)
    else:
        # Single output file
        output_path = args.output or f"{args.entity}_train.jsonl"
        save_jsonl(examples, output_path, args.include_metadata)
    
    print("\n" + "=" * 70)
    print("Data preparation complete!")
    print("=" * 70)
    print(f"\nNext steps:")
    print(f"  1. Review the generated JSONL file(s)")
    print(f"  2. Run training: python train_lora.py --train-data {args.entity}_train.jsonl")


if __name__ == "__main__":
    main()
