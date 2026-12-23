#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Prompt Optimizer - Uses LLM to analyze errors and suggest prompt improvements

Reads error analysis logs and the current prompt configuration, then uses
the LLM to generate recommendations for improving classification accuracy.

Supports: binary, numeric, categorical, binary_with_severity entity types.

Usage (run from project root):
    python tools/prompt_optimizer.py --error-log errors.log --entity infarct_type
    python tools/prompt_optimizer.py --error-log errors.log --entity menopause_symptom --output recs.txt

Author: Clinical NLP Pipeline
"""

import argparse
import os
import re
import sys
import textwrap
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Import configuration
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    ENTITY_DEFINITIONS,
    MODEL_PATH,
    CUDA_ARCH,
)


# =============================================================================
# PROMPT TEMPLATES FOR OPTIMIZATION
# =============================================================================

# Template for overall prompt improvement
OVERALL_IMPROVEMENT_TEMPLATE = """You are a clinical NLP expert improving classification prompts.

## Task: Suggest improvements to the GENERAL RULES section of this classification prompt.

## Current Prompt:
{current_description}

## Error Summary:
The model made these classification mistakes:
{confusion_summary}

## Instructions:
Write 1-3 sentences that should be ADDED to the general rules to reduce classification errors.
Focus on priority order, decision rules, or commonly confused patterns.

OUTPUT ONLY THE SENTENCES TO ADD. No explanations, no formatting, no bullet points.
Just the text to add to the prompt."""


# Template for category-specific improvement
CATEGORY_IMPROVEMENT_TEMPLATE = """You are a clinical NLP expert.

## Problem:
The model often predicts {predicted_code} ({predicted_label}) when the correct answer is {actual_code} ({actual_label}).

## Current description for {actual_code} ({actual_label}):
{actual_description}

## Example errors (model wrongly classified as {predicted_code}):
{error_cases}

## Task:
Write ONE SENTENCE that should be added to the description of category {actual_code} ({actual_label}) to prevent this confusion.

The sentence should either:
- Add a distinguishing clinical term or pattern
- Add a "do NOT classify as {predicted_code} if..." rule
- Clarify when to choose {actual_code} over {predicted_code}

OUTPUT ONLY ONE SENTENCE. No explanation, no formatting."""


# Template for severity confusion (binary_with_severity)
SEVERITY_IMPROVEMENT_TEMPLATE = """You are a clinical NLP expert improving classification prompts for symptom severity.

## Task: Suggest ONE SENTENCE to add to the SEVERITY GUIDANCE to reduce mild vs severe misclassifications.

## Current severity guidance:
{severity_guidance}

## Problem:
The model often predicts {predicted_label} when the correct answer is {actual_label}.

## Example errors (model wrongly classified severity as {predicted_label}):
{error_cases}

## Instructions:
Write ONE SENTENCE to add to the severity guidance. Focus on distinguishing clinical cues (e.g., frequency, impact, treatment need) that indicate {actual_label} vs {predicted_label}.

OUTPUT ONLY ONE SENTENCE. No explanation, no formatting."""


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def setup_environment():
    """Set up CUDA environment - matching main pipeline settings."""
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    os.environ['FLASH_ATTENTION_CUDA_ARCHS'] = CUDA_ARCH
    os.environ['TORCH_CUDA_ARCH_LIST'] = CUDA_ARCH if '.' in CUDA_ARCH else CUDA_ARCH[:-1] + '.' + CUDA_ARCH[-1]
    
    print(f"PYTORCH_CUDA_ALLOC_CONF: {os.environ['PYTORCH_CUDA_ALLOC_CONF']}")
    print(f"CUDA architecture: {CUDA_ARCH}")


def load_model_and_tokenizer(model_path: str):
    """Load the LLM model and tokenizer."""
    print(f"Loading model from {model_path}...")
    
    # Check GPU availability
    use_gpu = torch.cuda.is_available()
    device = torch.device("cuda" if use_gpu else "cpu")
    print(f"Using device: {device}")
    if use_gpu:
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",  # Auto-detect dtype (bfloat16 or float16)
        device_map="auto",
        local_files_only=True,
        attn_implementation="eager"
    )
    
    print(f"Model loaded. Device: {next(model.parameters()).device}")
    return model, tokenizer


def parse_error_log(log_path: str) -> Dict:
    """Parse the error log file to extract error cases."""
    
    if not os.path.exists(log_path):
        raise FileNotFoundError(f"Error log not found: {log_path}")
    
    with open(log_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Extract metadata
    entity_match = re.search(r'ERROR ANALYSIS LOG - (\w+)', content)
    entity_name = entity_match.group(1) if entity_match else "unknown"
    
    # Parse error sections
    errors = []
    
    # Pattern for categorical errors: CONFUSION: Predicted X → Actual Y
    confusion_pattern = r'CONFUSION: Predicted (\d+) \(([^)]+)\) → Actual (\d+) \(([^)]+)\) - (\d+) cases'
    confusion_matches = re.findall(confusion_pattern, content)
    
    # Parse individual cases
    case_pattern = r'CASE #(\d+)\nError Type: ([^\n]+)\nPredicted: ([^\n]+)\nActual: ([^\n]+)\n(?:.*?\n)?Model Summary:\n(.*?)\nFull Clinical Text:\n-+\n(.*?)\n-+'
    case_matches = re.findall(case_pattern, content, re.DOTALL)
    
    for match in case_matches:
        case_num, error_type, predicted, actual, summary, text = match
        errors.append({
            'case_num': int(case_num),
            'error_type': error_type.strip(),
            'predicted': predicted.strip(),
            'actual': actual.strip(),
            'summary': summary.strip()[:500],  # Limit summary length
            'text': text.strip()[:1000],  # Limit text length
        })
    
    # Group errors by confusion pair
    confusion_groups = {}
    for error in errors:
        key = (error['actual'], error['predicted'])
        if key not in confusion_groups:
            confusion_groups[key] = []
        confusion_groups[key].append(error)
    
    return {
        'entity_name': entity_name,
        'total_errors': len(errors),
        'errors': errors,
        'confusion_groups': confusion_groups,
        'confusion_summary': confusion_matches,
    }


def format_error_cases(errors: List[Dict], max_cases: int = 5) -> str:
    """Format error cases for the prompt."""
    formatted = []
    
    for i, error in enumerate(errors[:max_cases]):
        formatted.append(f"""
--- Case {i+1} ---
Predicted: {error['predicted']}
Actual: {error['actual']}
Model's Summary: {error['summary'][:300]}...
Clinical Text Snippet: {error['text'][:400]}...
""")
    
    if len(errors) > max_cases:
        formatted.append(f"\n... and {len(errors) - max_cases} more similar cases")
    
    return "\n".join(formatted)


def extract_category_description(full_description: str, category_code: int, category_label: str) -> str:
    """Extract the description section for a specific category from the full prompt."""
    # Look for patterns like "1 = AIS" or "2 = HS" followed by description text
    short_label = category_label.split('(')[0].strip()
    
    # Try to find the section for this category
    patterns = [
        rf'{category_code}\s*=\s*{re.escape(short_label)}[^0-9]*?(?=\d\s*=|$)',
        rf'{category_code}\s*[=:]\s*[^0-9]*?(?=\d\s*[=:]|$)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, full_description, re.IGNORECASE | re.DOTALL)
        if match and len(match.group(0).strip()) > 20:
            return match.group(0).strip()[:500]
    
    return f"{category_code} = {category_label}"


def generate_with_llm(model, tokenizer, prompt: str, max_new_tokens: int = 200) -> str:
    """Generate text from LLM with a simple prompt."""
    try:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4000).to(model.device)
        
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id
        )
        
        decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the generated part (after the prompt)
        if len(decoded) > len(prompt):
            response = decoded[len(prompt):].strip()
        else:
            # Fallback: try to find where generation starts
            response = decoded[-max_new_tokens*4:].strip()
        
        # Clean up: remove incomplete sentences at the end
        if response and not response.endswith(('.', '!', '?', '"', "'")):
            last_period = response.rfind('.')
            if last_period > 10:
                response = response[:last_period + 1]
        
        # Remove any leading/trailing quotes or formatting
        response = response.strip('"\'').strip()
        
        return response
        
    except Exception as e:
        return f"[Error: {e}]"


def generate_overall_improvement(
    model,
    tokenizer,
    parsed_errors: Dict,
    entity_def: dict,
    entity_type: str = "categorical",
) -> str:
    """Generate overall prompt improvement suggestions."""
    confusion_lines = []
    for (actual, predicted), errors in parsed_errors["confusion_groups"].items():
        confusion_lines.append(f"- {len(errors)} cases: Should be {actual} but predicted as {predicted}")
    confusion_summary = "\n".join(confusion_lines)

    desc = entity_def.get("description", "")[:2000]
    if entity_type == "binary_with_severity" and entity_def.get("severity_guidance"):
        desc = desc + "\n\nSeverity guidance:\n" + str(entity_def.get("severity_guidance", ""))[:800]
    elif entity_type == "binary":
        pass  # description only

    prompt = OVERALL_IMPROVEMENT_TEMPLATE.format(
        current_description=desc,
        confusion_summary=confusion_summary,
    )
    
    print("Generating overall improvement suggestions...")
    return generate_with_llm(model, tokenizer, prompt, max_new_tokens=300)


def generate_category_improvement(
    model,
    tokenizer,
    actual_code: int,
    actual_label: str,
    predicted_code: int,
    predicted_label: str,
    errors: List[Dict],
    entity_def: dict
) -> str:
    """Generate a single sentence to add for a specific confusion pair."""
    
    # Get description for the actual category
    actual_description = extract_category_description(
        entity_def.get('description', ''),
        actual_code,
        actual_label
    )
    
    # Format error cases
    error_cases = format_error_cases(errors, max_cases=3)
    
    prompt = CATEGORY_IMPROVEMENT_TEMPLATE.format(
        actual_code=actual_code,
        actual_label=actual_label,
        predicted_code=predicted_code,
        predicted_label=predicted_label,
        actual_description=actual_description,
        error_cases=error_cases
    )
    
    print(f"  Generating improvement for: {actual_code} ({actual_label}) confused with {predicted_code}...")
    return generate_with_llm(model, tokenizer, prompt, max_new_tokens=150)


def generate_severity_improvement(
    model,
    tokenizer,
    actual_code: int,
    actual_label: str,
    predicted_code: int,
    predicted_label: str,
    errors: List[Dict],
    entity_def: dict,
) -> str:
    """Generate a sentence to add to severity guidance for mild vs severe confusion."""
    severity_guidance = entity_def.get("severity_guidance", "")[:1500]
    error_cases = format_error_cases(errors, max_cases=3)

    prompt = SEVERITY_IMPROVEMENT_TEMPLATE.format(
        severity_guidance=severity_guidance,
        predicted_label=predicted_label,
        actual_label=actual_label,
        error_cases=error_cases,
    )

    print(f"  Generating severity improvement: {predicted_label} → {actual_label} ({len(errors)} cases)...")
    return generate_with_llm(model, tokenizer, prompt, max_new_tokens=150)


def _is_severity_confusion(actual_str: str, predicted_str: str, severity_codes: List[int]) -> bool:
    """Check if this confusion pair is a severity-level mix-up (e.g. 1 mild vs 2 severe)."""
    actual_code, _ = parse_category_code(actual_str)
    predicted_code, _ = parse_category_code(predicted_str)
    return actual_code in severity_codes and predicted_code in severity_codes


# =============================================================================
# MAIN
# =============================================================================

def parse_category_code(category_str: str) -> Tuple[int, str]:
    """Parse category string like '2 (HS)' into (2, 'HS')."""
    match = re.match(r'(\d+)\s*\(?([^)]*)\)?', category_str.strip())
    if match:
        code = int(match.group(1))
        label = match.group(2).strip() if match.group(2) else str(code)
        return code, label
    return 0, category_str


def main():
    parser = argparse.ArgumentParser(
        description="Generate improved prompt based on error analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          python tools/prompt_optimizer.py --error-log errors_infarct.log --entity infarct_type
          python tools/prompt_optimizer.py --error-log errors.log --entity menopause_symptom --output recs.txt
        """)
    )
    
    parser.add_argument("--error-log", "-e", required=True,
                        help="Path to the error log file from tools/error_analysis.py")
    parser.add_argument("--entity", required=True,
                        help="Entity name (must match config.py)")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output file for new prompt (default: print to console)")
    parser.add_argument("--model-path", type=str, default=None,
                        help="Override model path from config")
    
    args = parser.parse_args()
    
    # Validate entity
    if args.entity not in ENTITY_DEFINITIONS:
        print(f"ERROR: Entity '{args.entity}' not found in config.py")
        print(f"Available entities: {list(ENTITY_DEFINITIONS.keys())}")
        return
    
    entity_def = ENTITY_DEFINITIONS[args.entity]
    entity_type = entity_def.get("type", "categorical")
    categories = entity_def.get("categories", {})
    severity_categories = entity_def.get("severity_categories", {})

    # Setup
    setup_environment()
    
    # Parse error log
    print(f"Parsing error log: {args.error_log}")
    try:
        parsed_errors = parse_error_log(args.error_log)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return
    
    print(f"Found {parsed_errors['total_errors']} error cases")
    
    if parsed_errors['total_errors'] == 0:
        print("No errors to analyze. Current prompt may already be optimal.")
        return
    
    # Show confusion summary
    print("\nConfusion Summary:")
    for actual, predicted in parsed_errors['confusion_groups'].keys():
        count = len(parsed_errors['confusion_groups'][(actual, predicted)])
        print(f"  {actual} → {predicted}: {count} cases")
    
    # Load model
    model_path = args.model_path or MODEL_PATH
    model, tokenizer = load_model_and_tokenizer(model_path)
    
    # =========================================================================
    # STEP 1: Generate overall improvement
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 1: Overall Prompt Improvement")
    print("=" * 60)
    
    overall_improvement = generate_overall_improvement(
        model, tokenizer, parsed_errors, entity_def, entity_type
    )
    
    # =========================================================================
    # STEP 2: Generate specific improvements (category or severity)
    # =========================================================================
    category_improvements = {}
    severity_improvements = []

    if entity_type == "categorical":
        print("\n" + "=" * 60)
        print("STEP 2: Category-Specific Improvements")
        print("=" * 60)

        sorted_confusions = sorted(
            parsed_errors["confusion_groups"].items(),
            key=lambda x: len(x[1]),
            reverse=True,
        )

        for (actual_str, predicted_str), errors in sorted_confusions:
            if len(errors) < 1:
                continue

            actual_code, _ = parse_category_code(actual_str)
            predicted_code, _ = parse_category_code(predicted_str)
            actual_label = categories.get(actual_code, str(actual_code))
            predicted_label = categories.get(predicted_code, str(predicted_code))

            improvement = generate_category_improvement(
                model, tokenizer,
                actual_code, actual_label,
                predicted_code, predicted_label,
                errors, entity_def,
            )

            if actual_code not in category_improvements:
                category_improvements[actual_code] = []
            category_improvements[actual_code].append({
                "confused_with": predicted_code,
                "confused_with_label": predicted_label,
                "count": len(errors),
                "sentence": improvement,
            })

    elif entity_type == "binary_with_severity":
        print("\n" + "=" * 60)
        print("STEP 2: Severity-Specific Improvements")
        print("=" * 60)

        severity_codes = list(severity_categories.keys()) if severity_categories else [1, 2]
        sorted_confusions = sorted(
            parsed_errors["confusion_groups"].items(),
            key=lambda x: len(x[1]),
            reverse=True,
        )

        for (actual_str, predicted_str), errors in sorted_confusions:
            if len(errors) < 1:
                continue
            if not _is_severity_confusion(actual_str, predicted_str, severity_codes):
                continue

            actual_code, _ = parse_category_code(actual_str)
            predicted_code, _ = parse_category_code(predicted_str)
            actual_label = severity_categories.get(actual_code, str(actual_code))
            predicted_label = severity_categories.get(predicted_code, str(predicted_code))

            improvement = generate_severity_improvement(
                model, tokenizer,
                actual_code, actual_label,
                predicted_code, predicted_label,
                errors, entity_def,
            )
            severity_improvements.append({
                "actual_label": actual_label,
                "predicted_label": predicted_label,
                "count": len(errors),
                "sentence": improvement,
            })

    elif entity_type in ("binary", "numeric"):
        print("\n" + "=" * 60)
        print("STEP 2: Skipped (no category/severity structure)")
        print("=" * 60)
    
    # =========================================================================
    # FORMAT OUTPUT
    # =========================================================================
    output_lines = []
    output_lines.append("=" * 70)
    output_lines.append(f"PROMPT IMPROVEMENTS FOR: {args.entity}")
    output_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    output_lines.append(f"Based on: {parsed_errors['total_errors']} error cases")
    output_lines.append("=" * 70)
    
    output_lines.append("\n")
    output_lines.append("-" * 70)
    output_lines.append("OVERALL IMPROVEMENT (add to general rules section):")
    output_lines.append("-" * 70)
    output_lines.append(overall_improvement)
    
    if entity_type == "categorical" and category_improvements:
        output_lines.append("\n")
        output_lines.append("-" * 70)
        output_lines.append("CATEGORY-SPECIFIC IMPROVEMENTS:")
        output_lines.append("-" * 70)

        for cat_code in sorted(category_improvements.keys()):
            cat_label = categories.get(cat_code, str(cat_code))
            output_lines.append(f"\n### Category {cat_code} = {cat_label}")
            output_lines.append(f"    Add these sentences to the description for category {cat_code}:\n")

            for imp in category_improvements[cat_code]:
                output_lines.append(f"    [To reduce confusion with {imp['confused_with']} ({imp['confused_with_label']}), {imp['count']} cases]")
                output_lines.append(f"    >> {imp['sentence']}")
                output_lines.append("")

    elif entity_type == "binary_with_severity" and severity_improvements:
        output_lines.append("\n")
        output_lines.append("-" * 70)
        output_lines.append("SEVERITY-SPECIFIC IMPROVEMENTS (add to severity_guidance):")
        output_lines.append("-" * 70)

        for imp in severity_improvements:
            output_lines.append(f"\n### Predicted {imp['predicted_label']} when actual was {imp['actual_label']} ({imp['count']} cases)")
            output_lines.append(f"    >> {imp['sentence']}")
            output_lines.append("")

    elif entity_type in ("binary", "numeric"):
        output_lines.append("\n")
        output_lines.append("-" * 70)
        output_lines.append("No category structure - see overall improvement above.")
        output_lines.append("-" * 70)
    
    output_lines.append("\n" + "=" * 70)
    output_lines.append("END OF RECOMMENDATIONS")
    output_lines.append("=" * 70)
    
    output_text = "\n".join(output_lines)
    
    # Output results
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(output_text)
        print(f"\nRecommendations saved to: {args.output}")
    else:
        print("\n" + output_text)
    
    print("\nDone!")


if __name__ == "__main__":
    main()
