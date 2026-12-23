#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Clinical Extraction Pipeline (SAMPO)
Model: gpt-oss-20b (exclusive)

Supports:
- Binary classification (0/1)
- Numeric extraction (e.g., Apgar scores)
- Categorical classification (e.g., stroke types)
- Binary with severity (0/1 + mild/severe when present)

Original software: Juha E. A. Knuuttila; clinical validation: Jussi V Leinonen.
See CITATION.cff for the manuscript authors and affiliations.
"""

import argparse
import os
import sys
import gc
import re
import json
import math
import logging
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Literal, List, Tuple, Optional, Union, Any, Dict

import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pydantic import BaseModel, ValidationError, field_validator
from inference_checks import encode_batch, require_gpu_model

# Import configuration
from config import (
    ENTITIES,
    ENTITY_DEFINITIONS,
    BATCH_SIZE,
    BATCH_SIZE_BY_STRATUM,
    SAVE_PER_STRATUM,
    MAX_NEW_TOKENS,
    MAX_RETRIES,
    MAX_FAILED_IN_ROW,
    TEMPERATURE_START,
    TEMPERATURE_END,
    TEMPERATURE_INCREMENT,
    CUDA_ARCH,
    MODEL_PATH,
    INPUT_CSV_PATH,
    OUTPUT_DIR,
    CSV_COLUMNS,
    AUTO_CORRECT_DISCORDANCE,
    VERIFICATION_BATCH_SIZE,
    ENTITY_LORA_ADAPTERS,
    RETRY_TEMPERATURE_ESCALATION,
)

# Summary text that indicates LLM copied the prompt template - reject in validation and repair
PLACEHOLDER_PATTERNS = [
    "<reason>", "<supporting_summary>", "<summary>",
    "Brief explanation", "THE_NUMBER", "CATEGORY_CODE",
    "Where/how the value", "Evidence supporting", "explanation of",
    "Cite evidence from the record", "Cite location in the record",
    "Explanation why it cannot be determined",
]


def _summary_contains_placeholder(summary: str) -> bool:
    """Return True if summary contains template/placeholder text that should be rejected."""
    if not summary or not isinstance(summary, str):
        return False
    lower = str(summary).strip().lower()
    return any(p.lower() in lower for p in PLACEHOLDER_PATTERNS)


# =============================================================================
# PROMPT TEMPLATES
# Templates with {null_option} placeholder - filled based on allow_null setting
# =============================================================================

PROMPT_TEMPLATE_BINARY = """
You are a clinical assistant analyzing medical records.

Task: Determine whether "{entity}" is present in the clinical record below.

Criteria for "{entity}":
{description}

Instructions:
- Base your answer ONLY on information explicitly stated in the record
- Do not make predictions or assumptions
{null_instruction}
Response format (JSON only, no other text):
- If PRESENT: {{"value": 1, "summary": "Cite evidence from the record"}}
- If ABSENT: {{"value": 0, "summary": "Cite evidence from the record"}}{null_option}

Clinical record:
{statement}
"""

PROMPT_TEMPLATE_NUMERIC = """
You are a clinical assistant analyzing medical records.

Task: Extract the numeric value for "{entity}" from the clinical record below.

Criteria for "{entity}":
{description}

Instructions:
- Extract ONLY explicitly stated values
- Do not calculate or infer values
{null_instruction}
Response format (JSON only, no other text):
- If FOUND: {{"value": THE_NUMBER, "summary": "Cite location in the record"}}{null_option}

Clinical record:
{statement}
"""

PROMPT_TEMPLATE_CATEGORICAL = """
You are a clinical assistant analyzing medical records.

Task: Classify "{entity}" into one of the categories below.

Criteria for "{entity}":
{description}

Categories:
{categories}

Instructions:
- Classify based ONLY on explicit evidence in the record
- Do not make predictions or assumptions
{null_instruction}
Response format (JSON only, no other text):
- If classifiable: {{"value": CATEGORY_CODE, "summary": "Cite evidence from the record"}}{null_option}

Valid category codes: {valid_codes}

Clinical record:
{statement}
"""

PROMPT_TEMPLATE_BINARY_WITH_SEVERITY = """
You are a clinical assistant analyzing medical records.

Task: Determine whether "{entity}" is present and, if present, classify its severity.

Step 1 - Presence: Is "{entity}" present in the clinical record?
Step 2 - Severity (only if present): Based on text context, is the symptom mild or severe?

Criteria for "{entity}":
{description}

Severity guidance (apply only when symptom is present):
{severity_guidance}

Severity categories:
{severity_categories}

Instructions:
- Base your answer ONLY on information explicitly stated in the record
- Do not make predictions or assumptions
- If ABSENT: set value=0, severity=null
- If PRESENT: set value=1, severity=1 (mild) or 2 (severe) based on context
{null_instruction}

Response format (JSON only, no other text):
- If ABSENT: {{"value": 0, "severity": null, "summary": "Cite evidence from the record"}}
- If PRESENT (mild): {{"value": 1, "severity": 1, "summary": "Cite evidence from the record with severity rationale"}}
- If PRESENT (severe): {{"value": 1, "severity": 2, "summary": "Cite evidence from the record with severity rationale"}}{null_option}

Clinical record:
{statement}
"""


# =============================================================================
# PYDANTIC MODELS FOR RESPONSE VALIDATION
# =============================================================================

class BinaryResponse(BaseModel):
    """Schema for binary (0/1) responses."""
    value: Optional[Literal[0, 1]]
    summary: str


class NumericResponse(BaseModel):
    """Schema for numeric responses."""
    value: Optional[float]
    summary: str
    
    @field_validator('value', mode='before')
    @classmethod
    def convert_to_float(cls, v):
        if v is None:
            return None
        try:
            return float(v)
        except (ValueError, TypeError):
            return None


class CategoricalResponse(BaseModel):
    """Schema for categorical responses."""
    value: Optional[int]
    summary: str


class BinaryWithSeverityResponse(BaseModel):
    """Schema for binary presence + severity (when present) responses."""
    value: Optional[Literal[0, 1]]
    severity: Optional[Literal[1, 2]]
    summary: str


def get_response_validator(entity_type: str, valid_categories: List[int] = None):
    """Get appropriate response validator based on entity type."""
    if entity_type == "binary":
        return BinaryResponse
    elif entity_type == "numeric":
        return NumericResponse
    elif entity_type == "categorical":
        return CategoricalResponse
    elif entity_type == "binary_with_severity":
        return BinaryWithSeverityResponse
    else:
        raise ValueError(f"Unknown entity type: {entity_type}")


# =============================================================================
# ENVIRONMENT SETUP
# =============================================================================

def setup_environment():
    """Configure CUDA environment variables."""
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    os.environ['FLASH_ATTENTION_CUDA_ARCHS'] = CUDA_ARCH
    os.environ['TORCH_CUDA_ARCH_LIST'] = CUDA_ARCH if '.' in CUDA_ARCH else CUDA_ARCH[:-1] + '.' + CUDA_ARCH[-1]
    
    print(f"PYTORCH_CUDA_ALLOC_CONF: {os.environ['PYTORCH_CUDA_ALLOC_CONF']}")
    print(f"CUDA architecture: {CUDA_ARCH}")


def get_model_path() -> str:
    """
    Get the model path for gpt-oss-20b.
    
    Uses MODEL_PATH from config.py. Supports both relative and absolute paths.
    Default: ./model (relative to script directory)
    """
    # Use MODEL_PATH from config
    model_path = MODEL_PATH
    
    # Convert relative path to absolute if needed
    if not os.path.isabs(model_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, model_path)
    
    # Verify path exists
    if not os.path.exists(model_path):
        print(f"Warning: Model path does not exist: {model_path}")
        print(f"Please place gpt-oss-20b model files in: {model_path}")
        print(f"Or update MODEL_PATH in config.py")
    
    return model_path


# =============================================================================
# MODEL LOADING
# =============================================================================

def get_base_model(model):
    """Unload any LoRA adapter and return the base model."""
    try:
        from peft import PeftModel
        if isinstance(model, PeftModel):
            return model.unload()
    except ImportError:
        pass
    return model


def load_adapter_for_entity(model, entity_name: str):
    """
    Ensure model has the correct LoRA adapter for this entity.
    Unloads any existing adapter, then loads the entity's adapter if configured.
    Returns the model (base or with adapter).
    """
    adapter_path = ENTITY_LORA_ADAPTERS.get(entity_name)
    if adapter_path is None:
        return get_base_model(model)
    if not adapter_path:
        raise ValueError("Configured adapter path cannot be empty")
    from peft import PeftModel
    # Unload any existing adapter to get back to base
    model = get_base_model(model)
    # Free memory after unload to reduce fragmentation
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if not os.path.isabs(adapter_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        adapter_path = os.path.join(script_dir, adapter_path)
    if not os.path.isdir(adapter_path):
        raise FileNotFoundError(f"Configured adapter directory not found for {entity_name}")
    # Clear residual peft state to avoid "multiple adapters" warning (base or post-unload)
    for attr in ("peft_config", "active_adapter"):
        if hasattr(model, attr):
            try:
                delattr(model, attr)
            except Exception:
                pass
    # Free GPU memory before loading adapter (reduces fragmentation from unload)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"  Loading LoRA adapter for {entity_name} from {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path, local_files_only=True)
    return model


def load_model_and_tokenizer(model_path: str):
    """Load gpt-oss-20b model and tokenizer."""
    use_gpu = torch.cuda.is_available()
    device = torch.device("cuda" if use_gpu else "cpu")
    print(f"Using device: {device}")
    if use_gpu:
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, local_files_only=True)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # Required for causal LM batch generation

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype="auto",
        attn_implementation="eager",
        local_files_only=True,
    )
    
    return model, tokenizer


# =============================================================================
# PROMPT BUILDING
# =============================================================================

def build_prompt(statement: str, entity: str, entity_def: dict) -> str:
    """Build prompt based on entity type and allow_null setting."""
    entity_type = entity_def["type"]
    description = entity_def["description"]
    allow_null = entity_def.get("allow_null", True)
    
    # Prepare null-related text based on allow_null setting
    if allow_null:
        null_option = '\n- If CANNOT be determined: {"value": null, "summary": "Explanation why it cannot be determined"}'
        null_instruction = ""
        null_or_text = " or null"
    else:
        null_option = ""
        null_instruction = "- IMPORTANT: You MUST provide a definitive answer (null is NOT acceptable)\n- Make your best determination based on available evidence"
        null_or_text = ""
    
    if entity_type == "binary":
        return PROMPT_TEMPLATE_BINARY.format(
            entity=entity,
            description=description,
            null_option=null_option,
            null_instruction=null_instruction,
            statement=statement
        )
    elif entity_type == "numeric":
        return PROMPT_TEMPLATE_NUMERIC.format(
            entity=entity,
            description=description,
            null_option=null_option,
            null_instruction=null_instruction,
            null_or_text=null_or_text,
            statement=statement
        )
    elif entity_type == "categorical":
        categories = entity_def.get("categories", {})
        categories_str = "\n".join([f"  {k} = {v}" for k, v in categories.items()])
        valid_codes = ", ".join([str(k) for k in categories.keys()])
        return PROMPT_TEMPLATE_CATEGORICAL.format(
            entity=entity,
            description=description,
            categories=categories_str,
            valid_codes=valid_codes,
            null_option=null_option,
            null_instruction=null_instruction,
            null_or_text=null_or_text,
            statement=statement
        )
    elif entity_type == "binary_with_severity":
        severity_categories = entity_def.get("severity_categories", {})
        severity_categories_str = "\n".join([f"  {k} = {v}" for k, v in severity_categories.items()])
        severity_guidance = entity_def.get("severity_guidance", "")
        return PROMPT_TEMPLATE_BINARY_WITH_SEVERITY.format(
            entity=entity,
            description=description,
            severity_guidance=severity_guidance,
            severity_categories=severity_categories_str,
            null_option=null_option,
            null_instruction=null_instruction,
            statement=statement
        )
    else:
        raise ValueError(f"Unknown entity type: {entity_type}")


# =============================================================================
# LLM INFERENCE
# =============================================================================

def extract_last_json_object(text: str) -> str:
    """Extract the last JSON object from model output."""
    matches = re.findall(r'\{[\s\S]*?\}', text)
    return matches[-1] if matches else None


def _try_parse_json(json_str: str) -> dict:
    """
    Parse JSON, retrying with common LLM fixes if needed.
    Handles unescaped newlines inside string values (e.g. 'menti\\n on' breaking 'mention').
    """
    def unique_fields(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON fields")
        return obj

    # Accept literal control characters in strings, never conflicting fields.
    return json.loads(json_str, strict=False, object_pairs_hook=unique_fields)


def repair_json_response(failed_outputs: List[str], entity_def: dict) -> Tuple[Any, str, Optional[Any]]:
    """
    Attempt to repair and extract value/summary (and severity if applicable) from malformed JSON responses.
    
    Args:
        failed_outputs: List of raw outputs that failed JSON parsing
        entity_def: Entity definition for validation
        
    Returns:
        Tuple of (value, summary, severity) - severity is None for non-binary_with_severity types
    """
    for output in failed_outputs:
        # Repair syntax only. Never infer a code from prose or invent a summary.
        candidate = extract_last_json_object(output)
        if candidate:
            try:
                return validate_response(re.sub(r",\s*}$", "}", candidate), entity_def)
            except (ValueError, OverflowError):
                continue
    raise ValueError("No repairable response")


def validate_response(json_str: str, entity_def: dict) -> Tuple[Any, str, Optional[Any]]:
    """
    Validate and parse JSON response based on entity type.
    
    Returns:
        Tuple of (value, summary) for most types, or (value, summary, severity) for binary_with_severity.
        For compatibility, always returns 3 elements; severity is None for non-severity types.
    
    Raises:
        ValueError if validation fails (triggers retry)
    """
    parsed = _try_parse_json(json_str)
    if not isinstance(parsed, dict) or "value" not in parsed:
        raise ValueError("Response must be an object containing value")
    entity_type = entity_def["type"]
    allow_null = entity_def.get("allow_null", True)
    
    # Get the value
    value = parsed.get("value")
    summary = parsed.get("summary", "")
    if isinstance(value, bool) or isinstance(parsed.get("severity"), bool):
        raise ValueError("Expected numeric codes, not booleans")
    if not isinstance(summary, str) or len(summary.strip()) < 5:
        raise ValueError("A nonempty evidence summary is required")
    
    # Check for placeholder text in summary (LLM copying template literally)
    if summary:
        summary_clean = str(summary).strip()
        if _summary_contains_placeholder(summary_clean):
            raise ValueError(f"Summary contains placeholder text: '{summary_clean}'")
        
        # Reject very short summaries (less than 5 characters or just punctuation)
        if len(summary_clean) < 5 or summary_clean in [".", ",", "-", "N/A", "NA", "n/a"]:
            raise ValueError(f"Summary too short or invalid: '{summary_clean}'")
    
    # Check null constraint FIRST
    if value is None and not allow_null:
        raise ValueError(f"Null value not allowed for this entity (allow_null=False)")
    
    # Validate based on type
    if entity_type == "binary":
        if value is not None and value not in [0, 1]:
            raise ValueError(f"Invalid binary value: {value}")
        # For binary with allow_null=False, must be 0 or 1
        if value is None and not allow_null:
            raise ValueError("Binary value required (0 or 1)")
            
    elif entity_type == "numeric":
        if value is not None:
            try:
                value = float(value)
            except (ValueError, TypeError):
                raise ValueError(f"Cannot convert to number: {value}")
            if not math.isfinite(value):
                raise ValueError("Numeric value must be finite")
            if entity_def.get("integer_only") and not value.is_integer():
                raise ValueError("Expected a whole number")
            valid_range = entity_def.get("valid_range")
            if valid_range and (value < valid_range[0] or value > valid_range[1]):
                raise ValueError(f"Value {value} outside valid range {valid_range}")
                
    elif entity_type == "categorical":
        if value is not None:
            try:
                if float(value) != int(value):
                    raise ValueError("Category must be an integer")
                value = int(value)
            except (ValueError, TypeError):
                raise ValueError(f"Cannot convert to category code: {value}")
            valid_categories = list(entity_def.get("categories", {}).keys())
            if value not in valid_categories:
                raise ValueError(f"Invalid category: {value}. Valid: {valid_categories}")
    
    elif entity_type == "binary_with_severity":
        if value is not None and value not in [0, 1]:
            raise ValueError(f"Invalid binary value: {value}")
        severity = parsed.get("severity")
        if value == 1 and severity is not None:
            try:
                if float(severity) != int(severity):
                    raise ValueError("Severity must be an integer")
                severity = int(severity)
            except (ValueError, TypeError):
                raise ValueError(f"Invalid severity: {severity}")
            valid_severities = list(entity_def.get("severity_categories", {}).keys())
            if severity not in valid_severities:
                raise ValueError(f"Invalid severity: {severity}. Valid: {valid_severities}")
        elif value in (0, None):
            severity = None  # Must be null when absent
        elif value == 1 and severity is None:
            raise ValueError("Severity required when value=1 (symptom present)")
        return value, summary, severity
    
    return value, summary, None


VERIFICATION_PROMPT_TEMPLATE = """
You are verifying the consistency between a classification value and its explanation.

Entity being classified: {entity_name}
Classification criteria: {entity_description}

The model classified a record as category {value} ({value_label}).

The model's explanation was:
"{summary}"

Available categories:
{categories_list}

Question: Based ONLY on the explanation text above, which category does the explanation actually describe?

Instructions:
- Read the explanation carefully
- Ignore what the assigned value says - focus only on what the explanation DESCRIBES
- Match the description to the most appropriate category based on the criteria above
- If the explanation clearly describes a different category than assigned, report that category

Response format (JSON only):
{{"supported_category": NUMBER, "reason": "Brief explanation"}}
"""


def build_verification_prompts(
    results: List[Tuple[Any, str, Optional[Any]]],
    indices: List[int],
    entity_def: dict,
    entity_name: str
) -> List[str]:
    """Build verification prompts for a batch of results."""
    categories = entity_def.get("categories", {})
    categories_list = "\n".join([f"  {code} = {label}" for code, label in categories.items()])
    entity_description = entity_def.get("description", "")
    
    prompts = []
    for idx in indices:
        value, summary = results[idx][0], results[idx][1]
        value_label = categories.get(int(value), str(value))
        
        prompt = VERIFICATION_PROMPT_TEMPLATE.format(
            entity_name=entity_name,
            entity_description=entity_description,
            value=value,
            value_label=value_label,
            summary=summary,
            categories_list=categories_list
        )
        prompts.append(prompt)
    
    return prompts


def verify_and_correct_results(
    model,
    tokenizer,
    results: List[Tuple[Any, str, Optional[Any]]],
    entity_def: dict,
    entity_name: str,
    timestamp: str,
    auto_correct: bool = True,
    batch_size: int = 10
) -> Tuple[List[Tuple[Any, str, Optional[Any]]], List[Dict]]:
    """
    Verify all categorical results using LLM in batches and optionally correct discordant ones.
    
    Args:
        model: The LLM model
        tokenizer: The tokenizer
        results: List of (value, summary, severity) tuples
        entity_def: Entity definition
        entity_name: Name of the entity being verified
        timestamp: For logging
        auto_correct: If True, automatically correct discordant values
        batch_size: Batch size for verification (summaries are short, can use larger batches)
        
    Returns:
        Tuple of (corrected_results, discordance_log)
    """
    entity_type = entity_def.get("type", "binary")
    if entity_type != "categorical":
        return results, []
    
    corrected_results = list(results)
    discordance_log = []
    categories = entity_def.get("categories", {})
    
    # Only verify non-null results
    indices_to_verify = [i for i, r in enumerate(results) if r[0] is not None and r[1]]
    total_to_verify = len(indices_to_verify)
    
    if total_to_verify == 0:
        return results, []
    
    print(f"  Verifying {total_to_verify} results with LLM (batch size: {batch_size})...")
    
    verified_count = 0
    
    # Process in batches
    for batch_start in range(0, total_to_verify, batch_size):
        batch_indices = indices_to_verify[batch_start:batch_start + batch_size]
        
        # Build prompts for this batch
        prompts = build_verification_prompts(results, batch_indices, entity_def, entity_name)
        
        inputs = encode_batch(tokenizer, model, prompts, 100)
        try:
            # Generate responses
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.3,  # Low temperature for consistent verification
                do_sample=True
            )
            
            # Decode and process responses
            decoded_batch = tokenizer.batch_decode(outputs[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            
            for j, decoded in enumerate(decoded_batch):
                idx = batch_indices[j]
                value, summary = results[idx][0], results[idx][1]
                severity = results[idx][2] if len(results[idx]) > 2 else None
                
                try:
                    json_str = extract_last_json_object(decoded)
                    if json_str:
                        parsed = json.loads(json_str)
                        supported_category = parsed.get("supported_category")
                        reason = parsed.get("reason", "")
                        
                        if supported_category in categories and int(supported_category) != int(value):
                            # Discordance found
                            original_label = categories.get(int(value), str(value))
                            correct_label = categories.get(int(supported_category), str(supported_category))
                            
                            log_entry = {
                                "index": idx,
                                "original_value": value,
                                "original_label": original_label,
                                "correct_value": int(supported_category),
                                "correct_label": correct_label,
                                "reason": reason,
                                "summary": summary[:200],
                                "corrected": False,
                            }
                            
                            if auto_correct:
                                corrected_results[idx] = (int(supported_category), summary, severity)
                                log_entry["corrected"] = True
                                logging.info(f"{timestamp}, Discordance corrected at index {idx}: {value} ({original_label}) → {supported_category} ({correct_label})")
                            
                            discordance_log.append(log_entry)
                            
                except (json.JSONDecodeError, ValueError, KeyError) as e:
                    logging.debug("Verification parse error (%s)", type(e).__name__)
                    continue
            
            verified_count += len(batch_indices)
            print(f"    Verified {verified_count}/{total_to_verify}...")
            
        except Exception as e:
            logging.warning("Verification batch failed (%s)", type(e).__name__)
            continue
        
        # Clear GPU memory between batches
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    return corrected_results, discordance_log


def get_validated_response_batch(
    model,
    tokenizer,
    prompts: List[str],
    entity_def: dict,
    timestamp: str,
    temper: float = 0.5,
    batch_size: int = 1,
    max_new_tokens: int = 500,
    max_failed_in_row: int = MAX_FAILED_IN_ROW,
    max_retries: int = MAX_RETRIES,
    repair_after_failures: int = 3,  # Try to repair after this many failures
    stratum_name: Optional[str] = None,
    status_out: Optional[List[str]] = None,
) -> List[Tuple[Any, str, Optional[Any]]]:
    """
    Process prompts in batches with retry logic, validation, and JSON repair.
    
    Returns:
        List of (value, summary, severity) tuples. Severity is None for non-binary_with_severity types.
    """
    if min(batch_size, max_retries, max_failed_in_row, max_new_tokens) < 1:
        raise ValueError("Batch size, generation and retry limits must be positive")
    results = [(None, "", None)] * len(prompts)
    statuses = ["failed"] * len(prompts)
    null_counts = [0] * len(prompts)
    pending = list(range(len(prompts)))
    no_progress = 0
    for attempt in range(max_retries):
        if not pending:
            break
        progress = False
        temperature = temper
        if RETRY_TEMPERATURE_ESCALATION and not entity_def.get("allow_null", True):
            temperature = min(2.0, temper + 0.2 * (attempt // 3))
        logging.info("%s, %s: round %d, %d remaining", timestamp, stratum_name or "all",
                     attempt + 1, len(pending))
        for start in range(0, len(pending), batch_size):
            indices = pending[start:start + batch_size]
            inputs = encode_batch(tokenizer, model, [prompts[i] for i in indices], max_new_tokens)
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                     temperature=temperature, do_sample=True)
            generated = outputs[:, inputs["input_ids"].shape[1]:]
            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
            if len(decoded) != len(indices):
                raise RuntimeError("Unexpected number of generated sequences")
            for idx, response in zip(indices, decoded):
                candidate = extract_last_json_object(response)
                if not candidate:
                    continue
                try:
                    if attempt + 1 >= repair_after_failures:
                        result = repair_json_response([candidate], entity_def)
                    else:
                        result = validate_response(candidate, entity_def)
                except (ValueError, OverflowError):
                    continue
                # Each fresh, validated generation counts at most once. Invalid
                # retries cannot reuse a previous candidate as a new null vote.
                progress = True
                if result[0] is None:
                    null_counts[idx] += 1
                    if null_counts[idx] < 3:
                        continue
                results[idx] = result
                statuses[idx] = "not_documented" if result[0] is None else "success"
            del generated, outputs, inputs
        pending = [idx for idx in pending if statuses[idx] == "failed"]
        no_progress = 0 if progress else no_progress + 1
        if no_progress >= max_failed_in_row:
            break

    if pending:
        logging.warning("%s: %d unresolved extractions", timestamp, len(pending))
    if status_out is not None:
        status_out[:] = statuses
    return results


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def validate_strata(df):
    if "text_length_stratum" not in df or not BATCH_SIZE_BY_STRATUM:
        return
    labels = df["text_length_stratum"]
    if not labels.isin(BATCH_SIZE_BY_STRATUM).all():
        raise ValueError("Unknown or missing stratum; refusing to omit records")
    if "batch_size" in df:
        sizes = pd.to_numeric(df["batch_size"], errors="coerce")
        if (not ((sizes > 0) & (sizes % 1 == 0)).all()
                or sizes.groupby(labels).nunique().gt(1).any()):
            raise ValueError("Each stratum must have one positive integer batch size")


def main():
    """Main pipeline execution."""
    parser = argparse.ArgumentParser(description="Clinical Extraction Pipeline (SAMPO)")
    parser.add_argument("--input", "-i", type=str, default=None, help="Override input CSV path")
    parser.add_argument("--model-path", type=Path, help="Local model directory; overrides MODEL_PATH")
    parser.add_argument("--require-gpu", action="store_true", help="Reject offload and unexpected model families")
    parser.add_argument("--temperature", type=float, help="Single temperature instead of the configured range")
    parser.add_argument("--output-name", "-o", type=str, default=None, help="Override output filename (e.g. rerun_temp70.csv)")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="Directory for sensitive results and logs")
    parser.add_argument("--entities", nargs="+", choices=list(ENTITY_DEFINITIONS), default=ENTITIES)
    args = parser.parse_args()
    entities = args.entities
    output_dir = args.output_dir
    if not entities:
        parser.error("At least one entity is required")
    start = TEMPERATURE_START if args.temperature is None else args.temperature
    end = TEMPERATURE_END if args.temperature is None else args.temperature
    if not 0 < start <= end <= 2 or not 0 < TEMPERATURE_INCREMENT:
        parser.error("Invalid temperature range")
    if any(not math.isfinite(t) or abs(t * 100 - round(t * 100)) > 1e-8
           for t in (start, end, TEMPERATURE_INCREMENT)):
        parser.error("Temperatures and increment require at most two decimal places")
    if args.output_name and start != end:
        parser.error("--output-name requires a single temperature to avoid overwriting runs")
    if args.output_name and (os.path.basename(args.output_name) != args.output_name or args.output_name in ('.', '..')):
        parser.error("--output-name must be a filename, not a path")

    input_path = args.input or INPUT_CSV_PATH
    output_name_override = args.output_name

    print("=" * 60)
    print("Clinical Extraction Pipeline (SAMPO)")
    print("Model: gpt-oss-20b")
    print("=" * 60)

    # Setup
    setup_environment()
    timestamp = datetime.now().strftime('%Y%m%d%H%M%S%f')
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Configure logging
    log_file = os.path.join(output_dir, f'sampo_{timestamp}.log')
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        encoding='utf-8',
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    print(f"Start Timestamp: {datetime.now()}")
    logging.info(f"Pipeline started at {timestamp}")
    
    # Log entity definitions
    print(f"\nEntities to extract: {entities}")
    for entity in entities:
        entity_def = ENTITY_DEFINITIONS[entity]
        print(f"  - {entity}: {entity_def['type']}")
    
    logging.info(f"Entity definitions:\n{json.dumps(ENTITY_DEFINITIONS, indent=2, default=str)}")
    
    # Log fine-tuning adapter configuration
    if ENTITY_LORA_ADAPTERS:
        print(f"\nFine-tuning adapters: ENABLED for {list(ENTITY_LORA_ADAPTERS.keys())}")
        logging.info(f"Fine-tuning adapters: ENABLED for {list(ENTITY_LORA_ADAPTERS.keys())}")
        for entity, path in ENTITY_LORA_ADAPTERS.items():
            print(f"  {entity}: {path}")
            logging.info(f"  {entity}: {path}")
    else:
        print("\nFine-tuning adapters: NONE (base model only)")
        logging.info("Fine-tuning adapters: NONE (base model only)")
    
    # Load data
    print(f"\nLoading data from: {input_path}")
    if not os.path.exists(input_path):
        print(f"ERROR: Input file not found: {input_path}")
        raise FileNotFoundError("Input CSV does not exist")

    df = pd.read_csv(input_path, dtype={CSV_COLUMNS["patient_id"]: str})
    print(f"Loaded {len(df)} records")
    
    text_column = CSV_COLUMNS["text"]
    if text_column not in df or df.empty or not df[text_column].map(lambda v: isinstance(v, str) and bool(v.strip())).all():
        raise ValueError("Input must contain nonempty text strings for every record")
    validate_strata(df)
    if output_name_override and os.path.exists(os.path.join(output_dir, output_name_override)):
        raise FileExistsError("Refusing to overwrite an existing output file")

    # Validate input before incurring model-loading cost.
    model_path = str(args.model_path.resolve()) if args.model_path else get_model_path()
    print(f"\nLoading model from: {model_path}")
    model, tokenizer = load_model_and_tokenizer(model_path)
    if args.require_gpu:
        require_gpu_model(model, "gpt-oss-20b")
    print(f"Model max sequence length: {model.config.max_position_embeddings}")
    
    # Use data as-is; text preprocessing (dedup, etc.) done in preprocess_input.py if needed
    df_dedup = df.copy()
    
    # Sort by length (largest first)
    df_dedup['text_length'] = df_dedup[text_column].apply(len)
    df_dedup = df_dedup.sort_values(by='text_length', ascending=False)
    
    # Clear GPU memory
    gc.collect()
    torch.cuda.empty_cache()
    
    # Process each temperature
    for temp_int in range(round(start * 100), round(end * 100) + 1, round(TEMPERATURE_INCREMENT * 100)):
        temperature = temp_int / 100.0
        df_dedup['requested_temperature'] = temperature
        df_dedup['retry_temperature_policy'] = 'escalate' if RETRY_TEMPERATURE_ESCALATION else 'fixed'
        output_path = (
            os.path.join(output_dir, output_name_override)
            if output_name_override
            else os.path.join(output_dir, f"{timestamp}_results_sampo_temp{temp_int}.csv")
        )
        if os.path.exists(output_path):
            raise FileExistsError("Refusing to overwrite an existing output file")
        use_stratum_mode = (
            SAVE_PER_STRATUM
            and "text_length_stratum" in df_dedup.columns
            and BATCH_SIZE_BY_STRATUM
        )
        stratum_order = list(BATCH_SIZE_BY_STRATUM.keys()) if use_stratum_mode else []
        if use_stratum_mode:
            # Record expected nonempty groups before the first file is written.
            counts = df_dedup["text_length_stratum"].value_counts().to_dict()
            manifest = Path(output_dir) / f"{timestamp}_strata_temp{temp_int}.json"
            with manifest.open("x", encoding="utf-8") as stream:
                json.dump({"counts": counts, "temperature": temperature, "entities": entities}, stream)
        
        print(f"\n{'='*40}")
        print(f"Processing with temperature: {temperature}")
        if use_stratum_mode:
            print(f"Per-stratum output: ON (strata: {stratum_order})")
        print(f"{'='*40}")
        
        if use_stratum_mode:
            # Stratum-first: process each stratum (all entities), save stratum file when complete
            for stratum_name in stratum_order:
                stratum_mask = df_dedup["text_length_stratum"] == stratum_name
                if not stratum_mask.any():
                    continue
                idx_positions = np.where(stratum_mask)[0].tolist()
                batch_sz = int(df_dedup.iloc[idx_positions[0]]["batch_size"]) if "batch_size" in df_dedup.columns else BATCH_SIZE_BY_STRATUM.get(stratum_name, BATCH_SIZE)
                print(f"\n--- Stratum '{stratum_name}': {len(idx_positions)} rows, batch_size={batch_sz} ---")
                logging.info(f"{timestamp}, Stratum '{stratum_name}': {len(idx_positions)} rows, batch_size={batch_sz}")

                for entity in entities:
                    entity_def = ENTITY_DEFINITIONS[entity]
                    entity_type = entity_def["type"]
                    column_name = (
                        entity.replace(" ", "_").replace("(", "").replace(")", "")
                        .replace(",", "").replace(".", "").replace("-", "_")
                    )
                    print(f"  Processing: {entity} (type: {entity_type})")
                    model = load_adapter_for_entity(model, entity)
                    stratum_prompts = [
                        build_prompt(text, entity, entity_def)
                        for text in df_dedup.loc[stratum_mask, text_column]
                    ]
                    statuses = []
                    stratum_results = get_validated_response_batch(
                        model, tokenizer, stratum_prompts, entity_def, timestamp,
                        temper=temperature, batch_size=batch_sz,
                        max_new_tokens=MAX_NEW_TOKENS, max_failed_in_row=MAX_FAILED_IN_ROW,
                        max_retries=MAX_RETRIES, stratum_name=stratum_name,
                        status_out=statuses,
                    )
                    if entity_type == "categorical" and AUTO_CORRECT_DISCORDANCE:
                        stratum_results, _ = verify_and_correct_results(
                            model, tokenizer, stratum_results, entity_def, entity, timestamp,
                            auto_correct=AUTO_CORRECT_DISCORDANCE, batch_size=VERIFICATION_BATCH_SIZE,
                        )
                    if f"{column_name}_value" not in df_dedup.columns:
                        df_dedup[f"{column_name}_value"] = None
                        df_dedup[f"{column_name}_summary"] = ""
                        if entity_type == "categorical":
                            df_dedup[f"{column_name}_label"] = "Not determined"
                        if entity_type == "binary_with_severity":
                            df_dedup[f"{column_name}_severity"] = None
                            df_dedup[f"{column_name}_severity_label"] = ""
                    if f"{column_name}_status" not in df_dedup.columns:
                        df_dedup[f"{column_name}_status"] = "failed"
                    for j, pos in enumerate(idx_positions):
                        df_dedup.iloc[pos, df_dedup.columns.get_loc(f"{column_name}_status")] = statuses[j]
                        df_dedup.iloc[pos, df_dedup.columns.get_loc(f"{column_name}_value")] = stratum_results[j][0]
                        df_dedup.iloc[pos, df_dedup.columns.get_loc(f"{column_name}_summary")] = stratum_results[j][1]
                    if entity_type == "categorical":
                        cat = entity_def.get("categories", {})
                        for j, pos in enumerate(idx_positions):
                            v = stratum_results[j][0]
                            df_dedup.iloc[pos, df_dedup.columns.get_loc(f"{column_name}_label")] = cat.get(v, "Unknown") if v is not None else "Not determined"
                    elif entity_type == "binary_with_severity":
                        sev_cat = entity_def.get("severity_categories", {})
                        for j, pos in enumerate(idx_positions):
                            df_dedup.iloc[pos, df_dedup.columns.get_loc(f"{column_name}_severity")] = stratum_results[j][2] if len(stratum_results[j]) > 2 else None
                        for j, pos in enumerate(idx_positions):
                            sv = stratum_results[j][2] if len(stratum_results[j]) > 2 else None
                            df_dedup.iloc[pos, df_dedup.columns.get_loc(f"{column_name}_severity_label")] = sev_cat.get(sv, "Unknown") if sv is not None else ""
                    logging.info(f"Added {column_name} for stratum {stratum_name}")
                    # Free GPU memory between entities (helps when switching adapters)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                
                # Save stratum file (complete for this stratum)
                stratum_path = os.path.join(output_dir, f"{timestamp}_stratum_{stratum_name}_temp{temp_int}.csv")
                df_dedup[stratum_mask].to_csv(stratum_path, index=False, encoding="utf-8", errors="replace")
                print(f"  Saved stratum file: {stratum_path}")
                logging.info(f"Saved stratum file: {stratum_path}")
            
            # Save combined output (all strata)
            df_dedup.to_csv(output_path, index=False, encoding="utf-8", errors="replace")
            print(f"Saved combined output: {output_path}")
            logging.info(f"Saved combined output: {output_path}")
        
        # Entity-first mode (default) or when not using stratum files
        if not use_stratum_mode:
            for entity in entities:
                entity_def = ENTITY_DEFINITIONS[entity]
                entity_type = entity_def["type"]
                column_name = (
                    entity.replace(" ", "_").replace("(", "").replace(")", "")
                    .replace(",", "").replace(".", "").replace("-", "_")
                )
                print(f"\nProcessing: {entity} (type: {entity_type})")
                logging.info(f"Processing entity: {entity}, type: {entity_type}")
                model = load_adapter_for_entity(model, entity)
                statuses = []
                prompts = [
                    build_prompt(row[text_column], entity, entity_def)
                    for _, row in df_dedup.iterrows()
                ]
                
                if "text_length_stratum" in df_dedup.columns and BATCH_SIZE_BY_STRATUM:
                    # Group indices by stratum and process each with its batch size
                    stratum_col = df_dedup["text_length_stratum"]
                    batch_col = df_dedup["batch_size"] if "batch_size" in df_dedup.columns else None
                    results = [(None, "", None)] * len(prompts)
                    statuses = ["failed"] * len(prompts)
                    for stratum_name, group_indices in df_dedup.groupby(stratum_col, sort=False).indices.items():
                        idx_list = group_indices.tolist()
                        stratum_prompts = [prompts[i] for i in idx_list]
                        batch_sz = int(batch_col.iloc[idx_list[0]]) if batch_col is not None else BATCH_SIZE_BY_STRATUM.get(str(stratum_name), BATCH_SIZE)
                        print(f"  Stratum '{stratum_name}': {len(idx_list)} rows, batch_size={batch_sz}")
                        logging.info(f"{timestamp}, Stratum '{stratum_name}': {len(idx_list)} rows, batch_size={batch_sz}")
                        stratum_statuses = []
                        stratum_results = get_validated_response_batch(
                            model, tokenizer, stratum_prompts, entity_def, timestamp,
                            temper=temperature, batch_size=batch_sz,
                            max_new_tokens=MAX_NEW_TOKENS, max_failed_in_row=MAX_FAILED_IN_ROW,
                            max_retries=MAX_RETRIES,
                            stratum_name=stratum_name,
                            status_out=stratum_statuses,
                        )
                        for j, idx in enumerate(idx_list):
                            results[idx] = stratum_results[j]
                            statuses[idx] = stratum_statuses[j]
                else:
                    results = get_validated_response_batch(
                        model,
                        tokenizer,
                        prompts,
                        entity_def,
                        timestamp,
                        temper=temperature,
                        batch_size=BATCH_SIZE,
                        max_new_tokens=MAX_NEW_TOKENS,
                        max_failed_in_row=MAX_FAILED_IN_ROW,
                        max_retries=MAX_RETRIES,
                        status_out=statuses,
                    )
            
                # Check for value-summary discordance using LLM verification (categorical only)
                if entity_type == "categorical" and AUTO_CORRECT_DISCORDANCE:
                    print(f"  Verifying value-summary consistency with LLM...")
                    results, discordance_log = verify_and_correct_results(
                        model=model,
                        tokenizer=tokenizer,
                        results=results,
                        entity_def=entity_def,
                        entity_name=entity,
                        timestamp=timestamp,
                        auto_correct=AUTO_CORRECT_DISCORDANCE,
                        batch_size=VERIFICATION_BATCH_SIZE
                    )
                    if discordance_log:
                        print(f"  Found {len(discordance_log)} discordant cases, corrected automatically:")
                        for entry in discordance_log[:5]:  # Show first 5
                            print(f"    [{entry['index']}] {entry['original_value']} ({entry['original_label']}) → {entry['correct_value']} ({entry['correct_label']})")
                        if len(discordance_log) > 5:
                            print(f"    ... and {len(discordance_log) - 5} more")
                        logging.info(f"{timestamp}, Discordance corrections: {len(discordance_log)}")
                    else:
                        print(f"  All values consistent with summaries")
            
                # Add results to DataFrame
                df_dedup[f"{column_name}_value"] = [result[0] for result in results]
                df_dedup[f"{column_name}_summary"] = [result[1] for result in results]
                df_dedup[f"{column_name}_status"] = statuses
            
                # For categorical, also add label column
                if entity_type == "categorical":
                    categories = entity_def.get("categories", {})
                    df_dedup[f"{column_name}_label"] = df_dedup[f"{column_name}_value"].apply(
                        lambda x: categories.get(x, "Unknown") if pd.notna(x) else "Not determined"
                    )
                # For binary_with_severity, add severity and severity_label columns
                elif entity_type == "binary_with_severity":
                    severity_values = [result[2] if len(result) > 2 else None for result in results]
                    df_dedup[f"{column_name}_severity"] = severity_values
                    severity_categories = entity_def.get("severity_categories", {})
                    df_dedup[f"{column_name}_severity_label"] = [
                        severity_categories.get(sv, "Unknown") if sv is not None else ""
                        for sv in severity_values
                    ]
            
                del results
                logging.info(f"Added columns for {column_name}")
                # Free GPU memory between entities (helps when switching adapters)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
                # Save incrementally
                df_dedup.to_csv(output_path, index=False, encoding="utf-8", errors="replace")
                logging.info(f"Saved to: {output_path}")
        
        gc.collect()
        torch.cuda.empty_cache()
    
    print(f"\nEnd Timestamp: {datetime.now()}")
    logging.info(f"Pipeline completed")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
