#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Configuration file for Clinical Extraction Pipeline (SAMPO)
Supports binary, numeric, categorical, and binary_with_severity response types.

IMPORTANT: Adjust these settings per use case before running the pipeline.
"""

# =============================================================================
# ENTITY DEFINITIONS
# Each entity can be: "binary", "numeric", "categorical", or "binary_with_severity"
# =============================================================================

ENTITIES = [
    "seizure",
    "apgar_1",
    "infarct_type",
    # "menopause_symptom",  # Later extension; enable for the appropriate use case.
]

ENTITY_DEFINITIONS = {
    # -------------------------------------------------------------------------
    # BINARY EXAMPLE: Presence/absence classification (0 or 1)
    # -------------------------------------------------------------------------
    "seizure": {
        "type": "binary",  # Expects 0 or 1
        "description": (
            "Brain-originating seizure ('aivoperäinen kohtausoire'). "
            "Include epileptic-type events described with terms like 'kohtaukset', 'kohtausoireet', 'epileptiset kohtaukset', 'purkaukset'. "
            "EEG confirmation can be mentioned but is not required for inclusion. "
            "The seizure must be connected to the current healthcare event or neonatal stroke. "
            "Do not include non-epileptic movements (like jitteriness) or seizures from unrelated past events. "
            "Use only information stated in the record."
        ),
        "allow_null": False,  # Binary typically requires a decision
    },
    # -------------------------------------------------------------------------
    # NUMERIC EXAMPLE: Extract a numeric value
    # -------------------------------------------------------------------------
    "apgar_1": {
        "type": "numeric",  # Expects a number
        "description": (
            "1-minute Apgar score. "
            "Identify the numeric score for the 1-minute Apgar. Scores can be explicitly labeled (e.g., '1min / 5min / 10min Apgar'). "
            "If a notation like 'x/y' is used, this represents the 1-minute and 5-minute scores, so use the first value (x). "
            "If a notation like 'x/-/y' is used, this represents the 1-minute and 10-minute scores, so use the first value (x). "
            "Include only the numeric score. Do not infer the score if it is not explicitly stated or cannot be determined from these conventions. "
            "Use only information stated in the record."
        ),
        "valid_range": [0, 10],  # Optional: min, max for numeric validation
        "integer_only": True,
        "allow_null": True,  # Allow null/missing values
    },
    # -------------------------------------------------------------------------
    # CATEGORICAL EXAMPLE: Multi-class classification
    # -------------------------------------------------------------------------
    "infarct_type": {
        "type": "categorical",  # Expects one of predefined categories
        "description": (
            "Classify the PRIMARY type of neonatal stroke or infarct based ONLY on what is explicitly stated "
            "in the record (clinical notes and imaging reports). You MUST always choose exactly one of the codes "
            "1, 2, 3, or 4. "
            "VERY IMPORTANT: If the note describes an INTRACEREBRAL BLEED / BRAIN HEMORRHAGE / HEMORRHAGIC INFARCT of any size "
            "without a clear evidence of arterial thrombosis, cerebral venous/sinus thrombosis, or periventricular venous "
            "infarction, you MUST classify as HS (hemorrhagic stroke). "
            "CLASSIFICATION PRIORITY - CHECK IN THIS ORDER: "
            "FIRST check for HS (code 2): If intracerebral bleed without clinically relevant arterial or vein thrombosis. "
            "THEN check for PVI (code 4): If 'periventricular' location is mentioned with infarction, this is likely PVI, NOT AIS. "
            "THEN check for CSVT (code 3): If venous sinus or cerebral vein thrombosis is mentioned. "
            "FINALLY AIS (code 1): If a clear arterial territory involvement. "
            "GENERAL RULES: "
            "- Use the underlying stroke mechanism / location, not consequences or complications. "
            "- If more than one term appears, select the code that best matches the PRIMARY diagnosis as stated. "
            "- If you are uncertain, choose the most likely code based on the terms used (never skip the field). "
            "1 = AIS (arterial ischemic stroke) "
            "- Arterial occlusion / ischemia / infarct in an ARTERIAL territory (e.g., MCA, ACA, PCA territory). "
            "- IMPORTANT: AIS does NOT involve periventricular white matter as primary location. "
            "- Example terms: 'AIS', 'arterial ischemic stroke', 'arterielli iskemia', "
            "'infarkti' clearly linked to an artery or arterial territory, 'aivovaltimon tukos', 'valtimotromboosi'. "
            "2 = HS (hemorrhagic stroke) "
            "- Intracerebral hemorrhage / parenchymal brain bleed WITHOUT clinically relevant arterial or venous thrombosis. "
            "- Typical description: a bleed in brain parenchyma without arterial or venous thrombosis. "
            "- Example terms: 'hemorraginen infarkti', 'hemorrhagic stroke', 'verenvuoto', 'aivoverenvuoto', "
            "'aivoparenkyymivuoto', 'vuoto', 'intracerebral hemorrhage'. "
            "3 = CSVT (cerebral sinovenous thrombosis) "
            "- Thrombosis of cerebral venous SINUSES or major cerebral veins. "
            "- Example terms: 'CSVT', 'cerebral sinovenous thrombosis', 'sinustrombi', 'sinus tromboosi', "
            "'venatrombi', 'veenatrombi', 'laskimotrombi', 'laskimotromboosi', 'venatromboosi', 'veenatromboosi'. "
            "- There may be associated hemorrhage or venous infarction. "
            "4 = PVI (periventricular venous infarction) ** CHECK CAREFULLY - OFTEN MISSED ** "
            "- CRITICAL: If 'periventricular' OR 'periventrikulaarinen' location is mentioned with infarction, classify as PVI (4), NOT AIS. "
            "- PVI affects PERIVENTRICULAR WHITE MATTER (near the ventricles) via deep venous drainage. "
            "- PVI is NOT arterial - do NOT confuse with AIS. The key is PERIVENTRICULAR LOCATION. "
            "- Example terms: 'PVI', 'periventricular venous infarction', 'periventrikulaarinen infarkti', "
            "'periventricular infarct', 'periventrikulaarinen laskimoinfarkti', 'veenainfarkti', 'venainfarkti', "
            "'laskimoinfarkti' when localized to periventricular region, 'white matter infarct near ventricles'. "
            "- RULE: If record mentions 'periventricular' + any form of 'infarct', answer is 4 (PVI)."
        ),
        "categories": {
            1: "AIS (arterial ischemic stroke)",
            2: "HS (hemorrhagic stroke)",
            3: "CSVT (cerebral sinovenous thrombosis)",
            4: "PVI (periventricular venous infarction)",
        },
        "allow_null": False,  # Must always choose one of 1, 2, 3, or 4
    },
    # -------------------------------------------------------------------------
    # BINARY WITH SEVERITY EXAMPLE: Symptom presence + severity when present
    # -------------------------------------------------------------------------
    "menopause_symptom": {
        "type": "binary_with_severity",
        "description": (
            "Menopause-related symptoms (e.g., hot flashes, night sweats, vasomotor symptoms). "
            "Include symptoms explicitly described or clearly implied from context (e.g., 'menopausal symptoms', "
            "'vasomotor complaints', 'hot flushes'). "
            "Include vasomotor symptoms caused by endocrine therapy. "
            "The symptom must be connected to the current healthcare event. "
            "Exclude symptoms from other causes (e.g., infection, thyroid). "
            "Use only information stated in the record."
        ),
        "severity_categories": {
            1: "mild",
            2: "severe",
        },
        "severity_guidance": (
            "If symptom is PRESENT, classify severity from text context: "
            "MILD (1): Minor impact, manageable, occasional, or described as mild/slight. "
            "SEVERE (2): Moderate to significant impact, frequent, disruptive, or requiring treatment. "
            "If medication is prescribed or used for these symptoms, classify as SEVERE unless the situation has substantially improved."
        ),
        "allow_null": False,
    },
}

# =============================================================================
# MODEL PROCESSING PARAMETERS
# =============================================================================

BATCH_SIZE = 1  # Fallback when no stratum-based batching
# Per-stratum batch sizes (from preprocess_input.py). Use when input has text_length_stratum.
# Experimental defaults from single H100 GPU; adjust for A100/V100 or multi-GPU.
BATCH_SIZE_BY_STRATUM = {
    "max": 1,        # >10000 chars
    "very_long": 5,  # 5000-10000 chars
    "long": 10,      # 2000-4999 chars
    "medium": 30,   # 900-1999 chars
    "short": 40,     # 0-899 chars
}
# Save separate CSV per stratum for crash recovery; join later with tools/join_stratum_outputs.py
SAVE_PER_STRATUM = False
MAX_NEW_TOKENS = 500
MAX_RETRIES = 30
MAX_FAILED_IN_ROW = 10
# Fixed temperature by default. Escalation is a later, opt-in SAMPO feature,
# not the manuscript protocol. Output records the selected retry policy.
RETRY_TEMPERATURE_ESCALATION = False
TEMPERATURE_START = 0.60
TEMPERATURE_END = 0.60  # Increase for separate temperature runs, not retries.
TEMPERATURE_INCREMENT = 0.20

# =============================================================================
# DISCORDANCE CORRECTION SETTINGS
# =============================================================================

# Optional later extension, not a study step. Can change categorical results.
AUTO_CORRECT_DISCORDANCE = False

# Batch size for verification (can be higher than extraction batch size
# since summaries are much shorter than original texts)
VERIFICATION_BATCH_SIZE = 10

# =============================================================================
# CUDA / GPU SETTINGS
# =============================================================================

CUDA_ARCH = "90"  # 70=V100, 80=A100, 90=H100

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

# Path to the gpt-oss-20b model directory
# Place model files in ./model/ or specify an absolute path
MODEL_PATH = "./model"

# Optional: Per-entity LoRA adapter paths for fine-tuned models
# Example: {"menopause_symptom": "./finetuning/adapters/menopause_symptom"}
ENTITY_LORA_ADAPTERS = {}

# =============================================================================
# INPUT/OUTPUT CONFIGURATION
# =============================================================================

INPUT_CSV_PATH = "./data/input_records.csv"
OUTPUT_DIR = "./output"

CSV_COLUMNS = {
    "date": "date",
    "patient_id": "patient_id",
    "text": "text",
}
