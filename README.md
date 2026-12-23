# SAMPO

**Secure Abstraction & Mining of Patient Observations**

*Like the mythical Sampo from the Kalevala that produced endless fortune, SAMPO extracts valuable structured "gold" from raw EHR text.*

**Maintained model:** gpt-oss-20b. The legacy engine also supports DeepSeek and MedGemma.

A clinical NLP pipeline that extracts structured information from unstructured medical notes using LLM-based analysis. Supports binary, numeric, categorical, and **binary with severity** extraction types.

## Release status and publication provenance

SAMPO is the maintained main application. The [corrected legacy engine](legacy/README.md)
is a separate release derivative of the primary-cohort three-model code, not an
unchanged executed snapshot. Later features, including combined presence/severity
classification, were not evaluated by the manuscript's reported results.

Prepared for release via Helsinki University Hospital (HUS) / University of Helsinki.
The [validation record](docs/VALIDATION.md) covers local synthetic tests and
standalone GPU inference. The [optional end-to-end GPU test](docs/ACAMEDIC.md)
was not run for either pipeline in this export. See the
[release scope](docs/RELEASE_READINESS.md).
Research software only; not validated clinical decision support. No patient
data, model weights or study analysis scripts are distributed. Results, including
input text and rationales, must remain in an approved protected location.

## Authors and citation

*Uncertainty-aware extraction of clinical findings from Finnish EHRs using open
large language models* (JAMIA Open manuscript):

1. Jussi V Leinonen — Bayer Oy, Espoo, Finland
2. Juha Knuuttila — Bayer Oy, Espoo, Finland
3. Siina Pamilo — New Children’s Hospital, Helsinki University Hospital (HUS), Helsinki, Finland
4. Samu Kurki — Bayer Oy, Espoo, Finland
5. Miika Koskinen — New Children’s Hospital and Diagnostic Center, Helsinki University Hospital (HUS), Helsinki, Finland; Faculty of Medicine, University of Helsinki, Helsinki, Finland

Jussi V Leinonen and Juha Knuuttila contributed equally as co-first authors.
Original software: Juha E. A. Knuuttila. Clinical validation: Jussi V Leinonen.
See [CITATION.cff](CITATION.cff) for ORCIDs and citation metadata.
The [MIT licence](LICENSE) applies to the software and accompanying documentation;
it grants no rights to clinical data, the article or third-party model weights.

## Features

- **Multi-type Extraction:** Binary (0/1), numeric values, categorical classifications, and binary-with-severity (e.g. symptom presence + mild/severe)
- **Isolated Entity Analysis:** Each entity analyzed independently to prevent cross-prompt interference
- **Text Deduplication:** Overlap-based or TF-IDF preprocessing (preprocess_input.py) for copy-pasted clinical notes
- **Stratum-Based Batching:** Text-length strata with optimal batch sizes (1–40) for H100 GPU efficiency
- **Per-Stratum Output:** Optional separate CSV per stratum for crash recovery; join with tools/join_stratum_outputs.py
- **Rerun Failed Rows:** Retry failed cells only, preserving documented nulls and successful results
- **Audit Trails:** LLM-generated rationales for each extraction decision
- **Validation Tool:** Expert annotation interface with comprehensive performance metrics
- **Error Analysis:** Detailed breakdown of classification errors with rare class focus
- **Prompt Optimizer:** LLM-based tool for generating prompt improvement suggestions
- **Fine-Tuning:** Experimental LoRA and QLoRA workflows, separate from study inference
- **Revalidate Discrepancies:** Re-review cases where model prediction ≠ ground truth (post fine-tuning)
- **Configurable:** Easy adjustment of entities, categories, and processing parameters

## Requirements

- Secure, isolated cloud environment (no internet access required after setup)
- NVIDIA GPU with CUDA support
- Conda package manager
- Pre-uploaded gpt-oss-20b model files

## Directory Structure

```
SAMPO/
├── docs/                      # Documentation
│   ├── ACAMEDIC.md            # Offline test instructions
│   ├── RELEASE_READINESS.md   # Study mapping and release limits
│   ├── VALIDATION.md          # Checks performed and limits of the evidence
│   ├── FINE_TUNING_WORKFLOW.md    # Fine-tuning step-by-step guide
│   └── PIPELINE_LOGIC.md      # Detailed pipeline logic documentation
├── legacy/                    # Corrected primary-cohort engine
├── tests/                     # CPU regressions with synthetic inputs
├── environment.yml            # Candidate Linux inference environment
├── preprocess_input.py        # Input column mapping, dedup & stratification
├── gpt_oss_pipeline.py        # Main extraction pipeline
├── config.py                  # Entity definitions & parameters
├── setup_environment.sh       # Conda environment setup
├── diagnose_gpu.sh            # GPU troubleshooting script
├── tools/                     # Helper scripts
│   ├── smoke_test.py          # Offline real-model smoke checks
│   ├── release_bundle.py      # Verify or package the reviewed source list
│   ├── join_stratum_outputs.py    # Join per-stratum CSVs (crash recovery)
│   ├── rerun_failed_rows.py       # Rerun pipeline on failed rows only
│   ├── validation_tool.py         # Expert annotation & metrics
│   ├── error_analysis.py          # Detailed error analysis
│   ├── revalidate_discrepancies.py # Re-review discrepancies (post fine-tuning)
│   └── prompt_optimizer.py        # LLM-based prompt improvement
├── README.md                  # This file
├── model/README.txt           # Model provisioning notes, no weights
├── data/                      # Fictional template and smoke fixtures only
├── output/example_results.csv # Hand-written illustration, not a model run
└── finetuning/                # Fine-tuning pipeline
    ├── README.md              # Fine-tuning documentation
    ├── prepare_training_data.py  # Convert annotations to training format
    └── train_lora.py          # LoRA / QLoRA training script
```

## Setup

### 1. Environment Setup

The candidate environment targets Linux and NVIDIA H100; it pins direct inference
packages, not every transitive dependency. It is not the original study environment.
For disconnected Acamedic nodes use the [offline runbook](docs/ACAMEDIC.md)
instead of this channel-based installation command.

```bash
bash setup_environment.sh
conda activate sampo
```

The installer refuses to modify an existing environment. To choose a fresh name:

```bash
ENVIRONMENT_NAME=sampo-clean bash setup_environment.sh
```

Installation requires approved package access (or separately provisioned offline
packages). Inference uses local model files. Fine-tuning and Jupyter are optional
and not installed by this script; see the release-readiness notes before using the
older training guides. The dated setup scripts are private provenance copies.

### 2. GPU compatibility

The driver must support the selected PyTorch CUDA runtime; do not match the runtime
blindly to the maximum CUDA version displayed by `nvidia-smi`. The H100 compilation
architecture is `9.0` for Torch and `90` for FLASH_ATTENTION_CUDA_ARCHS.

### 3. Verify GPU

```bash
bash diagnose_gpu.sh
```

### 4. Upload Model

Place gpt-oss-20b model files in the `./model/` directory:

```
model/
├── config.json
├── tokenizer.json
├── tokenizer_config.json
├── special_tokens_map.json
├── model.safetensors (or pytorch_model.bin)
└── ... (other model files)
```

Or pass `--model-path /secure/models/gpt-oss-20b` at runtime. For a different
default in a development checkout, adjust `config.py`:

```python
MODEL_PATH = "./model"  # Relative path (default)
MODEL_PATH = "/absolute/path/to/gpt-oss-20b"  # Absolute path
```

## Configuration

Edit `config.py` to define your extraction entities:

### Entity Types

| Type | Description | Output | Example |
|------|-------------|--------|---------|
| `binary` | Presence/absence | 0, 1, or null | Symptom present? |
| `numeric` | Extract a number | Float or null | Apgar score |
| `categorical` | Multi-class | Category code or null | Stroke type |
| `binary_with_severity` | Presence + severity when present | 0/1 + severity 1/2 or null | Symptom + mild/severe |

### Example Configuration

```python
ENTITIES = [
    "seizure",          # Binary example
    "apgar_1",          # Numeric example
    "infarct_type",     # Categorical example
    # "menopause_symptom",  # Separate adult use case, not for the neonatal cohort
]

ENTITY_DEFINITIONS = {
    # BINARY: Presence/absence (0 or 1)
    "seizure": {
        "type": "binary",
        "description": (
            "Brain-originating seizure ('aivoperäinen kohtausoire'). "
            "Include epileptic-type events: 'kohtaukset', 'epileptiset kohtaukset', 'purkaukset'. "
            "EEG confirmation not required. Must be connected to current healthcare event. "
            "Exclude non-epileptic movements (jitteriness) or unrelated past events."
        ),
        "allow_null": False,
    },
    # NUMERIC: Extract a number
    "apgar_1": {
        "type": "numeric",
        "description": (
            "1-minute Apgar score. "
            "If notation like 'x/y' is used, use the first value (x). "
            "Only extract explicitly stated values."
        ),
        "valid_range": [0, 10],  # Optional validation
        "allow_null": True,
    },
    # CATEGORICAL: Multi-class classification
    "infarct_type": {
        "type": "categorical",
        "description": (
            "Type of neonatal stroke. Classify based on imaging or diagnosis: "
            "1 = AIS (arterial ischemic stroke), "
            "2 = HS (hemorrhagic stroke), "
            "3 = CSVT (cerebral sinovenous thrombosis), "
            "4 = PVI (periventricular venous infarction)."
        ),
        "categories": {
            1: "AIS (arterial ischemic stroke)",
            2: "HS (hemorrhagic stroke)",
            3: "CSVT (cerebral sinovenous thrombosis)",
            4: "PVI (periventricular venous infarction)",
        },
        "allow_null": False,
    },
    # BINARY WITH SEVERITY: Presence + mild/severe when present
    "menopause_symptom": {
        "type": "binary_with_severity",
        "description": "Menopause-related symptoms (hot flashes, night sweats, etc.)...",
        "severity_categories": {1: "mild", 2: "severe"},
        "severity_guidance": "MILD: minor impact. SEVERE: significant impact, frequent, disruptive.",
        "allow_null": False,
    },
}
```

### Processing Parameters

```python
BATCH_SIZE = 1          # Reduce for long texts, increase for short
MAX_NEW_TOKENS = 500    # Max tokens in LLM response
MAX_RETRIES = 30        # Maximum generation rounds
MAX_FAILED_IN_ROW = 10  # Stop after consecutive rounds without progress
TEMPERATURE_START = 0.60
TEMPERATURE_END = 0.60  # Set same as start for single run
RETRY_TEMPERATURE_ESCALATION = False  # Fixed-temperature retries by default
CUDA_ARCH = "90"        # GPU architecture
```

## Input Data

Create a CSV file with these columns:

| Column | Description |
|--------|-------------|
| `date` | Record date |
| `patient_id` | Patient identifier |
| `text` | Clinical text to analyze |

Place at `./data/input_records.csv` or update `INPUT_CSV_PATH` in config.

### Preprocessing (Deduplication, Column Mapping & Stratification)

Use `preprocess_input.py` to prepare input data. It performs (in order):

1. **Column mapping** – Map source columns to patient_id, date, text
2. **Paragraph deduplication** – Removes duplicate/similar paragraphs before inference
3. **Stratification** – Assigns text_length, stratum, and batch_size based on deduplicated text length

Deduplication must run before stratification so batch-size assignment reflects the actual text length processed by the pipeline.

```bash
# Map columns and add stratification (H100 defaults: max>10k:1, very_long 5k-10k:5, long 2k-5k:10, medium 900-2k:30, short 0-899:40)
python preprocess_input.py -i source.csv -o data/input_records.csv

# Custom column names
python preprocess_input.py -i source.csv -o data/input_records.csv \
    --patient-id-col subject_id --date-col encounter_date --text-col clinical_note

# Custom stratum rules: max_len:name:batch (e.g. 10000:long:5,5000:medium:20,1000:short:50)
python preprocess_input.py -i source.csv -o data/input_records.csv \
    --stratum-rules "6000:long:10,2000:medium:30,900:short:40"

# TF-IDF deduplication instead of overlap (for newline-separated paragraphs)
python preprocess_input.py -i source.csv -o data/input_records.csv --dedup-method tfidf

# Custom segment delimiter for overlap method (default "||"; use "space_pipe" for " | | ")
python preprocess_input.py -i source.csv -o data/input_records.csv \
    --segment-delimiter "space_pipe"

# Custom similarity threshold for TF-IDF (default 0.7)
python preprocess_input.py -i source.csv -o data/input_records.csv \
    --dedup-method tfidf --similarity-threshold 0.85

# Create 300-record sample for initial fine-tuning (100-500 recommended)
python preprocess_input.py -i source.csv -o data/finetuning_sample.csv --sample 300 --seed 42

# Stratified sample (proportional to text-length strata)
python preprocess_input.py -i source.csv -o data/finetuning_sample.csv --sample 300 --stratified-sample
```

Output includes deduplicated text, `text_length`, `text_length_stratum`, and `batch_size`. Text preprocessing (dedup, stratification) is done only in preprocess_input.py; the pipeline uses input as-is. Configure `BATCH_SIZE_BY_STRATUM` in config.py.

**Per-stratum output (crash recovery)**: Set `SAVE_PER_STRATUM = True` in config.py to save separate CSVs per text-length stratum. If the run is interrupted, completed stratum files are preserved. Join them later:
```bash
python tools/join_stratum_outputs.py -d output/ -t TIMESTAMP --temp 60 -o output/combined_temp60.csv
```
The join checks the expected nonempty strata and row counts from the run manifest.
Use `--allow-partial` only for deliberately incomplete recovery, never for analysis.

**Rerun failed rows**: After a pipeline run, some entity extractions may have `failed` status. Rerun only those failures, preserving successful values and valid clinical nulls. Historical files without statuses require an explicit `--legacy-null-as-failure` decision:
```bash
python tools/rerun_failed_rows.py -i output/combined_temp60.csv -o output/results_rerun.csv
python tools/rerun_failed_rows.py -i output/combined_temp60.csv -e seizure  # One entity only
```

### Example

```csv
date,patient_id,text
2000-01-01,SYNTHETIC_N1,"Fictional example only. Apgar 7/9. MRI confirms arterial ischemic stroke."
2000-01-02,SYNTHETIC_N2,"Fictional example only. MRI confirms periventricular venous infarction."
```

## Usage

### Run Pipeline

```bash
conda activate sampo
python gpt_oss_pipeline.py
```

### Output Columns

For each entity, the pipeline creates:

| Column | Description |
|--------|-------------|
| `{entity}_status` | `success`, `not_documented` (validated null), or `failed` |
| `{entity}_value` | Extracted value (number, code, or null) |
| `{entity}_summary` | LLM rationale for the extraction |
| `{entity}_label` | Human-readable label (categorical only) |
| `{entity}_severity` | Severity code 1 or 2 when present (binary_with_severity only) |
| `{entity}_severity_label` | "mild" or "severe" (binary_with_severity only) |

## Clinical Validation Tool

### Annotation

Clinical experts can annotate LLM outputs with ground truth values:

```bash
python tools/validation_tool.py annotate \
    --input output/results.csv \
    --output output/annotated.csv
```

**Features:**
- Displays clinical text and LLM predictions
- Type-aware input (binary: 0/1, numeric: any number, categorical: valid codes, binary_with_severity: 0/1 + mild/severe when present)
- Auto-saves progress after each record
- Navigate forward/backward, skip, or quit anytime

### Performance Metrics

Calculate metrics from annotated data:

```bash
python tools/validation_tool.py metrics \
    --input output/annotated.csv \
    --output-dir ./validation_reports
```

**Metrics by Type:**

| Type | Metrics |
|------|---------|
| Binary | Accuracy, Precision, Recall, F1, Cohen's Kappa, Confusion Matrix |
| Numeric | MAE, RMSE, Exact Match %, Within ±1 %, Correlation |
| Categorical | Accuracy, F1 (macro/weighted), Per-class P/R/F1, Kappa, Confusion Matrix |
| Binary with Severity | Binary metrics + Severity accuracy/F1 on positive cases only |

### Example Workflow

```bash
# 1. Run extraction pipeline
python gpt_oss_pipeline.py

# 2. Clinical expert annotates
python tools/validation_tool.py annotate \
    --input output/20250123_results_temp50.csv \
    --output output/annotated.csv

# 3. Calculate performance
python tools/validation_tool.py metrics \
    --input output/annotated.csv
```

The [illustrative output](output/example_results.csv) uses fictional inputs and
hand-written values, not model predictions. These tools do not reproduce the
patient-level statistical analyses in the manuscript.

## Error Analysis Tool

Detailed analysis of prediction errors to guide prompt optimization.

### Usage

```bash
# Binary classification errors
python tools/error_analysis.py --input output/annotated.csv --entity seizure --type binary

# Numeric extraction errors
python tools/error_analysis.py --input output/annotated.csv --entity apgar_1 --type numeric

# Categorical classification with rare class focus
python tools/error_analysis.py --input output/annotated.csv --entity infarct_type --type categorical \
    --focus-rare --categories "1:AIS,2:HS,3:CSVT,4:PVI"

# Binary with severity (presence + mild/severe)
python tools/error_analysis.py --input output/annotated.csv --entity menopause_symptom --type binary_with_severity

# Generate error log file with full texts
python tools/error_analysis.py --input output/annotated.csv --entity infarct_type --type categorical \
    --output-log errors.log
```

### Options

| Option | Description |
|--------|-------------|
| `--input`, `-i` | Input CSV with predictions and ground truth |
| `--entity`, `-e` | Entity name to analyze |
| `--type`, `-t` | Entity type: `binary`, `numeric`, `categorical`, or `binary_with_severity` |
| `--focus-rare`, `-r` | Focus on rare classes (categorical only) |
| `--rare-threshold` | Threshold for rare class (default: 10) |
| `--samples`, `-s` | Sample texts to show per error type (default: 3) |
| `--categories`, `-c` | Category labels as `code:label,code:label` |
| `--severity-categories` | Severity labels for binary_with_severity (default: 1:mild,2:severe) |
| `--output-log`, `-o` | Save full error texts to log file |
| `--extract-terms` | Extract key clinical terms from errors |

### Output

- Confusion matrix and per-class metrics
- Error pattern analysis (which categories are confused)
- For **binary_with_severity**: Binary presence analysis (FP/FN) plus severity confusion analysis (mild vs severe on positive cases)
- Actionable insights for prompt improvement
- Optional: Full-text log file for manual review

---

## Revalidate Discrepancies

Use after fine-tuning to re-review cases where the model prediction differs from the ground truth. Aims to correct annotation errors and reconsider labels when the model might be correct.

```bash
# Revalidate one entity
python tools/revalidate_discrepancies.py --input output/annotated.csv --entity menopause_symptom

# Save to new file
python tools/revalidate_discrepancies.py -i output/annotated.csv -e infarct_type -o output/annotated_revalidated.csv

# Also review agreeing cases (pred == gt) for full label verification
python tools/revalidate_discrepancies.py -i output/annotated.csv -e menopause_symptom --review-all

# Revalidate all entities with discrepancies
python tools/revalidate_discrepancies.py -i output/annotated.csv
```

**Options:** `[k]` Keep label, `[p]` Use model prediction, `[c]` Enter different value, `[b]` Back, `[q]` Save & quit.

---

## Prompt Optimizer

Uses the LLM to analyze errors and suggest prompt improvements. Supports all entity types: binary, numeric, categorical, and binary_with_severity.

### Usage

```bash
# Categorical entity
python tools/prompt_optimizer.py --error-log errors.log --entity infarct_type

# Binary with severity (e.g. menopause symptom)
python tools/prompt_optimizer.py --error-log errors.log --entity menopause_symptom --output recs.txt

# Save to file
python tools/prompt_optimizer.py --error-log errors.log --entity infarct_type --output improvements.txt
```

### Output Format

The tool generates output based on entity type:

1. **Overall improvement**: Sentences to add to the general rules section (all types)
2. **Category-specific improvements**: (categorical) One sentence per confusion pair
3. **Severity-specific improvements**: (binary_with_severity) Sentences to add to severity_guidance for mild vs severe confusion
4. **Binary/numeric**: Overall improvement only; no category structure

Review proposals with a domain expert and evaluate on independent data.

For **binary_with_severity**, the output includes a "SEVERITY-SPECIFIC IMPROVEMENTS (add to severity_guidance)" section with suggested sentences to reduce mild/severe misclassifications.

### Workflow

```bash
# 1. Run pipeline
python gpt_oss_pipeline.py

# 2. Annotate results
python tools/validation_tool.py annotate --input output/results.csv --output output/annotated.csv

# 3. Analyze errors and generate log
python tools/error_analysis.py --input output/annotated.csv --entity infarct_type \
    --type categorical --output-log errors.log

# For binary_with_severity:
python tools/error_analysis.py --input output/annotated.csv --entity menopause_symptom \
    --type binary_with_severity --output-log errors.log

# 4. Get prompt improvement suggestions
python tools/prompt_optimizer.py --error-log errors.log --entity infarct_type
python tools/prompt_optimizer.py --error-log errors.log --entity menopause_symptom --output recs.txt

# 5. Update config.py with suggested improvements, then repeat
```

---

## Troubleshooting

### Line Ending Errors

```bash
sed -i 's/\r$//' *.sh
```

### CUDA Not Finding GPU

Run `bash diagnose_gpu.sh` and check driver/runtime compatibility. Do not repair a
working environment by blindly reinstalling a different Torch/CUDA stack; create
and validate a new environment. See the release-readiness notes.

### Out of Memory

Reduce `BATCH_SIZE` and the per-stratum batch sizes in `config.py`; check input token
lengths and model loading/quantisation behaviour in the target environment.

## Fine-Tuning

This optional development workflow requires a separately provisioned training
environment. It was not used in the study and is not part of the Acamedic smoke test.

See the [fine-tuning guide](finetuning/README.md) and [development workflow](docs/FINE_TUNING_WORKFLOW.md).

### Quick Start

```bash
conda activate sampo-training  # example name for the separate environment
cd finetuning

# 1. Prepare training data from annotations
python prepare_training_data.py \
    --input ../output/annotated.csv \
    --entity infarct_type \
    --test-split 0.2

# 2. Train with LoRA (recommended)
python train_lora.py \
    --train-data infarct_type_train.jsonl \
    --eval-data infarct_type_test.jsonl \
    --output-dir ./adapters/infarct_type \
    --epochs 3 \
    --lora-only
```

### Requirements

Fine-tuning dependencies are separate from the inference recipe. The development
guides are retained for reference; a compatible, pinned training stack has not yet
been validated for this release. Do not add unpinned training packages to the
inference environment. See [release readiness](docs/RELEASE_READINESS.md).

---

## Version

Release-preparation working tree based on v2.3. No new release tag has been created.
See [release readiness](docs/RELEASE_READINESS.md) and
[validation results](docs/VALIDATION.md) before distribution.
