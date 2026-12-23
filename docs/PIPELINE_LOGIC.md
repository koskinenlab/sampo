# SAMPO extraction pipeline

This guide describes the maintained `gpt_oss_pipeline.py` and its settings in
`config.py`, not the historical study protocol. See [release readiness](RELEASE_READINESS.md)
for the scope of validation. A successful extraction means the response passed
the pipeline's checks, not that the clinical interpretation is correct.

## Run inference

From the repository root, with the inference environment and an approved local
gpt-oss-20b model and tokenizer available:

```bash
conda activate sampo
python preprocess_input.py -i source.csv -o data/input_records.csv
python gpt_oss_pipeline.py --model-path ./model \
    --input data/input_records.csv --output-dir output \
    --entities seizure apgar_1 infarct_type
```

`--model-path` overrides `MODEL_PATH`. Use a protected output directory.
Results include source text and generated summaries. `--output-name results.csv`
selects a new filename within that directory for a single temperature; use a
different name for each run.

## Select entities

The default `ENTITIES` list contains only the three neonatal examples:

| Entity | Type | Accepted values | `allow_null` |
|---|---|---|---|
| `seizure` | Binary | 0 or 1 | `False` |
| `apgar_1` | Numeric | Integer from 0 through 10, or confirmed null | `True` |
| `infarct_type` | Categorical | 1 = AIS, 2 = HS, 3 = CSVT, 4 = PVI | `False` |

Use `--entities` to choose an appropriate subset. `infarct_type` requires a
category and has no “none of the above” code. Do not run it on general records.
`menopause_symptom` is a later, optional `binary_with_severity` example. Select
it explicitly **instead of** the neonatal tasks for a suitable input. Its
positive responses require severity 1 (mild) or 2 (severe); absence has no
severity. This extension was not evaluated by the manuscript.

## Prepare and batch records

`preprocess_input.py` maps `patient_id`, `date` and `text`, deduplicates text,
then derives `text_length`, `text_length_stratum` and `batch_size`. The pipeline
does not repeat deduplication. It requires nonempty text, recomputes character
length and sorts longest first. Keep a unique record ID for reconciliation;
output order need not match input order.

| Default stratum | Characters after preprocessing | Example batch size |
|---|---:|---:|
| `max` | 10,001–1,000,000 | 1 |
| `very_long` | 5,000–10,000 | 5 |
| `long` | 2,000–4,999 | 10 |
| `medium` | 900–1,999 | 30 |
| `short` | 1–899 | 40 |

These batch sizes are starting values, not GPU memory guarantees. Without
strata, the fallback is `BATCH_SIZE = 1`. Before loading the model, both modes
check that every supplied `text_length_stratum` is populated and listed in
`BATCH_SIZE_BY_STRATUM`. Missing or unknown labels are rejected. A supplied
`batch_size` column takes precedence over the mapping and must contain one
consistent positive integer per stratum. Match custom preprocessing rules to
the configuration and check the CSV when changing batch sizes.

- **Default (`SAVE_PER_STRATUM = False`):** the pipeline processes one entity
  at a time, grouping by stratum when available, and writes a combined CSV.
- **Per-stratum output:** with strata and `SAVE_PER_STRATUM = True`, it
  processes all selected entities for a stratum before saving its file.
  It also writes the combined CSV after completing all strata.

## Generate, validate and retry

Each entity gets a separate prompt based on its description, type, allowed
values and null policy. `ENTITY_LORA_ADAPTERS = {}` selects the base model;
[adapter experiments](FINE_TUNING_WORKFLOW.md) require a separate environment.

1. Check the complete tokenized prompt and reserve room for up to
   `MAX_NEW_TOKENS = 500`. Overlength inputs stop the run instead of silently
   losing the end of the record. Generate for pending records only.
   Decode the new tokens and look for a JSON object with `value` and `summary`.
2. Check the value against the entity rules. Summaries must contain at least
   five characters after trimming and pass placeholder checks. These checks
   cannot establish whether the summary is supported by the record.
3. Accept a valid non-null value. If `allow_null=True`, require three fresh
   validated null responses before accepting a null. Each counts as progress.
   A mandatory entity rejects null; it can still fail to produce a value.
4. Keep invalid responses pending. From round three, syntax repair can drop
   a trailing comma in the current JSON response. A null counts only once per
   fresh generation; previous candidates are not recycled. Runtime failures
   such as an out-of-memory error stop the run; do not use an incomplete CSV.
5. Stop generation when all items resolve, after `MAX_FAILED_IN_ROW = 10`
   consecutive iterations without progress, or at `MAX_RETRIES = 30` total
   iterations, including the first. The no-progress limit also applies to
   mandatory values (`allow_null=False`). Unresolved items are `failed`.

### Temperature and optional correction

The default is one run at `TEMPERATURE_START = TEMPERATURE_END = 0.60`.
Use `--temperature 0.60` to override the configured range for a single run.
`RETRY_TEMPERATURE_ESCALATION = False` keeps the requested temperature fixed
across retries. Sampling still varies. Increasing `TEMPERATURE_END` schedules
separate runs using `TEMPERATURE_INCREMENT`; it does not enable escalation.
Opt-in escalation applies to retries for mandatory values and starts at the
requested temperature.

`AUTO_CORRECT_DISCORDANCE = False` disables automatic category changes by
default. If enabled, a separate model pass can replace a categorical value
based on its generated summary. This is not an independent review of the
source record. Record whether it was enabled when comparing runs.

## Interpret the CSV

The combined file is `output/<timestamp>_results_sampo_temp60.csv` at the
default temperature, unless overridden. `requested_temperature` and
`retry_temperature_policy` (`fixed` or `escalate`) describe the run.
Each selected entity has `{entity}_status`, `{entity}_value` and
`{entity}_summary`. Categorical entities add `{entity}_label`; severity tasks
add `{entity}_severity` and `{entity}_severity_label`.

Read the status **before** interpreting a blank value:

| Status | Meaning |
|---|---|
| `success` | A non-null value passed the checks. Binary `0` is a value. |
| `not_documented` | A permitted null met the confirmation rule. It is not a negative prediction. |
| `failed` | No acceptable result was obtained. Review or rerun this entity for the record. |

Report failure and confirmed-null counts separately from scored predictions.
Do not infer either status from an empty value in an older file.

## Recover interrupted runs or failed extractions

Per-stratum files use `<timestamp>_stratum_<name>_temp60.csv` at the default
temperature. Keep the matching `<timestamp>_strata_temp60.json` manifest,
which records the expected counts, temperature and entities. Replace
`TIMESTAMP` with the complete prefix for one run. Select one temperature
explicitly (`--temp` uses hundredths):

```bash
python tools/join_stratum_outputs.py -d output -t TIMESTAMP --temp 60 \
    -o output/combined_temp60.csv
```

Joining checks the run's manifest for expected nonempty strata and row counts.
Only explicit `--allow-partial` permits missing strata or a missing manifest;
the tool marks such rows `partial_recovery`. It cannot recover unfinished strata.
Verify expected strata, row counts and unique record IDs against the original
input before treating a combined file as complete.

For completed output, rerun only `failed` entries, preserving successful values
and confirmed nulls. Use a new destination and match the original model,
adapter, entity definitions, single temperature and retry policy:

```bash
python tools/rerun_failed_rows.py --model-path ./model -i output/combined_temp60.csv \
    -o output/recovered.csv
```

Recovery uses the source file's single `requested_temperature` when available.
Use `--model-path` for a local checkpoint override and `--entity seizure` to
restrict recovery. For legacy files without status
columns, `--legacy-null-as-failure` explicitly assumes missing values are
failures and can replace legitimate nulls. Review those files first.
