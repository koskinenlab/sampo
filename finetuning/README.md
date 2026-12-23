# SAMPO fine-tuning (experimental)

These scripts prepare annotated examples and train a per-entity adapter for
gpt-oss-20b. This is a development workflow, not a validated training recipe
or a method evaluated by the manuscript. See the [end-to-end workflow](../docs/FINE_TUNING_WORKFLOW.md)
and [release limitations](../docs/RELEASE_READINESS.md).

## Separate environments

- **Base inference:** `bash setup_environment.sh` creates the Linux `sampo`
  inference environment by default. It rejects the fine-tuning option. Do not
  install training packages into this environment.
- **Training and adapter evaluation:** provision a separate environment (called
  `sampo-training` below). Include the pipeline dependencies, a compatible
  NVIDIA driver and CUDA-enabled PyTorch with bf16 support, `numpy`, `pandas`,
  `transformers`, `accelerate`, `peft`, `trl`, `datasets` and a compatible
  `pyarrow`. Quantized training also requires a compatible `bitsandbytes` build.
  The installer does not create this environment. Pin and test the combination
  with the actual local model, tokenizer, GPU and adapter before using it.

Use approved local model files only. Keep source data, annotations, JSONL,
console output, checkpoints and adapters in protected storage. Preparation
prints example text by default; the examples below use `--show-samples 0`.

## Workflow

### 1. Annotate development records

Run commands from the repository root. Reserve an independently labelled,
patient-disjoint test set **before** sampling, annotation for development or
tuning. For example, with `ENTITY_LORA_ADAPTERS = {}` in `config.py`, extract
one of the default neonatal entities from a development sample:

```bash
conda activate sampo
python preprocess_input.py -i development.csv -o data/finetuning_sample.csv --sample 300 --seed 42
python gpt_oss_pipeline.py --model-path ./model --entities seizure \
    --input data/finetuning_sample.csv --output-name results.csv
python tools/validation_tool.py annotate \
    --input output/results.csv \
    --output output/annotated.csv
```

Review `seizure_status` alongside the prediction. Neither a failed extraction
nor a confirmed null is a negative label. Annotation after seeing predictions
is for development, not independent evaluation.

### 2. Prepare training data

Switch to the separately provisioned environment. The example expects `text`
and `seizure_ground_truth`. Change the entity consistently for other tasks.

```bash
conda activate sampo-training
python finetuning/prepare_training_data.py \
    --input output/annotated.csv --entity seizure \
    --test-split 0.2 --show-samples 0 \
    --output finetuning/seizure.jsonl
```

This creates `finetuning/seizure_train.jsonl` and `finetuning/seizure_test.jsonl`.
The split shuffles **examples**, not patients. Treat the second file as a
development subset only. For a patient-grouped split, partition the CSV by
patient first, then convert each partition separately without `--test-split`.
Check the generated files, class counts, skipped labels and truncation before training.

### 3. Train

This example explicitly requests LoRA and a small batch. It is not a benchmark.

```bash
python finetuning/train_lora.py --model-path ./model \
    --train-data finetuning/seizure_train.jsonl \
    --eval-data finetuning/seizure_test.jsonl \
    --output-dir ./finetuning/adapters/seizure \
    --epochs 2 --batch-size 1 --learning-rate 5e-5 --lora-only
```

`--lora-only` requests bf16 loading without bitsandbytes quantization. Omitting
it selects the quantized path (4-bit, or 8-bit with `--use-8bit`). Verify the
actual loading mode and memory use; the model's own quantization and installed
software can affect compatibility.

### 4. Evaluate the adapter

The pipeline already loads per-entity adapters. Set this mapping in `config.py`:

```python
ENTITY_LORA_ADAPTERS = {"seizure": "./finetuning/adapters/seizure"}
```

Use an environment with `peft` and the inference dependencies. Verify that the
intended adapter actually loads; a configuration entry alone is not evidence.
Compare against `ENTITY_LORA_ADAPTERS = {}` on the same held-out records with
otherwise identical settings. Report failed extractions and coverage alongside
metrics. Restore the empty mapping for base inference.

## Training Data Format

The `prepare_training_data.py` script converts annotated CSV to JSONL:

```json
{
    "instruction": "Classify the stroke type: 1=AIS, 2=HS, 3=CSVT, 4=PVI...",
    "input": "<clinical text>",
    "output": "2"
}
```

### Output Formats

| Format | Example | Use Case |
|--------|---------|----------|
| `minimal` | `"2"` | Categorical, binary |
| `labeled` | `"2 (HS)"` | More readable |
| `json` | `{"value": 2, "summary": "..."}` | JSON-encoded target string |

The training instruction and inference prompt are different. Inspect the
instruction/target pair: selecting `json` changes the target, not the instruction.
For the optional `binary_with_severity` task, positive examples require a
severity label. JSON targets can reuse a non-placeholder base summary when the
prediction matches the annotation (including severity when available); otherwise
they use generic text. Other entity types use generated summary templates.
Neither source provides independently verified evidence.

## Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--lora-only` | off | Request bf16 LoRA without bitsandbytes |
| `--epochs` | 3 | Number of training epochs |
| `--batch-size` | 4 | With `--lora-only`, the script changes 4 to 8, even if explicitly supplied |
| `--gradient-accumulation` | 4 | Gradient accumulation steps |
| `--learning-rate` | 2e-4 | Learning rate |
| `--max-seq-length` | 2048 | Maximum sequence length |
| `--lora-dropout` | 0.1 | LoRA dropout probability |

Choose hyperparameters using development data only. Record the package versions,
model and adapter identities, split, training settings and inference configuration.

## Troubleshooting

- **Memory pressure:** try a smaller per-device batch. Check for loss of
  evidence or target tokens before reducing `--max-seq-length`.
- **Repeated predictions or invalid summaries:** check class distribution,
  annotation quality, truncation and prompt/target alignment. Inference retries
  use a fixed temperature by default; they cannot validate clinical correctness.
- **Import or CUDA errors:** check `datasets`/`pyarrow`, `trl`/`transformers`,
  and the CUDA runtime against the training environment. Test `--lora-only`
  if quantization is not required. Do not change the inference environment.
