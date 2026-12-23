# SAMPO fine-tuning workflow (experimental)

This example trains a `seizure` adapter and compares it with the base model.
It is not a validated training environment, a reproduction of the manuscript
or evidence of improved performance. See [release readiness](RELEASE_READINESS.md)
and the [training reference](../finetuning/README.md).

Use the repository root as the working directory. Keep data, outputs, terminal
logs, reports, checkpoints and adapters in an approved, access-controlled
environment. The example filenames assume new outputs and a single temperature.

## 1. Prepare two environments

The Linux/NVIDIA inference installer creates `sampo` by default, refuses to
modify an existing environment and rejects the training option. With Conda and
approved package access, run once for a fresh environment:

```bash
bash setup_environment.sh
conda activate sampo
bash diagnose_gpu.sh
```

Supply the approved local gpt-oss-20b model and tokenizer under `./model`, or
use the same absolute local path throughout. GPU diagnostics do not test model
loading.

Provision **a separate experimental environment** (`sampo-training` in this
guide) for training and adapter evaluation. Include the inference dependencies,
CUDA-enabled PyTorch with bf16 support, `numpy`, `pandas`, `transformers`,
`accelerate`, `peft`, `trl`, `datasets` and compatible `pyarrow`. Quantized
training also needs `bitsandbytes`. Pin and test these together; the repository
does not provide a validated training lockfile. Do not add them to `sampo`.

## 2. Separate patients before preprocessing

Prepare `development.csv` and `evaluation.csv` with no patients in common.
Both need `patient_id`, `date`, `text` (or mapped equivalents) and a stable,
unique `record_id`. The evaluation file also needs independently assigned
`seizure_ground_truth` labels. Freeze these labels before seeing model outputs.
Keep evaluation patients out of prompt selection, tuning and checkpoint selection.

```bash
python preprocess_input.py -i development.csv -o data/development.csv
python preprocess_input.py -i evaluation.csv -o data/evaluation.csv
```

Check the mapped columns, deduplicated text, `text_length_stratum` and
`batch_size`. Keep extra columns: the pipeline uses the text for extraction
and carries record IDs and labels through to the result CSV.

## 3. Sample the development data

Sample from the original development source with the same preprocessing
settings. The size is illustrative. Add `--stratified-sample` for proportional
sampling by text-length stratum; this does not group records by patient.

```bash
python preprocess_input.py -i development.csv -o data/finetuning_sample.csv --sample 300 --seed 42
```

## 4. Extract one entity without an adapter

Set `ENTITY_LORA_ADAPTERS = {}` in `config.py`. The default entity list is
neonatal only; selecting `seizure` explicitly avoids running the other tasks.

```bash
python gpt_oss_pipeline.py --model-path ./model --entities seizure \
    --input data/finetuning_sample.csv --output-name results_base_sample.csv
```

## 5. Annotate the development sample

```bash
python tools/validation_tool.py annotate \
    --input output/results_base_sample.csv \
    --output output/annotated_sample.csv
```

The tool shows predictions, so these annotations are for development only.
Check `seizure_ground_truth` and the annotation coverage before conversion.

## 6. Prepare examples and train

```bash
conda activate sampo-training
python finetuning/prepare_training_data.py \
    --input output/annotated_sample.csv --entity seizure \
    --test-split 0.2 --show-samples 0 --output finetuning/seizure.jsonl
```

Inspect the generated files in protected storage. The script skips missing
labels and splits examples randomly, not by patient. Despite the filename,
`seizure_test.jsonl` is a **development** subset, not the independent evaluation
set. For patient-grouped development splits, convert separate patient partitions
without `--test-split`.

```bash
python finetuning/train_lora.py --model-path ./model \
    --train-data finetuning/seizure_train.jsonl \
    --eval-data finetuning/seizure_test.jsonl \
    --output-dir ./finetuning/adapters/seizure \
    --lora-only --batch-size 1 --epochs 2 --learning-rate 5e-5
```

These settings are examples, not performance recommendations. `--lora-only`
requests bf16 LoRA; omitting it selects quantized training. Verify model loading,
actual quantization, memory use, target formatting and adapter output locally.

## 7. Run both models on the held-out set

Use the **same** compatible environment with `peft`, model, prompts, input and
generation settings for both runs. Start with `ENTITY_LORA_ADAPTERS = {}`:

```bash
python gpt_oss_pipeline.py --model-path ./model --entities seizure \
    --input data/evaluation.csv --output-name evaluation_base.csv
```

Change only the adapter mapping in `config.py`:

```python
ENTITY_LORA_ADAPTERS = {"seizure": "./finetuning/adapters/seizure"}
```

```bash
python gpt_oss_pipeline.py --model-path ./model --entities seizure \
    --input data/evaluation.csv --output-name evaluation_adapter.csv
```

Confirm the intended adapter actually loaded. Do not label a run as adapted
based only on its filename or configured mapping.

## 8. Compare results and coverage

Verify that each evaluation `record_id` appears exactly once in each output
with the same reference label. Row order can change and text can repeat;
do not join on text or position.

```bash
python tools/validation_tool.py metrics --input output/evaluation_base.csv \
    --output-dir validation_reports/base
python tools/validation_tool.py metrics --input output/evaluation_adapter.csv \
    --output-dir validation_reports/adapter
```

Metrics use rows with both a label and a prediction. Report the total,
scored count, `failed` and `not_documented` counts for each run. If coverage
differs, also compare scores on the same paired records. A failed or
undocumented value is not a negative. Do not change evaluation labels in
response to predictions and then claim independent performance.

## 9. Optional full development run

For an approved larger experiment, keep the chosen mapping or reset it to `{}`
for the base model. `SAVE_PER_STRATUM = True` can preserve completed strata.

```bash
python gpt_oss_pipeline.py --model-path ./model --entities seizure \
    --input data/development.csv --output-name development_results.csv
```

This set includes training records and cannot estimate generalization. See
[pipeline logic](PIPELINE_LOGIC.md) for status-aware recovery, retry policy and
checks before combining stratum files.
