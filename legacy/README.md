# Corrected legacy primary-cohort engine

SAMPO at the repository root is the maintained application. This directory holds
a **corrected-for-release** derivative of the original three-model binary engine.
It is not an unchanged executed snapshot and has not been shown to reproduce the
published results. The later presence/severity and fine-tuning features are not
part of this legacy engine.

In the manuscript this is `llm_engine-0_1.py` (Supplementary Methods §§S1–S6,
S10–S11). The four `symptom` targets are `hemiparesis` (manuscript:
hemiplegia), `headache`, `seizure` and `stroke`. Defaults are 0.50, 0.75,
1.00, 1.25 and 1.50, three repeats, at most 500 new tokens and 25 generation
rounds with a 10-round no-progress limit. See the [study mapping](../docs/RELEASE_READINESS.md)
for differences from SAMPO and the separate neonatal engine.

## Provenance

Source supplied by the authors: `Final_llm_engine-0_1.py`, header date 2025-12-05.
SHA-256 of the supplied bytes:
`40f30fe9b1f49a2a5b904314c5a02b94949ca2363ec939dc8a3d86a200b1a8c8`.
The local original is preserved in `no_release/Final_llm_engine-0_1.py` at the
repository root and ignored by Git; the entire `no_release/` directory is local-only.
Do not include it accidentally in a whole-folder ZIP. Preserve it in the private
study archive. Prompts and all six original target definitions are retained; the
four manuscript targets are selected by default. Extra targets are opt-in.

## Explicit changes from the supplied file

- Corrected paragraph-splitting indentation so long paragraphs are retained and
  short fragments are not duplicated. Empty TF-IDF vocabulary is handled.
  Already grouped paragraphs cannot be selected again for another group.
- Corrected the text-length column; removed the assumption of at least three rows.
- Replaced internal paths and notebook execution with a CLI and import-safe entry point.
- Reset the no-progress counter after progress, matching *consecutive* failures.
- Failed extractions are missing with `failed` status, not the original reversed
  tuple `("", 0)`. No missing-to-negative conversion is performed. The paper's
  primary analysis counted exhausted calls as negative.
- Reject inputs that exceed tokenizer or context limits, including space for
  generation, instead of silently truncating. Keep the clinical definitions intact.
- Added explicit repetitions (default three) and unique per-run, repeat/temperature
  output names. The supplied export had only one temperature sweep; historical
  repeat execution must be verified separately.
- Use left padding for all three decoder-only models. Decode generated tokens
  only, preventing prompt JSON from being mistaken for output.
- Removed clinical JSON console printing; report only package versions and selected
  runtime settings, not arbitrary tokenizer state or environment variables.
- Added optional seeding (unset by default), input validation and offline model loading.
- Torch compilation architecture uses `9.0`, not `90`; default hardware remains H100.

These fixes can change predictions and are not retrospective evidence about the
actual study runs. Before deposit, reconcile the supplied export with the executed
notebooks and outputs, especially preprocessing and downstream failure coding.
The source requests DeepSeek `float16` at load time despite `bfloat16` in its model
configuration. Do not equate checkpoint metadata with runtime tensor dtype.

## Execution

From the repository root in the appropriate model-specific environment:

```bash
python legacy/Final_llm_engine-0_1.py --help
python legacy/Final_llm_engine-0_1.py --model gpt-oss-20b \
  --model-path /secure/models/gpt-oss-20b --input /secure/data/records.csv \
  --output-dir /secure/results --text-column merkinnan_teksti
```

Model files and patient data are not distributed. CSV outputs retain input columns
and clinical text, including original text before deduplication. Store all outputs
in approved access-controlled locations. This is research software, not validated
clinical decision support.

The root environment is a candidate for current SAMPO/gpt-oss inference, not a
universal legacy lockfile. Historical notes specify transformers 4.55.2 for gpt-oss
and DeepSeek, and 4.50.0 plus flash-attn for medgemma. The actual compatible complete
stack must be validated per model. Fixed-temperature retries and model-specific
batch sizes/dtypes/attention choices are retained. Neonatal inference and the
publication's statistical analysis scripts are separate artefacts, not supplied by
this legacy file. See the [offline smoke procedure](../docs/ACAMEDIC.md).