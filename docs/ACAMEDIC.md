# Optional two-engine GPU smoke test for HUS Acamedic

This end-to-end extraction test is optional for public release. The pass
criteria below apply only if you run it. The [validation record](VALIDATION.md)
describes the separate standalone model check completed for this release.

Use only the supplied fictional records. The checks establish that the local
model loads on CUDA and produces structurally usable outputs, not that predictions
are clinically correct or that the study can be reproduced. No patient data,
network connection or model download is needed.

## Prepare inside Acamedic

1. Transfer the reviewed ZIP and detached checksum by an approved route. Use a
   fresh, access-controlled directory on a Linux GPU node, not a shared login
   node. The H100 is the target. Substitute actual protected paths below.
2. Use an already provisioned environment with the site's approved dependencies
   and local checkpoint. `environment.yml` is a candidate for gpt-oss, not an
   offline installer or a tested lock. For native MXFP4, provision compatible
   Triton and kernels through the site administrator. If the model falls back
   to BF16, allow for higher GPU memory use and record the fallback. Do not run the
   channel-based installer or use externally hosted dashboards in Acamedic.
3. Use the same environment for both engines. The local model directory
   must include `config.json`, `tokenizer.json`, tokenizer settings, weights and
   any required index files. Do not copy weights into the release. Confirm the
   approved model identity locally. Configuration and tokenizer hashes identify
   those two files only, not the weights.

```bash
umask 077
sha256sum -c SAMPO-source.zip.sha256
unzip -n SAMPO-source.zip
cd SAMPO
sha256sum -c SHA256SUMS
sha256sum SHA256SUMS
conda activate sampo  # or the site's provisioned equivalent
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
python -B tools/release_bundle.py
python -B -m unittest discover -s tests -v
```

Stop on any failure. `sha256sum SHA256SUMS` must match the build SHA-256 printed
by the verification script and the value supplied by the sender. Do not edit
source, defaults or fixtures in place. For local troubleshooting only, run
`bash diagnose_gpu.sh` in the same environment. Its output includes local paths.

## Run gpt-oss-20b on both engines

Choose a **new** output directory for each invocation. A nonzero exit is a
failed check, even if a result file exists.

```bash
python -B tools/smoke_test.py \
  --model-path /secure/models/gpt-oss-20b \
  --output-dir /secure/sampo-check
```

The driver starts separate processes for maintained SAMPO (three neonatal
targets) and the corrected legacy engine (four pediatric targets). Each uses
two fictional records, one pass at temperature 1.00, fixed retries, no adapters
or category relabelling, and local files only. No study sweep is performed.
Both child processes check the loaded model family and CUDA placement. The
driver verifies row identity, required columns, nonempty summaries, temperature,
statuses, binary and subtype codes, labels, and Apgar range/null consistency.
`not_documented` is permitted only for Apgar; an entirely missing Apgar column
fails. No `failed` extraction is acceptable.

## Additional model profiles

Use the appropriate pre-provisioned environment for each model. In particular,
the legacy MedGemma profile needs compatible FlashAttention 2 support. See the
[legacy model notes](../legacy/README.md). Report each profile separately.
Checks not run are **not tested**.

```bash
python -B tools/smoke_test.py --model DeepSeek-R1-Distill-Qwen-32B \
  --model-path /secure/models/DeepSeek-R1-Distill-Qwen-32B --output-dir /secure/sampo-deepseek
python -B tools/smoke_test.py --model medgemma-27b-text-it \
  --model-path /secure/models/medgemma-27b-text-it --output-dir /secure/sampo-medgemma
```

To include the optional adult severity extension, use `--adult` on a new
gpt-oss run. It uses its own fixture and never runs the neonatal classifier.

## Interpret and return the result

Keep the entire run directory in Acamedic. Review only its top-level
`report.json` as a candidate for approved export. It contains UTC completion time, check outcomes,
model profile, build/config/tokenizer hashes, temperature, package versions and
GPU capability when available. It excludes row-level data, identifiers, text,
paths, hostnames and exception messages. Do not send console logs, CSVs,
`environment.json`, environment exports or diagnostics. Obtain site clearance
before returning even the summary; if not permitted, keep it inside Acamedic.

The gpt-oss-20b test passes only with exit code 0, a matching `build_sha256`,
the approved `model: gpt-oss-20b` and `passed` for `preflight`, `checks.maintained`,
`checks.legacy` and `result`. Missing, stale, failed or `not_run` results
do not count as a pass. On failure inspect the local `console.log` for the affected
case and check GPU allocation, CUDA libraries, model compatibility, memory and
output permissions. Use a new directory on retry and retain the failed run
locally per site policy.
