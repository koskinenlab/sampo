# Release candidate validation — 2026-12-22

**Passed:** local synthetic tests and a standalone Acamedic GPU inference check.
**Optional, not run:** end-to-end GPU extraction with either engine in this export.

## Acamedic runtime check

On 22 December 2026 the operator reported that the nine direct versions in
[`environment.yml`](../environment.yml) matched and a CUDA matrix calculation
passed on an NVIDIA H100 NVL. The local gpt-oss-20b checkpoint loaded with
all model parameters on CUDA. It generated `4` for `2 + 2` using greedy
decoding. The prompt contained no patient data.

Transformers fell back to BF16 dequantization. This run did not test native
MXFP4 inference. Allow for the higher memory use of BF16 when sizing batches.

This standalone check used the model loader settings, not SAMPO extraction
code. It did not verify a clean install from the YAML, identify the weight
revision or produce a build-linked `report.json`. The result supports the
runtime handoff, not certification of either pipeline.

## Local synthetic and packaging checks

- 32 tests passed with `python -B -m unittest discover -s tests -v`. Coverage
  includes both engines, token budgets, prompt identity, retry limits, three
  independent null confirmations, JSON validation, adapter failures, strata,
  source-temperature recovery and preservation of successful and null cells.
- The smoke harness tests use simulated generation and local fictional CSVs.
  They exercise both engines, optional profiles, wrong schemas, missing
  devices, independent failure reporting and exclusion of record content from
  the report. Mocked success reports are temporary and never release evidence.
- Negative control: the real smoke CLI with CUDA hidden and no checkpoint
  exited 1, reported a failed preflight and marked both checks `not_run`.
  This expected refusal is not a real-model test.
- All 17 Python files compiled; all 13 command-line entry points accepted
  `--help`. Both shell scripts passed Bash syntax checks under Git for Windows.
- Citation and environment YAML parsed. Author order, five ORCID check digits,
  MIT notice, internal Markdown links and `git diff --check` were checked.
  These are targeted metadata checks, not full CFF schema certification.
- The source export test checks the explicit 38-file list, excludes the
  development history and private material, verifies the extracted manifest,
  and rejects changed source or substituted CSV fixtures.

## Local test environment and limits

Local tests ran on Windows with Python 3.12.4, Torch 2.4.1+cu124, transformers 4.45.1,
pandas 2.2.2, pydantic 2.13.3 and scikit-learn 1.4.2. This is a local test
environment, **not** the candidate Linux inference environment or the study runtime.
Intentional failure cases log unresolved extractions. A local-only comparison
can emit a Python escape warning while parsing the private original. The public
test independently pins the prompt and definition fingerprint.

No clinical accuracy assessment, training, study replication or historical
Git audit was performed. The optional legacy DeepSeek and MedGemma profiles
and the adult extension were not tested with real weights. The
[Acamedic runbook](ACAMEDIC.md) describes the optional pipeline tests and
how to interpret their results.