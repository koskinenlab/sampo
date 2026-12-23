# SAMPO release scope — HUS / University of Helsinki

SAMPO is the maintained application. `legacy/` is a corrected derivative of the
primary-cohort engine, not an exact executed snapshot. The later presence/severity,
fine-tuning, stratified batching and prompt optimisation features must not be
represented as evaluated by the publication's results.

## Relationship to the manuscript

The manuscript's Supplementary Methods §§S1–S6 and S10–S11 describe two
historical inference engines. Neither path below is an archived study run.

- **Primary pediatric cohort:** `llm_engine-0_1.py` corresponds to the
  [corrected derivative](../legacy/README.md). The manuscript calls the broader
  `hemiparesis` target hemiplegia. Headache, seizure and stroke complete the four
  binary `symptom` targets. TF-IDF threshold 0.7; 25 generation rounds, stopping
  after 10 consecutive rounds without progress. The paper reports exhausted calls
  as negative (sensitivity analysis: missing). This release writes `failed` with
  an empty value, never an inferred negative.
- **Neonatal cohort:** the original `llm_engine-0_2.py` is not included.
  [SAMPO](../gpt_oss_pipeline.py) has related prompts and [definitions](../config.py)
  for seizure, one-minute Apgar (integer 0–10 or confirmed null), and mandatory
  four-class stroke subtype. Its `value` schema differs from `symptom`. The
  neonatal re-run used batch size 1 and limits 30/10; 50/50 was a later subtype
  recovery setting, not the main run. Recovery retained valid cells.
- **Sampling:** the primary study and neonatal re-run used three repeats at each
  of 0.50, 0.75, 1.00, 1.25 and 1.50, up to 500 new tokens, no fine-tuning.
  Legacy defaults to this grid. SAMPO defaults to one pass at 0.60 and takes
  preprocessed records as supplied. Per-stratum batching, adapter loading,
  temperature escalation and summary-based correction are not part of the
  reported study protocol. The smoke kit exercises one temperature only.
- The patient-level voting, uncertainty, review simulations, and statistical
  analysis scripts are not included. The helper metrics do not reproduce the
  paper. Clinical records cannot be distributed; access requests go to HUS or
  Findata, subject to applicable governance.

## Changes affecting results

- Save every entity in the default pipeline, not only the last entity.
- Honour the requested temperature. Retry escalation is opt-in, starts from the
  requested temperature, and is identified in CSV metadata.
- Add `*_status`: `success`, `not_documented` (validated clinical null), or `failed`.
  Consumers must not equate nulls with negatives. Old CSVs cannot be reliably
  classified by status retrospectively.
- Recover failures per entity, using unique row IDs, preserving successful values
  and clinical nulls, with temporary files under the selected protected destination.
- Repair malformed JSON without unsupported regular expressions; validate repaired
  values, reject nonfinite numbers/fractional category codes, and decode generated
  tokens only. These changes may affect outputs compared with earlier releases.
- Align examples with the configured stroke mapping: 1 AIS, 2 HS, 3 CSVT, 4 PVI.
  This is not a conversion of historical study outputs.
- Make root configuration imports reliable for helper scripts; use dotted Torch
  architecture format. Routine inference logs omit clinical JSON, summaries and
  exception text that may contain clinical content.
- Default entities are neonatal only. Enable menopause_symptom explicitly for
  the later use case; do not apply forced stroke classification to general records.
- Render the optional JSON null example with a single pair of braces; require
  three separate valid null generations. Reject ambiguous repairs, overlength
  prompts, invalid batch metadata and unavailable requested adapters. Count
  consecutive rounds without progress for mandatory as well as nullable targets.
  Summary-based categorical relabelling is opt-in. These changes can affect
  predictions and runtime; they do not change the historical evidence.

## Installation scope

`environment.yml` pins direct inference dependencies based on the neonatal post-run
capture. It is a **candidate**, not a solved lockfile or an exact historical
environment. The [Acamedic runtime check](VALIDATION.md) confirmed the direct
versions and standalone gpt-oss-20b inference on an H100 NVL using the BF16
fallback. It did not test native MXFP4, the installer or either extraction
pipeline. The short installer refuses to alter existing environments or global
Conda channels. It does not install Jupyter, audio/vision or training packages.

Fine-tuning remains optional/experimental. Existing fine-tuning guides describe
development workflows, not a separately tested release environment. Validate a separate
training environment and patient-disjoint evaluation before claiming performance.
The current random example split is not patient-grouped. Reannotation after seeing
predictions is not an independent reference-standard evaluation.

The driver must support the selected CUDA runtime; the CUDA maximum displayed by
`nvidia-smi` need not exactly match the PyTorch runtime. Model loading, quantisation
fallbacks and GPU memory requirements must be checked with the actual local model.

## Validation commands (repository root)

```bash
python -B -m unittest discover -s tests -v
python gpt_oss_pipeline.py --help
python legacy/Final_llm_engine-0_1.py --help
```

End-to-end GPU testing of the maintained and legacy pipelines is optional
and is not required for public release. The [Acamedic runbook](ACAMEDIC.md)
describes how to check extraction statuses and output structure with a local
model. CPU tests simulate generation. Neither test establishes clinical accuracy.

## Build a source candidate

Run `python -B tools/release_bundle.py --output-dir handoff` in a reviewed
working tree, with no existing ZIP or checksum at the destination. This includes
only the explicit text-file list in [the builder](../tools/release_bundle.py),
normalizes line endings to LF, checks the approved fictional CSV fingerprint
and verifies every ZIP entry. The source build ID is the SHA-256 of the
`SHA256SUMS` manifest. The detached `.zip.sha256` instead verifies the ZIP
as transferred. Verify both and rerun the tests from a fresh extraction.
After changing files, rebuild from the development tree, not a previously
verified extraction. Do not carry a stale generated manifest into a new release.

## Privacy and release gates

- Use the MIT [licence](../LICENSE) for the software. HUS / University of Helsinki
  should confirm the destination, citation, permissions and final release version.
  Model licences and data access are separate.
- Publish only the reviewed source export into a clean repository. Inspect the
  manifest and contents; histories from development repositories are not part of
  the export. Ignore rules do not untrack existing files or cleanse history.
- Outputs, rationales, error-analysis reports and training files can contain full
  clinical text. The application does not itself implement de-identification or
  access control. Interactive review intentionally displays clinical information.
- Development dashboards use external JavaScript and are excluded from the kit.
- Reconcile the original legacy export with actual run artefacts, including
  preprocessing and failure coding. Locate neonatal and revised statistical-analysis
  scripts before claiming full publication reproducibility.
- Produce a clean, approved release export, not a ZIP of this working directory.
  The private original and dated scripts are preserved in `no_release/` for provenance.
  This folder is ignored by Git and excluded from Git archives. Ordinary folder ZIPs
  do not honour these rules; explicitly omit `no_release/` and `.git/` when packaging.
- Record the tested environment, model identity and software version/tag
  before deposit. Distinguish standalone model inference from any optional
  pipeline tests in the [validation record](VALIDATION.md).