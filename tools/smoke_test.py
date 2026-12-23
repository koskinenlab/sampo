#!/usr/bin/env python
"""Offline, synthetic GPU checks. Only report.json is intended for export review."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config
from tools.release_bundle import build_id, digest

GPT = "gpt-oss-20b"
MODELS = (GPT, "DeepSeek-R1-Distill-Qwen-32B", "medgemma-27b-text-it")
CASES = {
    "maintained": ("synthetic_smoke.csv", ("seizure", "apgar_1", "infarct_type")),
    "legacy": ("synthetic_pediatric.csv", ("hemiparesis", "headache", "seizure", "stroke")),
    "adult": ("synthetic_adult.csv", ("menopause_symptom",)),
}
TEMPERATURE = 1.0


def check_frame(case, source, result):
    """Check the contract, not agreement with a clinical gold standard."""
    legacy = case == "legacy"
    if source.empty or source.patient_id.duplicated().any() or not source.patient_id.str.startswith("SYNTHETIC_", na=False).all():
        raise ValueError("Invalid synthetic fixture")
    if result.patient_id.duplicated().any() or set(result.patient_id) != set(source.patient_id):
        raise ValueError("Missing, duplicate or unexpected rows")
    original = "text_orig" if legacy else "text"
    if result.set_index("patient_id")[original].to_dict() != source.set_index("patient_id").text.to_dict():
        raise ValueError("Record identity mismatch")
    if legacy:
        if not result["repeat"].eq(1).all() or not result.temperature.eq(TEMPERATURE).all():
            raise ValueError("Wrong legacy sweep")
    elif not result.requested_temperature.eq(TEMPERATURE).all() or not result.retry_temperature_policy.eq("fixed").all():
        raise ValueError("Wrong sampling settings")
    for entity in CASES[case][1]:
        status = result[entity + "_status"]
        value = result[entity + ("_symptom" if legacy else "_value")]
        summary = result[entity + "_summary"]
        if not summary.map(lambda s: isinstance(s, str) and bool(s.strip())).all():
            raise ValueError("Missing summary")
        if pd.api.types.is_bool_dtype(value):
            raise ValueError("Boolean instead of numeric result")
        if entity == "apgar_1":
            valid = (status.eq("success") & value.isin(range(11))) | (status.eq("not_documented") & value.isna())
            if not valid.all() or not status.eq("success").any():
                raise ValueError("Invalid or entirely missing Apgar output")
            continue
        if not status.eq("success").all():
            raise ValueError("Mandatory output failed")
        if entity == "infarct_type":
            labels = config.ENTITY_DEFINITIONS[entity]["categories"]
            if not value.isin(labels).all() or not value.map(labels).eq(result[entity + "_label"]).all():
                raise ValueError("Invalid subtype or label")
        elif not value.isin([0, 1]).all():
            raise ValueError("Nonbinary output")
        if entity == "menopause_symptom":
            severity = result[entity + "_severity"]
            if not ((value.eq(0) & severity.isna()) | (value.eq(1) & severity.isin([1, 2]))).all():
                raise ValueError("Invalid severity")


def run_case(case, model, model_path, destination):
    fixture, entities = CASES[case]
    source = ROOT / "data" / fixture
    data = pd.read_csv(source)
    if not data.patient_id.str.startswith("SYNTHETIC_", na=False).all():
        raise ValueError("Only supplied synthetic records are permitted")
    directory = destination / case
    directory.mkdir(mode=0o700)
    common = ["--model-path", str(model_path), "--require-gpu", "--input", str(source),
              "--output-dir", str(directory)]
    if case == "legacy":
        command = ["legacy/Final_llm_engine-0_1.py", "--model", model, "--text-column", "text",
                   "--temperatures", str(TEMPERATURE), "--repeats", "1", "--targets", *entities]
    else:
        command = ["gpt_oss_pipeline.py", "--temperature", str(TEMPERATURE),
                   "--output-name", "result.csv", "--entities", *entities]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               HF_DATASETS_OFFLINE="1", PYTHONUTF8="1")
    with (directory / "console.log").open("xb") as log:
        subprocess.run([sys.executable, "-B", *command, *common], cwd=ROOT, env=env, check=True,
                       stdout=log, stderr=subprocess.STDOUT)
    if case == "legacy":
        paths = list(directory.glob("legacy_*/*.csv"))
        if len(paths) != 1 or paths[0].name != f"{model}_repeat01_temp100.csv":
            raise ValueError("Unexpected legacy outputs")
        output = paths[0]
    else:
        output = directory / "result.csv"
    check_frame(case, data, pd.read_csv(output))


def preflight(model_path, model, report):
    import torch

    if config.ENTITY_LORA_ADAPTERS or config.RETRY_TEMPERATURE_ESCALATION or config.AUTO_CORRECT_DISCORDANCE:
        raise ValueError("Use unmodified base-model settings for smoke checks")
    for name in ("torch", "transformers", "pandas", "pydantic", "scikit-learn", "accelerate"):
        version = importlib.metadata.version(name)
        report["versions"][name] = version if re.fullmatch(r"[0-9][0-9a-zA-Z.+_-]*", version) else "custom"
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA unavailable")
    report["versions"]["cuda"] = torch.version.cuda
    report["gpu_capability"] = list(torch.cuda.get_device_capability())
    metadata = (model_path / "config.json").read_bytes()
    report["config_sha256"] = digest(metadata)
    report["tokenizer_sha256"] = digest((model_path / "tokenizer.json").read_bytes())
    settings = json.loads(metadata)
    if model == GPT and (settings.get("model_type") != "gpt_oss" or settings.get("num_hidden_layers") != 24):
        raise ValueError("Expected gpt-oss-20b configuration")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default=GPT, help="Non-GPT models run legacy only")
    parser.add_argument("--model-path", type=Path, required=True, help="Approved local checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True, help="New protected directory")
    parser.add_argument("--adult", action="store_true", help="Additional, separate non-study GPT case")
    args = parser.parse_args()
    if args.adult and args.model != GPT:
        parser.error("--adult requires gpt-oss-20b")
    destination = args.output_dir.resolve()
    if destination.exists():
        parser.error("Choose a new output directory; existing results are never reused")
    destination.mkdir(parents=True, mode=0o700)
    cases = ["maintained", "legacy"] if args.model == GPT else ["legacy"]
    if args.adult:
        cases.append("adult")
    report = {"scope": "synthetic_gpu_smoke", "model": args.model, "temperature": TEMPERATURE,
              "versions": {"python": platform.python_version()}, "preflight": "failed",
              "checks": {case: "not_run" for case in cases}}
    try:
        report["build_sha256"] = build_id()
        preflight(args.model_path.resolve(), args.model, report)
    except Exception as exc:
        print(f"Preflight failed ({type(exc).__name__}). Check build, environment, GPU and local checkpoint.")
    else:
        report["preflight"] = "passed"
        for case in cases:
            try:
                run_case(case, args.model, args.model_path.resolve(), destination)
            except Exception as exc:
                report["checks"][case] = "failed"
                print(f"{case} failed ({type(exc).__name__}); inspect local files inside Acamedic.")
            else:
                report["checks"][case] = "passed"
    passed = all(value == "passed" for value in report["checks"].values())
    report["completed_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report["result"] = "passed" if passed else "failed"
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Synthetic check {report['result']}. Only report.json is a candidate for site review.")
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())