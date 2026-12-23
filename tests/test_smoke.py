"""Offline contract tests. Never load model weights or require a CUDA device."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import preprocess_input
from inference_checks import require_gpu_model
from tools import release_bundle, smoke_test as smoke


class SmokeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.output = self.base / "output"
        self.argv = ["smoke", "--model-path", str(self.base), "--output-dir", str(self.output)]

    def report(self):
        raw = (self.output / "report.json").read_text(encoding="utf-8")
        for forbidden in ("SENSITIVE_MARKER", "SYNTHETIC_", "patient_id", "summary", self.base.name):
            self.assertNotIn(forbidden, raw)
        return json.loads(raw)

    def test_preflight_failure_never_runs_models_or_exports_paths(self):
        with patch.object(sys, "argv", self.argv), patch.object(smoke, "run_case") as run, \
             patch.object(torch.cuda, "is_available", return_value=False), redirect_stdout(io.StringIO()):
            self.assertEqual(smoke.main(), 1)
            run.assert_not_called()
        report = self.report()
        self.assertEqual(report["preflight"], "failed")
        self.assertEqual(report["checks"], {"maintained": "not_run", "legacy": "not_run"})
        self.assertEqual(report["build_sha256"], release_bundle.build_id())

    def test_cpu_or_wrong_family_cannot_certify(self):
        model = SimpleNamespace(config=SimpleNamespace(model_type="gpt_oss"),
                                device=torch.device("cuda"), parameters=lambda: [torch.zeros(1)])
        with self.assertRaises(RuntimeError):
            require_gpu_model(model, smoke.GPT)
        with self.assertRaises(ValueError):
            require_gpu_model(model, smoke.MODELS[1])

    def test_required_checks_are_independent(self):
        with patch.object(sys, "argv", self.argv), patch.object(smoke, "preflight"), \
             patch.object(smoke, "run_case", side_effect=[RuntimeError("SENSITIVE_MARKER"), None]), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(smoke.main(), 1)
        self.assertEqual(self.report()["checks"], {"maintained": "failed", "legacy": "passed"})

    def test_offline_commands_and_real_csv_contracts(self):
        calls = []

        def fake_child(command, **kwargs):
            self.assertIn("--require-gpu", command)
            self.assertIn(str(self.base), command)
            self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "1")
            self.assertEqual(kwargs["env"]["TRANSFORMERS_OFFLINE"], "1")
            source = Path(command[command.index("--input") + 1])
            calls.append(source.name)
            folder = Path(command[command.index("--output-dir") + 1])
            frame = pd.read_csv(source)
            if "--targets" in command:
                self.assertEqual(command[command.index("--repeats") + 1], "1")
                self.assertEqual(command[command.index("--text-column") + 1], "text")
                frame["text_orig"] = frame.text
                frame["repeat"], frame["temperature"] = 1, 1.0
                for target in smoke.CASES["legacy"][1]:
                    self.assertIn(target, command)
                    frame[target + "_status"] = "success"
                    frame[target + "_symptom"] = [0, 1]
                    frame[target + "_summary"] = "SENSITIVE_MARKER"
                folder = folder / "legacy_123"
                folder.mkdir()
                frame.to_csv(folder / "gpt-oss-20b_repeat01_temp100.csv", index=False)
            else:
                if source.name == "synthetic_smoke.csv":
                    self.assertNotIn("menopause_symptom", command)
                    frame = pd.read_csv(ROOT / "output/example_results.csv")
                else:
                    self.assertNotIn("infarct_type", command)
                    frame["menopause_symptom_value"] = [1, 0]
                    frame["menopause_symptom_severity"] = [1, None]
                    frame["menopause_symptom_status"] = "success"
                    frame["menopause_symptom_summary"] = "SENSITIVE_MARKER"
                frame["requested_temperature"], frame["retry_temperature_policy"] = 1.0, "fixed"
                frame.iloc[::-1].to_csv(folder / "result.csv", index=False)

        (self.base / "config.json").write_text('{"model_type":"gpt_oss", "num_hidden_layers":24}')
        (self.base / "tokenizer.json").write_text("{}")
        with patch.object(sys, "argv", self.argv + ["--adult"]), \
             patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "device_count", return_value=1), \
             patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)), \
             patch.object(smoke.importlib.metadata, "version", return_value="1.0"), \
             patch.object(smoke.subprocess, "run", side_effect=fake_child), redirect_stdout(io.StringIO()):
            self.assertEqual(smoke.main(), 0)
        self.assertEqual(calls, ["synthetic_smoke.csv", "synthetic_pediatric.csv", "synthetic_adult.csv"])
        self.assertEqual(self.report()["checks"], dict.fromkeys(smoke.CASES, "passed"))

    def test_optional_models_cannot_stand_in_for_required_pair(self):
        for model in smoke.MODELS[1:]:
            with self.subTest(model=model), patch.object(sys, "argv", self.argv + ["--model", model]), \
                 patch.object(smoke, "preflight"), patch.object(smoke, "run_case") as run, \
                 redirect_stdout(io.StringIO()):
                self.assertEqual(smoke.main(), 0)
                run.assert_called_once_with("legacy", model, self.base, self.output)
                self.assertEqual(self.report()["checks"], {"legacy": "passed"})
                self.argv[-1] = str(self.base / "second")
                self.output = self.base / "second"

    def test_invalid_outputs_rejected(self):
        source = pd.read_csv(ROOT / "data/synthetic_smoke.csv")
        good = pd.read_csv(ROOT / "output/example_results.csv").assign(requested_temperature=1.0)
        for column, value in (("patient_id", "duplicate"), ("text", "swapped"),
                              ("seizure_status", "not_documented"), ("seizure_value", 2),
                              ("infarct_type_label", "other"), ("infarct_type_value", 5),
                              ("apgar_1_value", 2.5), ("apgar_1_status", "failed"),
                              ("requested_temperature", 0.6), ("retry_temperature_policy", "escalate")):
            with self.subTest(column=column), self.assertRaises(ValueError):
                smoke.check_frame("maintained", source, good.assign(**{column: value}))

    def test_preprocessing_preserves_identifiers_and_rejects_blanks(self):
        source, target = self.base / "in.csv", self.base / "out.csv"
        with redirect_stdout(io.StringIO()):
            for text in ("Test||Test", ""):
                pd.DataFrame({"patient_id": ["001"], "date": ["2000-01-01"], "text": [text]}).to_csv(source, index=False)
                args = (str(source), str(target), preprocess_input.DEFAULT_COLUMN_MAPPING,
                        preprocess_input.DEFAULT_STRATUM_RULES)
                if text:
                    result = preprocess_input.preprocess(*args)
                    self.assertEqual(result.patient_id.iat[0], "001")
                    self.assertEqual(result.text.iat[0], "Test")
                else:
                    with self.assertRaises(ValueError):
                        preprocess_input.preprocess(*args)

    def test_archive_inventory_and_tamper_detection(self):
        with redirect_stdout(io.StringIO()):
            release_bundle.package(self.base)
        archive = self.base / "SAMPO-source.zip"
        with ZipFile(archive) as bundle:
            self.assertEqual(len(bundle.namelist()), len(release_bundle.FILES) + 1)
            for name in bundle.namelist():
                self.assertTrue(name.startswith("SAMPO/"))
                self.assertNotRegex(name, r"no_release/|handoff/|/\.git/|\.(pdf|html|log|safetensors|bin)$")
            bundle.extractall(self.base)
        root = self.base / "SAMPO"
        self.assertEqual(release_bundle.build_id(root), release_bundle.build_id())
        (root / "config.py").write_text("# changed")
        with self.assertRaises(ValueError):
            release_bundle.build_id(root)
        (root / "data/synthetic_smoke.csv").write_text("unreviewed replacement")
        with self.assertRaisesRegex(ValueError, "synthetic fixtures"):
            release_bundle.sources(root)
