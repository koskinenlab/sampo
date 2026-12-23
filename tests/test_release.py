"""Synthetic CPU regression tests. No model downloads or patient data."""
import ast
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import logging
from pathlib import Path
import re
import sys
import tempfile
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import gpt_oss_pipeline as pipeline
from tools import rerun_failed_rows as recovery
from tools import join_stratum_outputs as join
from tools import smoke_test, validation_tool


def load_legacy():
    spec = importlib.util.spec_from_file_location('legacy_engine', ROOT / 'legacy' / 'Final_llm_engine-0_1.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Inputs(dict):
    def to(self, device):
        return self


class Tokenizer:
    def __init__(self, responses):
        self.responses = iter(responses)

    def __call__(self, prompts, **kwargs):
        return Inputs(input_ids=torch.zeros((len(prompts), 2), dtype=torch.long))

    def batch_decode(self, outputs, **kwargs):
        # Generated-only decoding must remove the two prompt tokens.
        assert outputs.shape[1] == 1
        return next(self.responses)


class Model:
    device = 'cpu'

    def __init__(self):
        self.temperatures = []

    def generate(self, input_ids, **kwargs):
        self.temperatures.append(kwargs['temperature'])
        return torch.zeros((len(input_ids), 3), dtype=torch.long)


class ReleaseTests(unittest.TestCase):
    def test_null_prompt_has_valid_json(self):
        prompt = pipeline.build_prompt('Fictional note', 'apgar_1', pipeline.ENTITY_DEFINITIONS['apgar_1'])
        line = next(line for line in prompt.splitlines() if 'CANNOT be determined' in line)
        self.assertIsNone(json.loads(line.split(': ', 1)[1])['value'])

    def test_null_repair_cannot_reuse_a_generation(self):
        responses = [["{value: null, summary: Not documented in this fictional note}"]] + [['{}']] * 5
        statuses = []
        with redirect_stdout(io.StringIO()):
            pipeline.get_validated_response_batch(Model(), Tokenizer(responses), ['fictional'],
                pipeline.ENTITY_DEFINITIONS['apgar_1'], 'test', max_retries=6, status_out=statuses)
        self.assertEqual(statuses, ['failed'])

    def test_consecutive_no_progress_and_null_confirmation(self):
        null = json.dumps({'value': None, 'summary': 'Not in fictional record'})
        for entity, attempts, expected, count in [
            ('seizure', ['bad'] * 5, 'failed', 2),
            ('apgar_1', [null, 'bad', 'bad', null, null], 'failed', 3),
            ('apgar_1', ['bad', null, 'bad', null, null], 'not_documented', 5),
        ]:
            model = Model()
            statuses = []
            with self.subTest(entity=entity, attempts=attempts), redirect_stdout(io.StringIO()):
                pipeline.get_validated_response_batch(model, Tokenizer([[a] for a in attempts]), ['fictional'],
                    pipeline.ENTITY_DEFINITIONS[entity], 'test', max_retries=5, max_failed_in_row=2, status_out=statuses)
                self.assertEqual(len(model.temperatures), count)
                self.assertEqual(statuses, [expected])

    def test_no_synthetic_evidence_or_fractional_apgar(self):
        definition = pipeline.ENTITY_DEFINITIONS['apgar_1']
        for output in ['{"value":5}', 'answer is 5', '{"value":1e2,"summary":"fictional score"}',
                       '{"value":7.5,"summary":"fictional score"}']:
            with self.subTest(output=output), self.assertRaises(ValueError):
                pipeline.repair_json_response([output], definition)

    def test_context_budget_both_engines(self):
        legacy = load_legacy()
        legacy.torch, legacy.timestamp = torch, 'test'
        for tokenizer_max, model_max in [(1, 1000), (1000, 501)]:
            model = Model()
            model.config = SimpleNamespace(max_position_embeddings=model_max)
            token = Tokenizer([['invalid']])
            token.model_max_length = tokenizer_max
            legacy.model, legacy.tokenizer = model, token
            with redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, 'context|token'):
                    pipeline.get_validated_response_batch(model, token, ['fictional'],
                        pipeline.ENTITY_DEFINITIONS['seizure'], 'test', max_retries=1)
                with self.assertRaisesRegex(ValueError, 'context|token'):
                    legacy.get_validated_response_batch(['fictional'], max_retries=1)
            self.assertFalse(model.temperatures)

    def test_requested_adapter_never_silently_falls_back(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch.dict(pipeline.ENTITY_LORA_ADAPTERS, {'seizure': str(Path(folder) / 'missing')}):
            with self.assertRaises((FileNotFoundError, ImportError)):
                pipeline.load_adapter_for_entity(Model(), 'seizure')

    def test_invalid_strata_rejected_before_model_loading(self):
        for mode in (False, True):
            for strata, sizes in [(['short', None], [1, 1]), (['typo', 'short'], [1, 1]),
                                  (['short'] * 2, [1, 2]), (['short'] * 2, [0, 0])]:
                with self.subTest(mode=mode, strata=strata, sizes=sizes), tempfile.TemporaryDirectory() as d:
                    path = Path(d) / 'input.csv'
                    pd.DataFrame({'text': ['fictional a', 'fictional b'], 'text_length_stratum': strata,
                                  'batch_size': sizes}).to_csv(path, index=False)
                    with patch.object(sys, 'argv', ['pipeline', '--input', str(path), '--output-dir', d]), \
                         patch.object(pipeline, 'SAVE_PER_STRATUM', mode), patch.object(pipeline.logging, 'basicConfig'), \
                         patch.object(pipeline, 'load_model_and_tokenizer') as load, redirect_stdout(io.StringIO()):
                        with self.assertRaises(ValueError):
                            pipeline.main()
                        load.assert_not_called()

    def test_all_entities_saved_in_both_modes(self):
        for strata in (None, False, True):
            with self.subTest(strata=strata), tempfile.TemporaryDirectory() as directory:
                base = Path(directory)
                pd.DataFrame({'patient_id': ['SYNTHETIC_1'], 'date': ['2000-01-01'],
                              'text': ['Fictional test note'], 'text_length_stratum': ['short']}).to_csv(base / 'in.csv', index=False)
                if strata is None:
                    pd.read_csv(base / 'in.csv').drop(columns='text_length_stratum').to_csv(base / 'in.csv', index=False)

                def generate(*args, status_out=None, **kwargs):
                    definition = args[3] if len(args) > 3 else kwargs['entity_def']
                    status_out[:] = ['success']
                    value = 7 if definition['type'] == 'numeric' else 1
                    severity = 1 if definition['type'] == 'binary_with_severity' else None
                    return [(value, 'Synthetic evidence only', severity)]

                model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1000))
                argv = ['pipeline', '--input', str(base / 'in.csv'), '--output-dir', str(base),
                        '--output-name', 'out.csv', '--entities', 'seizure', 'apgar_1', 'infarct_type', 'menopause_symptom']
                with patch.object(sys, 'argv', argv), patch.object(pipeline, 'SAVE_PER_STRATUM', strata), \
                     patch.object(pipeline, 'AUTO_CORRECT_DISCORDANCE', False), \
                     patch.object(pipeline, 'load_model_and_tokenizer', return_value=(model, None)), \
                     patch.object(pipeline, 'load_adapter_for_entity', side_effect=lambda m, e: m), \
                     patch.object(pipeline, 'get_validated_response_batch', side_effect=generate), \
                     patch.object(pipeline.logging, 'basicConfig'), redirect_stdout(io.StringIO()):
                    pipeline.main()
                df = pd.read_csv(base / 'out.csv')
                for entity in ('seizure', 'apgar_1', 'infarct_type', 'menopause_symptom'):
                    self.assertEqual(df.loc[0, entity + '_status'], 'success')
                    self.assertIn(entity + '_value', df)
                self.assertEqual(df.loc[0, 'menopause_symptom_severity'], 1)

    def test_fixed_retry_temperature_and_no_clinical_stdout(self):
        model = Model()
        token = Tokenizer([['invalid'], [json.dumps({'value': 1, 'summary': 'SENSITIVE_SYNTHETIC_MARKER'})]])
        statuses = []
        stdout = io.StringIO()
        with patch.object(pipeline, 'RETRY_TEMPERATURE_ESCALATION', False), redirect_stdout(stdout):
            result = pipeline.get_validated_response_batch(model, token, ['fictional'],
                {'type': 'binary', 'allow_null': False}, 'test', temper=1.25, max_retries=2, status_out=statuses)
        self.assertEqual(model.temperatures, [1.25, 1.25])
        self.assertEqual(result[0][0], 1)
        self.assertEqual(statuses, ['success'])
        self.assertNotIn('SENSITIVE_SYNTHETIC_MARKER', stdout.getvalue())

    def test_cuda_architecture_format(self):
        with patch.dict(pipeline.os.environ, {}, clear=False), redirect_stdout(io.StringIO()):
            pipeline.setup_environment()
            self.assertEqual(pipeline.os.environ['TORCH_CUDA_ARCH_LIST'], '9.0')

    def test_escalation_starts_from_requested_temperature(self):
        model = Model()
        token = Tokenizer([['invalid']] * 4)
        with patch.object(pipeline, 'RETRY_TEMPERATURE_ESCALATION', True), redirect_stdout(io.StringIO()):
            pipeline.get_validated_response_batch(model, token, ['fictional'],
                {'type': 'binary', 'allow_null': False}, 'test', temper=0.75, max_retries=4)
        self.assertEqual(model.temperatures, [0.75, 0.75, 0.75, 0.95])

    def test_null_status_differs_from_failure(self):
        definition = {'type': 'numeric', 'allow_null': True, 'valid_range': [0, 10]}
        null = json.dumps({'value': None, 'summary': 'Not documented in fictional note'})
        for responses, expected in (([[null]] * 3, 'not_documented'), ([['invalid']] * 3, 'failed')):
            statuses = []
            with redirect_stdout(io.StringIO()):
                result = pipeline.get_validated_response_batch(Model(), Tokenizer(responses), ['fictional'],
                    definition, 'test', max_retries=3, status_out=statuses)
            self.assertIsNone(result[0][0])
            self.assertEqual(statuses, [expected])

    def test_repair_and_validation(self):
        self.assertEqual(pipeline._try_parse_json('{"value":1,"summary":"line one\nline two"}')['value'], 1)
        with self.assertRaises(ValueError):
            pipeline.validate_response('{"value":2.5,"summary":"Synthetic evidence"}', {'type': 'categorical', 'categories': {2: 'HS'}})
        with self.assertRaises(ValueError):
            pipeline.validate_response('{"value":NaN,"summary":"Synthetic evidence"}', {'type': 'numeric'})
        with self.assertRaises(ValueError):
            pipeline.validate_response('{"value":1,"severity":null,"summary":"Synthetic evidence"}', {'type': 'binary_with_severity'})
        with self.assertRaises(ValueError):
            pipeline.repair_json_response(['{"value":99,"summary":"Synthetic evidence"}'], {'type': 'numeric', 'valid_range': [0, 10]})
        with self.assertRaises(ValueError):
            pipeline.repair_json_response(['{"summary":"Synthetic evidence only"}'], {'type': 'numeric', 'allow_null': True})

    def test_recovery_preserves_success_and_clinical_null(self):
        original = pd.DataFrame({'x_value': [1, None, None], 'x_status': ['success', 'not_documented', 'failed'],
                                 'x_summary': ['existing', 'not found', ''], 'other_value': [3, 4, 5]})
        mask = recovery.failure_mask(original, 'x')
        self.assertEqual(mask.tolist(), [False, False, True])
        rerun = pd.DataFrame({'_sampo_row_id': [2], 'x_value': [0], 'x_status': ['success'], 'x_summary': ['new']})
        merged = recovery.merge_recovery(original, rerun, 'x', mask)
        pd.testing.assert_frame_equal(merged.iloc[:2], original.iloc[:2])
        self.assertEqual(merged.loc[2, 'x_value'], 0)
        self.assertEqual(merged['other_value'].tolist(), [3, 4, 5])
        with self.assertRaises(ValueError):
            recovery.merge_recovery(original, pd.concat([rerun, rerun]), 'x', mask)
        with self.assertRaises(ValueError):
            recovery.failure_mask(original.drop(columns='x_status'), 'x')

    def test_reordered_recovery_preserves_ids_temperature_and_null(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / 'input.csv'
            df = pd.DataFrame({'text': ['Fictional test'] * 4, 'patient_id': ['001', '002', '003', '004'],
                               'requested_temperature': [1.25] * 4, 'retry_temperature_policy': ['fixed'] * 4,
                               'apgar_1_value': [4, None, None, None],
                               'apgar_1_status': ['success', 'failed', 'not_documented', 'failed']})
            df.to_csv(source, index=False)

            def run(cmd, **kwargs):
                self.assertEqual(cmd[cmd.index('--temperature') + 1], '1.25')
                path = Path(cmd[cmd.index('--input') + 1])
                subset = pd.read_csv(path).iloc[::-1].copy()
                self.assertEqual(subset['_sampo_row_id'].tolist(), [3, 1])
                subset['apgar_1_status'] = 'success'
                subset['apgar_1_value'] = [9, 7]
                subset.to_csv(path.parent / 'apgar_1.csv', index=False)

            with patch.object(sys, 'argv', ['recover', '-i', str(source)]), \
                 patch.object(recovery.subprocess, 'run', side_effect=run), redirect_stdout(io.StringIO()):
                recovery.main()
            result = pd.read_csv(base / 'input_rerun.csv', dtype={'patient_id': str})
            self.assertEqual(result.patient_id.tolist(), df.patient_id.tolist())
            self.assertEqual(result.apgar_1_value.fillna(-1).tolist(), [4, 7, -1, 9])
            self.assertEqual(result.apgar_1_status.iat[2], 'not_documented')

    def test_join_refuses_mixed_or_missing_strata(self):
        with tempfile.TemporaryDirectory() as directory, patch('sys.stderr', new_callable=io.StringIO), \
             redirect_stdout(io.StringIO()):
            base = Path(directory)
            argv = ['join', '-d', directory, '-t', '123']
            data = pd.DataFrame({'text_length_stratum': ['short'], 'requested_temperature': [0.6],
                                 'seizure_status': ['success'], 'seizure_value': [1],
                                 'seizure_summary': ['Fictional evidence']})
            data.to_csv(base / '123_stratum_short_temp60.csv', index=False)
            data.assign(requested_temperature=0.7).to_csv(base / '123_stratum_short_temp70.csv', index=False)
            with patch.object(sys, 'argv', argv), self.assertRaises(SystemExit):
                join.main()
            argv += ['--temp', '60']
            with patch.object(sys, 'argv', argv), self.assertRaises(SystemExit):
                join.main()
            (base / '123_strata_temp60.json').write_text(json.dumps({
                'counts': {'short': 1, 'long': 1}, 'temperature': 0.6, 'entities': ['seizure']}))
            with patch.object(sys, 'argv', argv), self.assertRaises(SystemExit):
                join.main()
            with patch.object(sys, 'argv', argv + ['--allow-partial']):
                join.main()
            self.assertTrue(pd.read_csv(base / '123_partial_temp60.csv').partial_recovery.all())
            output = base / '123_combined_temp60.csv'
            self.assertFalse(output.exists())
            long_file = base / '123_stratum_long_temp60.csv'
            data.assign(text_length_stratum='long', requested_temperature=0.7).to_csv(long_file, index=False)
            with patch.object(sys, 'argv', argv), self.assertRaises(SystemExit):
                join.main()
            data.assign(text_length_stratum='long').to_csv(long_file, index=False)
            with patch.object(sys, 'argv', argv):
                self.assertEqual(join.main(), 0)
            self.assertEqual(pd.read_csv(output).text_length_stratum.tolist(), ['long', 'short'])

    def test_helper_uses_config_types(self):
        types = validation_tool.get_entity_columns(pd.DataFrame({'apgar_1_value': [7], 'menopause_symptom_value': [1]}))
        self.assertEqual(types['apgar_1']['type'], 'numeric')
        self.assertEqual(types['menopause_symptom']['type'], 'binary_with_severity')

    def test_recovery_temp_cleanup_on_subprocess_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / 'source.csv'
            pd.DataFrame({'text': ['Fictional only'], 'seizure_value': [None],
                          'seizure_status': ['failed']}).to_csv(source, index=False)
            original_bytes = source.read_bytes()
            argv = ['recovery', '--input', str(source), '--output', str(base / 'recovered.csv'), '--entity', 'seizure']
            def failed_run(cmd, **kwargs):
                temporary_input = Path(cmd[cmd.index('--input') + 1])
                self.assertEqual(temporary_input.parent.parent, base)
                self.assertTrue(temporary_input.exists())
                raise subprocess.CalledProcessError(1, cmd)
            with patch.object(sys, 'argv', argv), patch.object(recovery.subprocess, 'run', side_effect=failed_run):
                with self.assertRaises(subprocess.CalledProcessError):
                    recovery.main()
            self.assertEqual(source.read_bytes(), original_bytes)
            self.assertEqual(list(base.iterdir()), [source])

    def test_multiple_temperatures_cannot_share_output_filename(self):
        with patch.object(sys, 'argv', ['pipeline', '--output-name', 'same.csv']), \
             patch.object(pipeline, 'TEMPERATURE_END', 1.0), \
             patch.object(pipeline, 'load_model_and_tokenizer') as load, \
             patch('sys.stderr', new_callable=io.StringIO):
            with self.assertRaises(SystemExit):
                pipeline.main()
            load.assert_not_called()

    def test_example_mapping_matches_configuration(self):
        df = pd.read_csv(ROOT / 'output' / 'example_results.csv')
        mapping = pipeline.ENTITY_DEFINITIONS['infarct_type']['categories']
        for _, row in df.dropna(subset=['infarct_type_value']).iterrows():
            self.assertEqual(mapping[int(row['infarct_type_value'])], row['infarct_type_label'])

    def test_legacy_preserves_long_paragraphs(self):
        legacy = load_legacy()
        first, second = 'First fictional paragraph. ' * 5, 'Second fictional paragraph. ' * 5
        parts = legacy.split_and_clean_paragraphs(first + '\n' + second)
        self.assertEqual(parts, [first.strip(), second.strip()])
        parts = legacy.split_and_clean_paragraphs('Short intro\n' + first + '\nTail')
        self.assertEqual(parts, ['Short intro', first.strip(), 'Tail'])
        self.assertEqual(legacy.split_and_clean_paragraphs(''), [])
        self.assertTrue(legacy.remove_paragraph_duplicates(first, 0.7))
        short_text = legacy.remove_paragraph_duplicates('First short fragment\nSecond short fragment', 0.7)
        self.assertNotIn('appended', short_text)
        self.assertIn('\n', short_text)

    def test_legacy_prompt_identity_and_unique_filenames(self):
        legacy = load_legacy()
        prompt = {name: getattr(legacy, name) for name in ('symptom_descriptions', 'PROMPT_TEMPLATE', 'symptoms')}
        self.assertEqual(hashlib.sha256(json.dumps(prompt, sort_keys=True).encode()).hexdigest(),
                         "8a560c5bba1474bf115f017a3adb6d00811ef10f75ba0d04298f79de035da2d4")
        original = ROOT / 'no_release' / 'Final_llm_engine-0_1.py'
        # Original is private and absent from clean public checkouts.
        if original.exists():
            tree = ast.parse(original.read_text(encoding='utf-8-sig'))
            for name in ('symptom_descriptions', 'PROMPT_TEMPLATE', 'symptoms'):
                node = next(n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
                self.assertEqual(getattr(legacy, name), ast.literal_eval(node.value))
        paths = {legacy.output_filename('gpt-oss-20b', r, t) for r in range(1, 4) for t in (0.5, 0.75, 1, 1.25, 1.5)}
        self.assertEqual(len(paths), 15)

    def test_legacy_failed_status_and_counter_reset(self):
        legacy = load_legacy()
        legacy.torch = torch
        legacy.timestamp = 'test'
        legacy.model = Model()
        good = json.dumps({'symptom': 1, 'summary': 'Synthetic evidence'})
        # No progress, then progress, then no progress, then success. A cumulative
        # counter would stop before the final success at limit two.
        legacy.tokenizer = Tokenizer([['bad', 'bad'], [good, 'bad'], ['bad'], [good]])
        output = io.StringIO()
        with redirect_stdout(output):
            results = legacy.get_validated_response_batch(['fictional a', 'fictional b'],
                temper=1.25, batch_size=2, max_failedInRow=2, max_retries=4)
        self.assertEqual([r[2] for r in results], ['success', 'success'])
        self.assertNotIn('Synthetic evidence', output.getvalue())
        legacy.tokenizer = Tokenizer([['bad']])
        with redirect_stdout(io.StringIO()):
            results = legacy.get_validated_response_batch(['fictional'], max_retries=1)
        self.assertEqual(results, [(None, '', 'failed')])

    def test_legacy_cli_writes_smoke_contract_with_local_loaders(self):
        legacy = load_legacy()
        source = ROOT / "data/synthetic_pediatric.csv"
        model = Model()
        model.eval = lambda: None
        model.generation_config = SimpleNamespace(to_dict=lambda: {})
        token = Tokenizer([[json.dumps({"symptom": 0, "summary": "Fictional evidence"})]] * 8)
        token.pad_token = "pad"
        with tempfile.TemporaryDirectory() as directory:
            argv = ["legacy", "--model", "gpt-oss-20b", "--model-path", directory,
                    "--input", str(source), "--text-column", "text", "--output-dir", directory,
                    "--temperatures", "1.0", "--repeats", "1"]
            with patch.object(sys, "argv", argv), patch.dict(legacy.os.environ), \
                 patch.object(torch.cuda, "is_available", return_value=False), \
                 patch.object(legacy.logging, "basicConfig"), redirect_stdout(io.StringIO()), \
                 patch.object(pipeline.AutoTokenizer, "from_pretrained", return_value=token) as load_token, \
                 patch.object(pipeline.AutoModelForCausalLM, "from_pretrained", return_value=model) as load_model:
                legacy.main()
            self.assertTrue(load_token.call_args.kwargs["local_files_only"])
            self.assertTrue(load_model.call_args.kwargs["local_files_only"])
            self.assertEqual(token.padding_side, "left")
            self.assertEqual(model.temperatures, [1.0] * 8)
            paths = list(Path(directory).glob("legacy_*/*.csv"))
            self.assertEqual([path.name for path in paths], ["gpt-oss-20b_repeat01_temp100.csv"])
            smoke_test.check_frame("legacy", pd.read_csv(source), pd.read_csv(paths[0]))


if __name__ == '__main__':
    unittest.main()