"""Study orchestration checks without pretending mock training proves ML quality."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from heightmap_image.config import config_fingerprint, experiment_config, save_config
from heightmap_image.unet_study import (
    evaluate_unet_study, plan_unet_study, reference_attempt_root, study_checkpoints,
    train_unet_study, validate_study_attempt,
)


class UNetStudyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / 'src/heightmap_image').mkdir(parents=True)
        (self.root / 'pyproject.toml').write_text('[project]\nname="fixture"\n')
        self.dataset = self.root / 'data/processed/fixture'
        self.dataset.mkdir(parents=True)
        output = self.root / 'runs/image_smoke' / ('a' * 12) / 'baseline/unet_seed42'
        (output / 'checkpoints').mkdir(parents=True)
        self.checkpoint = output / 'checkpoints/best.pt'
        self.checkpoint.write_bytes(b'NON-TORCH BASELINE FIXTURE')
        self.config = experiment_config('unet', 'smoke', dataset_dir=self.dataset, output_dir=output)
        self.config['training']['epochs'] = 3
        save_config(self.config, output / 'config.yaml')
        (output / 'result.json').write_text(json.dumps({'completed': True,
            'data_fingerprint': 'a' * 64, 'config_fingerprint': config_fingerprint(self.config)}))
        self.workflow = {'profile': 'smoke', 'dataset_fingerprint': 'a' * 64,
                         'plan_fingerprint': 'b' * 64, 'dataset_dir': str(self.dataset),
                         'checkpoint_sets': {'baseline': {'unet_seed42': str(self.checkpoint),
                             'ddpm_seed42': str(output / 'DOES_NOT_EXIST.pt')}},
                         'active_run_name': 'baseline', 'selected_checkpoint': str(self.checkpoint)}
        mocked = patch('heightmap_image.unet_study.load_workflow', return_value=self.workflow)
        mocked.start()
        self.addCleanup(mocked.stop)

    def test_plan_keeps_real_baseline_budget_and_other_families_are_irrelevant(self):
        before = copy.deepcopy(self.workflow)
        plan = plan_unet_study(self.root)
        self.assertEqual(set(plan['models']), {'baseline', 'appearance', 'appearance_consistency'})
        for name in ('appearance', 'appearance_consistency'):
            config = plan['models'][name]['config']
            self.assertEqual(config['family'], 'unet')
            self.assertEqual(config['training']['epochs'], 3)
            self.assertEqual(config['model'], self.config['model'])
            self.assertEqual(config['data']['appearance_policy'], 'appearance_v1')
            self.assertFalse(config['encoder']['allow_download'])
        self.assertEqual(plan['models']['appearance']['config']['training']['style_consistency_weight'], 0)
        self.assertEqual(plan['models']['appearance_consistency']['config']['training']['style_consistency_weight'], .1)
        self.assertEqual(before, self.workflow)
        self.assertFalse(Path(plan['study_path']).exists())

    def test_semantic_change_has_distinct_identity_and_no_download_policy_identity(self):
        first = plan_unet_study(self.root)
        changed = plan_unet_study(self.root, consistency_weight=.2)
        downloadable = plan_unet_study(self.root, allow_model_download=True)
        self.assertNotEqual(first['study_id'], changed['study_id'])
        self.assertEqual(first['study_id'], downloadable['study_id'])
        self.assertEqual(first['request'], downloadable['request'])

    def test_attempt_labels_are_safe_and_fail_before_resolving_checkpoints(self):
        for valid in ('v1', 'Retry-2', 'retry_3', 'a' * 32):
            self.assertEqual(validate_study_attempt(valid), valid)
        invalid = ('', '../retry', 'with space', 'v1/other', 'é', None, True, 'a' * 33)
        with patch('heightmap_image.unet_study.study_checkpoints') as checkpoint_lookup:
            for attempt in invalid:
                with self.subTest(attempt=attempt):
                    with self.assertRaisesRegex(ValueError, 'attempt must'):
                        evaluate_unet_study({}, attempt=attempt)
                    with self.assertRaisesRegex(ValueError, 'attempt must'):
                        reference_attempt_root({}, attempt=attempt)
            checkpoint_lookup.assert_not_called()

    def test_reference_attempt_keeps_collector_depth_and_partial_artifacts(self):
        plan = plan_unet_study(self.root)
        before = copy.deepcopy(plan)
        first = reference_attempt_root(plan)
        second = reference_attempt_root(plan, attempt='v2')
        self.assertEqual(first.name, plan['study_id'] + '__v1')
        self.assertEqual(second.name, plan['study_id'] + '__v2')
        self.assertEqual(first.parent, second.parent)
        self.assertEqual(first.parent, Path(plan['reference_output_root']).parent)
        self.assertFalse(first.exists())
        self.assertFalse(second.exists())

        partial = first / 'comparison_fixture/partial.txt'
        partial.parent.mkdir(parents=True)
        partial.write_text('interrupted reference output', encoding='utf-8')
        receipt = second / 'comparison_fixture/reference_comparison.json'
        receipt.parent.mkdir(parents=True)
        receipt.write_text('{}', encoding='utf-8')
        self.assertEqual(reference_attempt_root(plan, attempt='v2'), second)
        self.assertEqual(list(first.parent.glob('*/*/reference_comparison.json')), [receipt])
        self.assertEqual(partial.read_text(encoding='utf-8'), 'interrupted reference output')
        self.assertEqual(plan, before)
        self.assertFalse(Path(plan['study_path']).exists())

    def test_interrupted_evaluation_can_retry_without_new_training_identity(self):
        """Exercise routing and receipts; mocked scores are not numerical evidence."""
        plan = plan_unet_study(self.root, variants=('appearance',))
        before = copy.deepcopy(plan)
        workflow_before = copy.deepcopy(self.workflow)
        variant = plan['models']['appearance']
        checkpoint = Path(variant['checkpoint'])
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b'MOCKED COMPLETED VARIANT')
        (checkpoint.parent.parent / 'result.json').write_text(json.dumps({
            'completed': True, 'config_fingerprint': variant['config_fingerprint'],
            'data_fingerprint': 'a' * 64,
        }), encoding='utf-8')
        checkpoints_before = {name: Path(path).read_bytes()
                              for name, path in study_checkpoints(plan).items()}
        rows = [
            {'sample_id': 'a', 'terrain_id': 't0', 'view_id': 0, 'style_id': 'lit'},
            {'sample_id': 'b', 'terrain_id': 't1', 'view_id': 1, 'style_id': 'toon'},
        ]
        evaluation_paths = []

        def fake_evaluate(checkpoint_path, dataset_dir, *, output_dir, **kwargs):
            output = Path(output_dir)
            evaluation_paths.append(output)
            if output.exists() and any(output.iterdir()):
                raise FileExistsError('Incomplete evaluation exists; choose a new output directory')
            output.mkdir(parents=True, exist_ok=True)
            if len(evaluation_paths) == 1:
                (output / 'partial.txt').write_text('interrupted evaluation', encoding='utf-8')
                raise RuntimeError('simulated interruption')
            report = {'metrics': {'mae_m': .5, 'rmse_m': 1.}, 'output_dir': str(output)}
            (output / 'evaluation.json').write_text(json.dumps(report), encoding='utf-8')
            return report

        options = {'run_controls': False, 'run_domain': False, 'diagnostic_samples': 2}
        with (patch('heightmap_image.unet_study.load_records', return_value=rows),
              patch('heightmap_image.evaluation.evaluate_experiment', side_effect=fake_evaluate),
              patch('heightmap_image.unet_evaluation.summarize_unet_evaluation',
                    return_value={'coverage': {'sample_count': 2}})):
            with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                evaluate_unet_study(plan, **options)
            with self.assertRaisesRegex(FileExistsError, 'Incomplete evaluation'):
                evaluate_unet_study(plan, **options)
            result = evaluate_unet_study(plan, attempt='v2', **options)

        self.assertEqual(evaluation_paths[0], evaluation_paths[1])
        self.assertNotEqual(evaluation_paths[0], evaluation_paths[2])
        self.assertEqual(evaluation_paths[0].parents[1], evaluation_paths[2].parents[1])
        self.assertEqual((evaluation_paths[0] / 'partial.txt').read_text(encoding='utf-8'),
                         'interrupted evaluation')
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(result['request']['attempt'], 'v2')
        self.assertEqual(result['request']['study_id'], plan['study_id'])
        self.assertEqual(Path(result['output_dir']).name, evaluation_paths[2].parent.name)
        self.assertEqual(json.loads((Path(result['output_dir']) / 'unet_study_evaluation.json')
                                    .read_text(encoding='utf-8'))['request']['attempt'], 'v2')
        self.assertEqual(plan, before)
        self.assertEqual(self.workflow, workflow_before)
        self.assertEqual({name: Path(path).read_bytes()
                          for name, path in study_checkpoints(plan).items()}, checkpoints_before)
        self.assertFalse(Path(plan['study_path']).exists())

    def test_changed_baseline_is_rejected_before_training_or_artifact_write(self):
        plan = plan_unet_study(self.root)
        self.checkpoint.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Baseline checkpoint bytes changed'):
            train_unet_study(plan)
        self.assertFalse(Path(plan['study_path']).exists())

    def test_changed_dataset_is_rejected(self):
        plan = plan_unet_study(self.root)
        self.workflow['dataset_fingerprint'] = 'c' * 64
        with self.assertRaisesRegex(ValueError, 'active corpus/plan changed'):
            train_unet_study(plan)

    def test_untrained_variants_are_not_silently_replaced_by_baseline(self):
        plan = plan_unet_study(self.root)
        with self.assertRaisesRegex(FileNotFoundError, 'appearance checkpoint is missing'):
            study_checkpoints(plan)

    def test_runtime_paths_and_model_roster_cannot_bypass_semantic_fingerprint(self):
        mutations = [
            lambda p: p['models']['appearance']['config'].update(output_dir=str(self.root / 'elsewhere')),
            lambda p: p['models']['appearance']['config']['data'].update(root=str(self.root / 'other_corpus')),
            lambda p: p['models'].pop('appearance_consistency'),
            lambda p: p.update(study_path=str(self.root / 'unrelated.json')),
        ]
        for mutate in mutations:
            plan = plan_unet_study(self.root)
            mutate(plan)
            with self.assertRaisesRegex(ValueError, 'changed after preflight'):
                train_unet_study(plan)

    def test_only_two_unets_train_and_resume_preserves_workflow(self):
        plan = plan_unet_study(self.root)
        before = copy.deepcopy(self.workflow)
        baseline_bytes = self.checkpoint.read_bytes()
        calls = []

        def fake_train(config, *, resume=False):
            calls.append((copy.deepcopy(config), resume))
            output = Path(config['output_dir'])
            (output / 'checkpoints').mkdir(parents=True, exist_ok=True)
            (output / 'checkpoints/best.pt').write_bytes(b'MOCKED NUMERICAL MODEL')
            (output / 'checkpoints/last.pt').write_bytes(b'MOCKED RESUME STATE')
            result = {'completed': True, 'family': 'unet', 'config_fingerprint': config_fingerprint(config),
                      'data_fingerprint': 'a' * 64}
            (output / 'result.json').write_text(json.dumps(result))
            return result

        module = SimpleNamespace(train_experiment=fake_train)
        with patch.dict(sys.modules, {'heightmap_image.training': module}):
            report = train_unet_study(plan)
            self.assertEqual(report['status'], 'training_complete')
            self.assertEqual([call[1] for call in calls], [False, False])
            self.assertEqual(len(study_checkpoints(plan)), 3)
            train_unet_study(plan)
            self.assertEqual([call[1] for call in calls[2:]], [True, True])
        self.assertEqual(self.checkpoint.read_bytes(), baseline_bytes)
        self.assertEqual(self.workflow, before)
        self.assertTrue(all(config['family'] == 'unet' for config, _ in calls))

    def test_invalid_requests_and_regularized_baseline_fail_preflight(self):
        for kwargs in ({'variants': ('ddpm',)}, {'variants': ()}, {'tag': '../escape'}, {'seed': True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                plan_unet_study(self.root, **kwargs)
        output = self.checkpoint.parent.parent
        changed = copy.deepcopy(self.config)
        changed['data']['augment'] = True
        save_config(changed, output / 'config.yaml')
        (output / 'result.json').write_text(json.dumps({'completed': True,
            'data_fingerprint': 'a' * 64, 'config_fingerprint': config_fingerprint(changed)}))
        with self.assertRaisesRegex(ValueError, 'baseline without RGB augmentation'):
            plan_unet_study(self.root)


if __name__ == '__main__':
    unittest.main()
