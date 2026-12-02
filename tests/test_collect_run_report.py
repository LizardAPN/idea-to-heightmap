"""Evidence bundles must stay bounded and exclude model/data/private files."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

SPEC = importlib.util.spec_from_file_location('collect_run_report', Path(__file__).resolve().parents[1] / 'scripts/collect_run_report.py')
collector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collector)


class RunReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / 'src/heightmap_image').mkdir(parents=True)
        (self.root / 'pyproject.toml').write_text('[project]\nname="fixture"\n')
        self.fingerprint = 'a' * 64
        self.run = 'runs/image_smoke/' + self.fingerprint[:12] + '/baseline/unet_seed42'
        self.export = 'outputs/image_terrain/smoke/' + self.fingerprint[:12] + '/baseline/reference_v1/request1'
        self.put('runs/image_workflow.json', {'profile': 'smoke', 'dataset_fingerprint': self.fingerprint,
                                           'dataset_dir': 'data/processed/current', 'active_run_name': 'baseline'})
        self.put('runs/image_plan.json', {'profile': 'smoke', 'source_mode': 'procedural'})
        self.mock_runtime = patch.object(collector, 'runtime_info', return_value={'test_fixture': True})
        self.mock_runtime.start()
        self.addCleanup(self.mock_runtime.stop)

    def put(self, relative, data):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data) if not isinstance(data, str) else data, encoding='utf-8')
        return path

    def read_bundle(self, output='outputs/report.zip', *, include_visuals=False):
        summary = collector.collect(self.root, Path(output), include_visuals=include_visuals)
        with zipfile.ZipFile(summary['archive']) as archive:
            self.assertIsNone(archive.testzip())
            return {name: archive.read(name) for name in archive.namelist()}

    def test_only_current_corpus_reports_and_generated_preview_are_bundled(self):
        self.put('data/processed/current/dataset.json', {'status': 'complete'})
        self.put(self.run + '/result.json', {'completed': True})
        self.put(self.run + '/checkpoints/best.pt', 'private checkpoint')
        self.put('data/raw/source.tif', 'raw')
        self.put(self.run.replace('aaaaaaaaaaaa', 'bbbbbbbbbbbb') + '/result.json', {'old': True})
        self.put(self.export + '/generation.json', {'request_hash': 'hash'})
        self.put(self.export + '/seed_42/preview.png', 'generated height preview')
        self.put(self.export + '/reference.png', 'private source image')
        self.put('.env', 'API_KEY=secret')
        files = self.read_bundle()
        self.assertIn(self.run + '/result.json', files)
        self.assertIn(self.export + '/seed_42/preview.png', files)
        self.assertFalse(any(name.endswith(('.pt', '.tif', 'reference.png', '.env')) for name in files))
        self.assertFalse(any('bbbbbbbbbbbb' in name for name in files))

    def test_external_source_and_symlinks_are_not_read(self):
        with tempfile.TemporaryDirectory() as outside:
            private = Path(outside) / 'result.json'
            private.write_text('{"secret":"never read"}')
            target = self.root / self.run / 'result.json'
            target.parent.mkdir(parents=True)
            target.symlink_to(private)
            self.put('runs/image_workflow.json', {'profile': 'smoke', 'dataset_fingerprint': self.fingerprint,
                                               'dataset_dir': outside})
            files = self.read_bundle()
            self.assertNotIn(self.run + '/result.json', files)
            self.assertFalse(any(b'never read' in data for data in files.values()))

    def test_size_limit_and_existing_archive_are_explicit(self):
        large = self.put(self.run + '/history.json', 'x' * 600)
        with patch.object(collector, 'MAX_FILE_BYTES', 512):
            files = self.read_bundle()
        self.assertNotIn(large.relative_to(self.root).as_posix(), files)
        report = json.loads(files['run_report.json'])
        self.assertTrue(any(row['reason'] == 'size/count limit' for row in report['skipped']))
        with self.assertRaises(FileExistsError):
            self.read_bundle()

    def test_redaction_and_notebook_summary_do_not_copy_outputs(self):
        self.put(self.run + '/environment.json', {'api_key': 'DO_NOT_COPY', 'nested': {'access_token': 'DO_NOT_COPY'},
                                                'project_root': str(self.root)})
        self.put(self.run + '/config.yaml', 'password: |\n  DO_NOT_COPY\nmodel:\n  width: 64\n')
        self.put('notebooks/04_train.ipynb', {'metadata': {'heightmap': {'step_id': 'train_models'}},
            'cells': [{'cell_type': 'code', 'execution_count': 3, 'source': 'DO_NOT_COPY',
                       'outputs': [{'output_type': 'error', 'ename': 'RuntimeError', 'evalue': 'DO_NOT_COPY'}]}]})
        files = self.read_bundle()
        self.assertFalse(any(b'DO_NOT_COPY' in data for data in files.values()))
        report = json.loads(files['run_report.json'])
        self.assertEqual(report['notebooks'][0]['executed_cells'], 1)
        self.assertEqual(report['notebooks'][0]['errors'][0]['type'], 'RuntimeError')
        self.assertNotIn('notebooks/04_train.ipynb', files)
        self.assertIn(b'${PROJECT_ROOT}', files[self.run + '/environment.json'])

    def test_partial_project_without_workflow_can_be_reported(self):
        # A failed 00 still permits a small environment report.
        self.put('runs/image_workflow.json', '{invalid')
        files = self.read_bundle()
        report = json.loads(files['run_report.json'])
        self.assertIsNone(report['current_profile'])
        self.assertIn('runs/image_plan.json', files)
        self.assertNotIn('runs/image_workflow.json', files)

    def test_unet_study_metadata_and_opt_in_visuals_are_collected_without_weights(self):
        corpus = self.fingerprint[:12]
        study = f'reports/unet_studies/smoke/{corpus}/studyid/evalid'
        refs = f'outputs/unet_references/smoke/{corpus}/studyid/comparisonid'
        self.put(f'runs/unet_studies/smoke/{corpus}/studyid/study.json', {'status': 'training_complete'})
        self.put(study + '/unet_study_evaluation.json', {'status': 'complete'})
        self.put(study + '/appearance_breakdown.json', {'coverage': {'sample_count': 528}})
        self.put(refs + '/reference_comparison.json', {'has_ground_truth': False})
        self.put(refs + '/references/island/comparison.png', 'reference comparison with source RGB')
        self.put(refs + '/references/island/reference.png', 'canonical source RGB')
        self.put(refs + '/references/island/baseline/model_input.png', 'model input')
        self.put(refs + '/references/island/baseline/heightmap.raw', 'large heightmap')
        self.put(self.run + '/evaluation/unet_evalid/val/prediction_0000.npz', 'small prediction fixture')
        self.put(self.run + '/evaluation/unet_evalid/controls_val/controls_evaluation.json', {'metrics': {}})
        default = self.read_bundle()
        self.assertIn(study + '/unet_study_evaluation.json', default)
        self.assertIn(refs + '/reference_comparison.json', default)
        self.assertFalse(any(name.endswith(('.npz', 'comparison.png', 'model_input.png', 'reference.png')) for name in default))
        visual = self.read_bundle('outputs/visual_report.zip', include_visuals=True)
        self.assertIn(refs + '/references/island/reference.png', visual)
        self.assertIn(self.run + '/evaluation/unet_evalid/val/prediction_0000.npz', visual)
        self.assertTrue(json.loads(visual['run_report.json'])['include_visuals'])
        self.assertFalse(any(name.endswith(('.raw', '.pt')) for name in visual))


if __name__ == '__main__':
    unittest.main()
