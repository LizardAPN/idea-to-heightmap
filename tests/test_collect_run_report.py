"""Evidence bundles must stay bounded and exclude model/data/private files."""
import importlib.util
import io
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

    def read_bundle(self, output='outputs/report.zip', *, include_visuals=False, geometry_detail=False):
        summary = collector.collect(self.root, Path(output), include_visuals=include_visuals,
                                    geometry_detail=geometry_detail)
        with zipfile.ZipFile(summary['archive']) as archive:
            self.assertIsNone(archive.testzip())
            return {name: archive.read(name) for name in archive.namelist()}

    def test_paired_study_archive_binds_explicit_attempt_and_requires_all_numeric_tables(self):
        sid = 'a' * 16
        run = f'runs/paired_views/pilot/{sid}'
        reports = f'reports/paired_views/pilot/{sid}'
        for filename in ['plan.json', 'study.json']:
            self.put(f'{run}/{filename}', {'study_id': sid})
        self.put(f'{run}/models/paired/checkpoints/last.pt', 'PRIVATE')
        self.put(f'{reports}/earlier/evaluation.json', {'stale': True})
        self.put(f'{reports}/v1/evaluation.json', {'study_id': sid, 'attempt': 'v1',
                                                  'status': 'complete', 'benchmark_ids': {'crossed': 'abc'}})
        for model in ['joint09', 'control', 'paired']:
            self.put(f'{reports}/v1/crossed/{model}/evaluation.json', {})
            if model != 'paired':
                self.put(f'{reports}/v1/crossed/{model}/per_sample.csv', 'test')
        with self.assertRaisesRegex(ValueError, 'Missing essential'):
            collector.collect(self.root, Path('outputs/incomplete.zip'), paired_study=run)
        self.assertFalse((self.root / 'outputs/incomplete.zip').exists())
        self.put(f'{reports}/v1/crossed/paired/per_sample.csv', 'test')
        result = collector.collect(self.root, Path('outputs/exact.zip'), paired_study=run)
        with zipfile.ZipFile(result['archive']) as archive:
            self.assertIsNone(archive.testzip())
            self.assertEqual(json.loads(archive.read('run_report.json'))['paired_views_study']['study_id'], sid)
            self.assertIn(f'{reports}/v1/crossed/paired/per_sample.csv', archive.namelist())
            self.assertFalse(any('earlier' in name or name.endswith('.pt') for name in archive.namelist()))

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

    def detail_scope(self):
        pointer = {'schema_version': 1, 'protocol': 'unet-geometry-detail-v1',
                   'profile': 'pilot', 'data_id': '1' * 16, 'study_id': '2' * 16}
        self.put('runs/geometry_detail/latest.json', pointer)
        suffix = 'pilot/' + pointer['data_id'] + '/' + pointer['study_id']
        return pointer, {
            'runs': 'runs/geometry_detail/' + suffix,
            'reports': 'reports/geometry_detail/' + suffix,
            'outputs': 'outputs/geometry_detail/' + suffix,
            'data': 'data/processed/geometry_detail/pilot/' + pointer['data_id'],
        }

    def test_stage09_collects_requested_study_and_excludes_unrelated_results(self):
        pointer, old = self.detail_scope()
        self.put(old['reports'] + '/evaluation.json', {"stage": 8})
        pointer["protocol"] = "island_generalization_v1"
        self.put('runs/island_generalization/latest.json', pointer)
        prefix = old['reports'].replace('geometry_detail', 'island_generalization')
        self.put(prefix + '/v1/evaluation.json', {"stage": 9})
        self.put(prefix + '/v1/crossed/joint/per_sample.csv', 'sample_id,terrain_id')
        self.put(prefix + '/v1/weights.pt', 'weights')
        report = collector.collect(self.root, Path('outputs/islands.zip'), island_generalization=True)
        with zipfile.ZipFile(report["archive"]) as archive:
            self.assertIsNone(archive.testzip())
            manifest = json.loads(archive.read("run_report.json"))
            self.assertEqual(manifest["scope"], "island_generalization")
            self.assertEqual(manifest["island_generalization_study"]["study_id"], pointer["study_id"])
            self.assertIn(prefix + '/v1/evaluation.json', archive.namelist())
            self.assertIn(prefix + '/v1/crossed/joint/per_sample.csv', archive.namelist())
            self.assertNotIn(old['reports'] + '/evaluation.json', archive.namelist())
            self.assertFalse(any(x.endswith(".pt") for x in archive.namelist()))
        with self.assertRaises(ValueError):
            collector.collect(self.root, Path('outputs/invalid.zip'), island_generalization=True, geometry_detail=True)

    def test_geometry_detail_collects_only_the_requested_study_and_data_identity(self):
        pointer, scope = self.detail_scope()
        expected = {
            'runs/geometry_detail/latest.json': pointer,
            scope['runs'] + '/plan.json': {'study_id': pointer['study_id']},
            scope['runs'] + '/data.json': {'status': 'data_ready'},
            scope['runs'] + '/study.json': {'status': 'training_complete'},
            scope['runs'] + '/models/detail/config.yaml': 'family: unet\ndata:\n  height_size: 128\n',
            scope['runs'] + '/models/detail/result.json': {'completed': True},
            scope['runs'] + '/models/detail/history.json': [{'epoch': 1}],
            scope['runs'] + '/models/detail/environment.json': {'device': 'cuda'},
            scope['runs'] + '/benchmarks/new_geometry/benchmark.json': {'split': 'val'},
            scope['runs'] + '/benchmarks/new_geometry/samples.jsonl': '{"sample_id":"held-out"}\n',
            scope['reports'] + '/v1/evaluation/new_geometry/detail/evaluation.json': {'status': 'complete'},
            scope['reports'] + '/v1/evaluation/new_geometry/detail/per_sample.csv': 'sample_id,rmse_m\na,1.0\n',
            scope['data'] + '/geometry_master/dataset.json': {'status': 'complete'},
            scope['data'] + '/geometry_master/normalization.json': {'split': 'train'},
            scope['outputs'] + '/v1/comparison/reference_comparison.json': {'has_ground_truth': False},
            scope['outputs'] + '/v1/comparison/review_template.json': {'review': None},
            scope['outputs'] + '/v1/comparison/references/island/detail/unity.json': {'height_size': 129},
        }
        for relative, contents in expected.items():
            self.put(relative, contents)
        unwanted = {
            self.run + '/result.json',
            f'runs/unet_studies/smoke/{self.fingerprint[:12]}/old-study/study.json',
            self.export + '/generation.json',
            scope['runs'].replace('2' * 16, '3' * 16) + '/study.json',
            scope['reports'].replace('2' * 16, '3' * 16) + '/old/evaluation.json',
            scope['outputs'].replace('2' * 16, '3' * 16) + '/old/reference_comparison.json',
            scope['data'].replace('1' * 16, '4' * 16) + '/geometry_master/dataset.json',
            scope['runs'].replace('/pilot/', '/full/') + '/study.json',
        }
        for relative in unwanted:
            self.put(relative, {'scope': 'UNRELATED_STUDY_MUST_NOT_APPEAR'})
        default = self.read_bundle('outputs/default_scope.zip')
        self.assertNotIn(scope['runs'] + '/study.json', default)
        bundle = self.read_bundle('outputs/detail_scope.zip', geometry_detail=True)
        self.assertTrue(set(expected).issubset(bundle), set(expected) - set(bundle))
        self.assertTrue(unwanted.isdisjoint(bundle), unwanted & set(bundle))
        self.assertFalse(any(b'UNRELATED_STUDY_MUST_NOT_APPEAR' in data for data in bundle.values()))

    def test_geometry_visuals_are_opt_in_and_never_include_weights_raw_or_source_arrays(self):
        _, scope = self.detail_scope()
        metadata = scope['reports'] + '/v1/evaluation.json'
        self.put(metadata, {'status': 'complete'})
        visuals = {
            scope['reports'] + '/v1/new_geometry/detail/prediction_0000.npz',
            scope['reports'] + '/v1/comparison/metrics.png',
            scope['outputs'] + '/v1/comparison/references/island/reference.png',
            scope['outputs'] + '/v1/comparison/references/island/comparison.png',
            scope['outputs'] + '/v1/comparison/references/island/detail/model_input.png',
        }
        excluded = {
            scope['runs'] + '/models/detail/checkpoints/best.pt',
            scope['runs'] + '/models/detail/checkpoints/last.safetensors',
            scope['data'] + '/geometry_master/terrains/source.npz',
            scope['data'] + '/geometry_master/images/private.png',
            scope['outputs'] + '/v1/comparison/references/island/original.jpg',
            scope['outputs'] + '/v1/comparison/references/island/detail/height_m.npy',
            scope['outputs'] + '/v1/comparison/references/island/detail/heightmap.raw',
        }
        for relative in visuals:
            self.put(relative, 'bounded evidence image or prediction array')
        for relative in excluded:
            self.put(relative, 'PRIVATE_OR_LARGE_PAYLOAD')
        default = self.read_bundle('outputs/detail_metadata.zip', geometry_detail=True)
        self.assertIn(metadata, default)
        self.assertTrue(visuals.isdisjoint(default))
        visual = self.read_bundle('outputs/detail_visuals.zip', geometry_detail=True, include_visuals=True)
        self.assertTrue(visuals.issubset(visual), visuals - set(visual))
        self.assertTrue(excluded.isdisjoint(visual))
        self.assertFalse(any(b'PRIVATE_OR_LARGE_PAYLOAD' in data for data in visual.values()))

    def test_missing_or_invalid_geometry_pointer_fails_closed_without_old_scope_fallback(self):
        self.put(self.run + '/result.json', {'value': 'OLD_SCOPE_PRIVATE'})
        missing = self.read_bundle('outputs/no_detail_pointer.zip', geometry_detail=True)
        missing_manifest = json.loads(missing['run_report.json'])
        self.assertEqual(missing_manifest['runtime'], {'test_fixture': True})
        self.assertNotIn(self.run + '/result.json', missing)
        pointer, scope = self.detail_scope()
        self.put(scope['runs'] + '/study.json', {'value': 'SELECTED_STUDY_PRIVATE'})
        mutations = [
            {'data_id': '../outside'}, {'study_id': '2' * 15}, {'data_id': 'A' * 16},
            {'data_id': 123}, {'profile': '../../outside'}, {'schema_version': 99},
            {'protocol': 'another-study-protocol'},
        ]
        for index, update in enumerate(mutations):
            with self.subTest(update=update):
                self.put('runs/geometry_detail/latest.json', {**pointer, **update})
                bundle = self.read_bundle(f'outputs/bad_detail_pointer_{index}.zip', geometry_detail=True,
                                          include_visuals=True)
                report = json.loads(bundle['run_report.json'])
                self.assertEqual(report['runtime'], {'test_fixture': True})
                self.assertNotIn(scope['runs'] + '/study.json', bundle)
                self.assertNotIn(self.run + '/result.json', bundle)
                self.assertFalse(any(b'_SCOPE_PRIVATE' in data or b'SELECTED_STUDY_PRIVATE' in data
                                     for data in bundle.values()))
                self.assertLessEqual(len(report['files']), collector.MAX_FILES)
        self.put('runs/geometry_detail/latest.json', '{broken')
        bundle = self.read_bundle('outputs/broken_detail_pointer.zip', geometry_detail=True)
        self.assertNotIn(scope['runs'] + '/study.json', bundle)

    def test_geometry_pointer_and_nested_artifact_symlinks_are_not_followed(self):
        pointer, scope = self.detail_scope()
        good = scope['runs'] + '/study.json'
        self.put(good, {'status': 'training_complete'})
        with tempfile.TemporaryDirectory() as outside:
            external = Path(outside)
            (external / 'result.json').write_text('{"private":"SYMLINK_OUTSIDE_SECRET"}')
            linked_result = self.root / scope['runs'] / 'models/detail/result.json'
            linked_result.parent.mkdir(parents=True)
            linked_result.symlink_to(external / 'result.json')
            linked_directory = self.root / scope['runs'] / 'models/directory_link'
            linked_directory.symlink_to(external, target_is_directory=True)
            inside_payload = self.put('private/inside_result.json', {'private': 'SYMLINK_INSIDE_SECRET'})
            inside_link = self.root / scope['runs'] / 'models/inside_link/result.json'
            inside_link.parent.mkdir(parents=True)
            inside_link.symlink_to(inside_payload)
            image_link = self.root / scope['outputs'] / 'v1/comparison/references/island/comparison.png'
            image_link.parent.mkdir(parents=True)
            image_link.symlink_to(external / 'result.json')
            bundle = self.read_bundle('outputs/detail_symlinks.zip', geometry_detail=True, include_visuals=True)
            self.assertIn(good, bundle)
            self.assertNotIn(linked_result.relative_to(self.root).as_posix(), bundle)
            self.assertNotIn(inside_link.relative_to(self.root).as_posix(), bundle)
            self.assertNotIn(image_link.relative_to(self.root).as_posix(), bundle)
            self.assertFalse(any(b'SYMLINK_' in data for data in bundle.values()))

            # A valid pointer reached through a symlink still cannot authorize a scope.
            external_pointer = external / 'latest.json'
            external_pointer.write_text(json.dumps(pointer))
            latest = self.root / 'runs/geometry_detail/latest.json'
            latest.unlink()
            latest.symlink_to(external_pointer)
            invalid = self.read_bundle('outputs/detail_pointer_symlink.zip', geometry_detail=True)
            self.assertNotIn(good, invalid)
            self.assertNotIn('runs/geometry_detail/latest.json', invalid)

    def test_geometry_numeric_metadata_precedes_visuals_under_file_count_limit(self):
        _, scope = self.detail_scope()
        numerical = {
            scope['runs'] + '/study.json': {'status': 'training_complete'},
            scope['runs'] + '/models/tokens/result.json': {'completed': True},
            scope['reports'] + '/zz_numeric/evaluation.json': {'status': 'complete'},
            scope['reports'] + '/zz_numeric/per_sample.csv': 'sample_id,rmse_m\na,1\n',
        }
        for relative, content in numerical.items():
            self.put(relative, content)
        for index in range(30):
            self.put(scope['outputs'] + f'/v1/cmp/references/island{index:03d}/comparison.png', 'visual')
            self.put(scope['reports'] + f'/aa_visuals/plot_{index:03d}.png', 'visual')
        with patch.object(collector, 'MAX_FILES', 10):
            bundle = self.read_bundle('outputs/detail_count_limit.zip', geometry_detail=True, include_visuals=True)
        self.assertTrue(set(numerical).issubset(bundle), set(numerical) - set(bundle))
        report = json.loads(bundle['run_report.json'])
        self.assertLessEqual(len(report['files']), 10)
        self.assertTrue(any(item['reason'] == 'size/count limit' for item in report['skipped']))

    def test_geometry_sample_jsonl_redacts_secrets_and_project_paths(self):
        _, scope = self.detail_scope()
        relative = scope['runs'] + '/benchmarks/new_geometry/samples.jsonl'
        self.put(relative, json.dumps({'sample_id': 'one', 'api_key': 'JSONL_SECRET_VALUE',
                                     'source_path': str(self.root / 'data/source.tif')}) + '\n')
        bundle = self.read_bundle('outputs/detail_jsonl.zip', geometry_detail=True)
        self.assertIn(relative, bundle)
        record = json.loads(bundle[relative].decode().strip())
        self.assertEqual(record['api_key'], '[REDACTED]')
        self.assertEqual(record['source_path'], '${PROJECT_ROOT}/data/source.tif')
        self.assertFalse(any(b'JSONL_SECRET_VALUE' in data for data in bundle.values()))

    def test_geometry_pointer_metadata_is_redacted_in_manifest_and_pointer_copy(self):
        pointer, _ = self.detail_scope()
        pointer.update(api_key='POINTER_SECRET_VALUE', nested={'access_token': 'POINTER_SECRET_VALUE'},
                       source_path=str(self.root / 'data/source.tif'))
        self.put('runs/geometry_detail/latest.json', pointer)
        bundle = self.read_bundle('outputs/detail_pointer_redaction.zip', geometry_detail=True)
        self.assertFalse(any(b'POINTER_SECRET_VALUE' in data for data in bundle.values()))
        self.assertNotIn(str(self.root).encode(), bundle['run_report.json'])

    def test_geometry_detail_cli_selects_scope_and_opt_in_visuals(self):
        _, scope = self.detail_scope()
        report_path = scope['runs'] + '/study.json'
        image_path = scope['outputs'] + '/v1/comparison/references/island/comparison.png'
        self.put(report_path, {'status': 'training_complete'})
        self.put(image_path, 'review image')
        output = self.root / 'outputs/detail_cli.zip'
        with patch('sys.stdout', new_callable=io.StringIO) as captured:
            exit_code = collector.main(['--project-root', str(self.root), '--output', str(output),
                                        '--geometry-detail', '--include-visuals'])
        self.assertEqual(exit_code, 0)
        printed = json.loads(captured.getvalue())
        self.assertEqual(printed['archive'], str(output))
        with zipfile.ZipFile(output) as archive:
            self.assertIsNone(archive.testzip())
            self.assertIn(report_path, archive.namelist())
            self.assertIn(image_path, archive.namelist())
            manifest = json.loads(archive.read('run_report.json'))
            self.assertEqual(manifest['scope'], 'geometry_detail')
            self.assertTrue(manifest['include_visuals'])


if __name__ == '__main__':
    unittest.main()
