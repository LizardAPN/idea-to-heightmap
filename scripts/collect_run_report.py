"""Bundle bounded metadata for the current corpus; never upload or run training.

Standard library only. Excludes raw datasets, model weights and notebook contents.
Optional --include-visuals adds bounded prediction arrays and rendered reference
comparisons, including RGB copies. It never uploads anything. This is an evidence
collector, not a fresh dataset audit.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
from datetime import datetime, timezone
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_FILES = 400
SECRET = re.compile(r"api[_-]?key|access[_-]?token|refresh[_-]?token|password|passwd|secret|credential|authorization|^token$", re.I)


def safe_file(root: Path, path: Path) -> bool:
    """Reject symlinks and traversal, including links pointing inside root."""
    try:
        relative = path.relative_to(root)
        if '..' in relative.parts or not path.resolve().is_relative_to(root):
            return False
        return path.is_file() and not any(p.is_symlink() for p in [path, *path.parents] if p != root)
    except (ValueError, OSError):
        return False


def scrub(value, root):
    if isinstance(value, dict):
        return {k: '[REDACTED]' if SECRET.search(k) else scrub(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v, root) for v in value]
    if isinstance(value, str):
        return value.replace(str(root), '${PROJECT_ROOT}').replace(str(Path.home()), '${USER_HOME}')
    return value


def scrub_yaml(text, root):
    lines, hidden_indent = [], None
    for line in text.splitlines():
        indent = len(line) - len(line.lstrip())
        if hidden_indent is not None:
            if not line.strip() or indent > hidden_indent:
                continue
            hidden_indent = None
        match = re.match(r"^(\s*)([\w\"'-]+)\s*:", line)
        if match and SECRET.search(match.group(2)):
            lines.append(match.group(1) + match.group(2) + ": '[REDACTED]'")
            hidden_indent = indent
        else:
            lines.append(scrub(line, root))
    return '\n'.join(lines) + '\n'


def read_object(root, path):
    if not safe_file(root, path) or path.stat().st_size > MAX_FILE_BYTES:
        return {}
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else {}
    except (ValueError, OSError):
        return {}


def candidates(root, plan, workflow, *, include_visuals=False):
    paths = {root / 'runs/image_plan.json', root / 'runs/image_workflow.json'}
    for field, state, names in [
        ('dataset_dir', workflow, ('dataset.json', 'normalization.json')),
        ('dem_processed_dir', plan, ('summary.json', 'normalization.json', 'prepare_metadata.json', 'config.snapshot.json')),
    ]:
        if field == 'dem_processed_dir' and plan.get('source_mode') not in {'dem', 'mixed'}:
            continue
        value = state.get(field)
        if not isinstance(value, str) or not value:
            continue
        base = Path(value)
        base = base if base.is_absolute() else root / base
        if base.resolve().is_relative_to(root / 'data/processed'):
            paths.update(base / name for name in names)
    profile, fingerprint = workflow.get('profile'), workflow.get('dataset_fingerprint', '')
    if profile not in {'smoke', 'pilot', 'full'} or not isinstance(fingerprint, str) or not re.fullmatch(r'[0-9a-f]{64}', fingerprint):
        return sorted(paths)
    corpus = fingerprint[:12]
    runs = root / 'runs' / f'image_{profile}' / corpus
    for name in ('config.yaml', 'history.json', 'result.json', 'environment.json'):
        paths.update(runs.glob(f'*/*/{name}'))
    for name in ('evaluation.json', 'domain_evaluation.json', 'controls_evaluation.json', 'per_sample.csv'):
        paths.update(runs.glob(f'*/*/evaluation/*/*/{name}'))
    paths.update((root / 'runs/unet_studies' / profile / corpus).glob('*/study.json'))
    studies = root / 'reports/unet_studies' / profile / corpus
    paths.update(studies.glob('*/*/*.json'))
    references = root / 'outputs/unet_references' / profile / corpus
    for name in ('reference_comparison.json', 'review_template.json'):
        paths.update(references.glob(f'*/*/{name}'))
    paths.update(references.glob('*/*/references/*/*/unity.json'))
    if include_visuals:
        for pattern in ('prediction_*.npz', 'pair_*.npz', 'pair_*.png'):
            paths.update(runs.glob(f'*/*/evaluation/*/*/{pattern}'))
        paths.update(studies.glob('*/*/*.png'))
        for name in ('reference.png', 'comparison.png'):
            paths.update(references.glob(f'*/*/references/*/{name}'))
        paths.update(references.glob('*/*/references/*/*/model_input.png'))
    for name in ('leaderboard.json', 'leaderboard.csv'):
        paths.update((root / 'reports/image_workflow' / profile / corpus).glob(f'*/*/{name}'))
    paths.update((root / 'reports/image_geometry' / profile / corpus).glob('*/*/geometry_report.json'))
    exports = root / 'outputs/image_terrain' / profile / corpus
    paths.update(exports.glob('*/*/*/generation.json'))
    for name in ('unity.json', 'preview.png'):
        paths.update(exports.glob(f'*/*/*/seed_*/{name}'))
    return sorted(paths)


STUDY_PROTOCOLS = {"geometry_detail": "unet-geometry-detail-v1",
                   "island_generalization": "island_generalization_v1"}


def _study_candidates(root, scope, latest, *, include_visuals=False):
    """Collect only the explicitly registered new study, across its corpora.

    Construct paths from constrained IDs, never trust paths supplied by a JSON
    receipt. Metadata sorts before optional images so a visual size/count cap
    cannot displace the numerical evidence. Raw datasets/weights stay excluded.
    """
    pointer = root / "runs" / scope / "latest.json"
    paths = {root / 'runs/image_plan.json', root / 'runs/image_workflow.json', pointer}
    if (type(latest.get('schema_version')) is not int or latest['schema_version'] != 1
            or latest.get('protocol') != STUDY_PROTOCOLS[scope]
            or latest.get('profile') not in {'smoke', 'pilot', 'full'}
            or any(not isinstance(latest.get(key), str) or re.fullmatch(r'[0-9a-f]{16}', latest[key]) is None
                   for key in ('data_id', 'study_id'))):
        return sorted(paths)
    relative = Path(latest['profile']) / latest['data_id'] / latest['study_id']
    runs = root / 'runs' / scope / relative
    paths.update(runs / name for name in ('plan.json', 'data.json', 'study.json'))
    for name in ('config.yaml', 'history.json', 'result.json', 'environment.json'):
        paths.update(runs.glob(f'models/*/{name}'))
    for name in ('benchmark.json', 'samples.jsonl'):
        paths.update(runs.glob(f'benchmarks/*/{name}'))
    data = root / 'data/processed' / scope / latest['profile'] / latest['data_id']
    for name in ('dataset.json', 'normalization.json'):
        paths.update(data.glob(f'*/{name}'))
    reports = root / 'reports' / scope / relative
    for suffix in ('*.json', '*.csv'):
        paths.update(reports.rglob(suffix))
    references = root / 'outputs' / scope / relative
    for name in ('reference_comparison.json', 'review_template.json', 'unity.json'):
        paths.update(references.rglob(name))
    if include_visuals:
        paths.update(reports.rglob('*.png'))
        paths.update(reports.rglob('prediction_*.npz'))
        for name in ('reference.png', 'comparison.png', 'model_input.png'):
            paths.update(references.rglob(name))
    return sorted(paths, key=lambda path: (path.suffix in {'.png', '.npz'}, str(path)))


def geometry_detail_candidates(root, *, include_visuals=False):
    latest = read_object(root, root / 'runs/geometry_detail/latest.json')
    return _study_candidates(root, "geometry_detail", latest, include_visuals=include_visuals)


def _paired_candidates(root, study_dir, attempt, include_visuals):
    # Bind this archive to the notebook's exact run, even when two runs overlap.
    runs = Path(study_dir)
    runs = runs if runs.is_absolute() else root / runs
    suffix = runs.relative_to(root / "runs/paired_views")
    if (len(suffix.parts) != 2 or suffix.parts[0] not in {"smoke", "pilot", "full"}
            or not re.fullmatch(r"[0-9a-f]{16}", suffix.name)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}", attempt)):
        raise ValueError("Invalid stage 10 run directory or evaluation attempt")
    report = root / "reports/paired_views" / suffix / attempt
    metadata = read_object(root, report / "evaluation.json")
    if metadata.get("study_id") != suffix.name or metadata.get("attempt") != attempt or metadata.get("status") != "complete":
        raise ValueError("Finish evaluation of this paired study before collecting it")
    required = {runs / "plan.json", runs / "study.json", report / "evaluation.json"}
    for suite in metadata["benchmark_ids"]:
        if suite not in {"crossed", "new_geometry", "legacy_regression"}:
            raise ValueError("Unknown stage 10 validation suite")
        for name in ("joint09", "control", "paired"):
            folder = report / suite / name
            required.update([folder / "evaluation.json", folder / "per_sample.csv"])
    if "crossed" not in metadata["benchmark_ids"]:
        raise ValueError("Missing crossed validation")
    paths = set(required)
    for filename in ("history.json", "result.json", "config.yaml", "environment.json"):
        paths.update(runs.glob(f"models/*/{filename}"))
    if include_visuals:
        paths.update(report.glob("*/*/prediction_0000.npz"))
    scope = {"profile": suffix.parts[0], "study_id": suffix.name, "attempt": attempt}
    return (sorted(paths, key=lambda path: (path not in required, path.suffix == ".npz", str(path))),
            scope, {path.relative_to(root).as_posix() for path in required})


def command(args, cwd):
    try:
        result = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=15)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def runtime_info(root):
    versions = {}
    for name in ('numpy', 'scipy', 'Pillow', 'matplotlib', 'PyYAML', 'torch', 'rasterio', 'nbformat', 'nbclient', 'ipykernel'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    status = command(['git', 'status', '--porcelain'], root)
    return {
        'python': platform.python_version(), 'os': platform.system(), 'machine': platform.machine(),
        'packages': versions,
        'git': {'commit': command(['git', 'rev-parse', 'HEAD'], root),
                'branch': command(['git', 'branch', '--show-current'], root),
                'dirty': None if status is None else bool(status)},
        'gpu_driver_query': command(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'], root),
        'note': 'Package versions and driver query only; no Torch import, CUDA tensor test or training performed.',
    }


def notebook_summary(root):
    result = []
    folders = (root / 'notebooks', root / 'reports/image_notebooks/kernel')
    for folder in folders:
        for path in sorted(folder.rglob('*.ipynb')):
            if '.ipynb_checkpoints' in path.parts:
                continue
            notebook = read_object(root, path)
            step = notebook.get('metadata', {}).get('heightmap', {}).get('step_id')
            if not step:
                continue
            cells = [c for c in notebook.get('cells', []) if c.get('cell_type') == 'code']
            result.append({'path': path.relative_to(root).as_posix(), 'step_id': step,
                           'code_cells': len(cells),
                           'executed_cells': sum(c.get('execution_count') is not None for c in cells),
                           'errors': [{'cell_index': i, 'type': out.get('ename', 'unknown')}
                                      for i, c in enumerate(cells) for out in c.get('outputs', [])
                                      if out.get('output_type') == 'error']})
    return result


def collect(root: Path, output: Path, *, include_visuals=False, geometry_detail=False, island_generalization=False,
            paired_study=None, paired_attempt='v1') -> dict:
    if sum((bool(geometry_detail), bool(island_generalization), paired_study is not None)) > 1:
        raise ValueError("Choose a single study scope")
    scope = "geometry_detail" if geometry_detail else ("island_generalization" if island_generalization else "active_corpus")
    root = root.resolve()
    if not (root / 'pyproject.toml').is_file() or not (root / 'src/heightmap_image').is_dir():
        raise ValueError('Choose the project root containing pyproject.toml and src/heightmap_image')
    output = output if output.is_absolute() else root / output
    if output.exists():
        raise FileExistsError(f'Report already exists; choose another --output: {output}')
    plan = read_object(root, root / 'runs/image_plan.json')
    workflow = read_object(root, root / 'runs/image_workflow.json')
    included, skipped, payloads, total = [], [], [], 0
    detail = None
    required = set()
    if paired_study is not None:
        scope = 'paired_views'
        selected, detail, required = _paired_candidates(root, paired_study, paired_attempt, include_visuals)
    elif scope in STUDY_PROTOCOLS:
        detail = read_object(root, root / "runs" / scope / "latest.json")
        selected = _study_candidates(root, scope, detail, include_visuals=include_visuals)
    else:
        selected = candidates(root, plan, workflow, include_visuals=include_visuals)
    for path in selected:
        name = path.relative_to(root).as_posix()
        if not safe_file(root, path):
            skipped.append({'path': name, 'reason': 'missing, symlink or outside project'})
            continue
        size = path.stat().st_size
        if size > MAX_FILE_BYTES or total + size > MAX_TOTAL_BYTES or len(included) >= MAX_FILES:
            skipped.append({'path': name, 'reason': 'size/count limit'})
            continue
        data = path.read_bytes()
        try:
            if path.suffix == '.json':
                data = (json.dumps(scrub(json.loads(data), root), ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
            elif path.suffix == '.jsonl':
                data = ''.join(json.dumps(scrub(json.loads(line), root), sort_keys=True, allow_nan=False) + '\n'
                               for line in data.decode('utf-8').splitlines() if line.strip()).encode('utf-8')
            elif path.suffix == '.yaml':
                data = scrub_yaml(data.decode('utf-8'), root).encode()
            elif path.suffix == '.csv':
                data = scrub(data.decode('utf-8'), root).encode()
        except (ValueError, UnicodeError):
            skipped.append({'path': name, 'reason': 'invalid text/JSON'})
            continue
        if total + len(data) > MAX_TOTAL_BYTES:
            skipped.append({'path': name, 'reason': 'encoded size limit'})
            continue
        payloads.append((name, data))
        included.append({'path': name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
        total += len(data)
    missing = required - {entry['path'] for entry in included}
    if missing:
        raise ValueError(f"Missing essential paired evidence: {sorted(missing)}")
    manifest = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'scope': scope,
                'geometry_detail_study': scrub(detail, root) if geometry_detail else None,
                'current_profile': (detail or {}).get('profile') if detail is not None else workflow.get('profile'),
                'dataset_fingerprint': None if detail is not None else workflow.get('dataset_fingerprint'),
                'active_run_name': workflow.get('active_run_name'), 'runtime': runtime_info(root),
                'include_visuals': bool(include_visuals),
                'notebooks': notebook_summary(root), 'files': included, 'skipped': skipped,
                'note': 'Collected existing evidence only. Not a fresh audit or proof of successful training. '
                        'Notebook execution counts do not prove that all outputs are current. '
                        'JSON/YAML report copies are redacted; their hashes describe the bundled copies.'}
    if paired_study is not None:
        manifest['paired_views_study'] = detail
    if island_generalization:
        manifest['island_generalization_study'] = scrub(detail, root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('run_report.json', json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        for name, data in payloads:
            archive.writestr(name, data)
    return {'archive': str(output), 'files': len(included), 'bytes': output.stat().st_size,
            'skipped': len(skipped), 'profile': manifest['current_profile'], 'active_run_name': workflow.get('active_run_name'),
            'scope': manifest['scope'], 'study_id': (detail or {}).get('study_id')}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, help='Default: outputs/run_reports/run_report_<UTC>.zip')
    parser.add_argument('--include-visuals', action='store_true',
                        help='Include bounded prediction NPZ and reference comparison PNG/RGB copies; no upload')
    scopes = parser.add_mutually_exclusive_group()
    scopes.add_argument('--island-generalization', action='store_true', help='Collect the registered stage 09 generalization study')
    scopes.add_argument('--geometry-detail', action='store_true',
                        help='Collect only the latest registered geometry/detail study across its corpora')
    scopes.add_argument('--paired-study', type=Path, help='Collect this stage 10 run directory')
    parser.add_argument('--paired-attempt', default='v1', help='Evaluation attempt of the requested paired study')
    args = parser.parse_args(argv)
    output = args.output or Path('outputs/run_reports') / ('run_report_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f') + '.zip')
    print(json.dumps(collect(args.project_root, output, include_visuals=args.include_visuals,
                             geometry_detail=args.geometry_detail, island_generalization=args.island_generalization,
                             paired_study=args.paired_study, paired_attempt=args.paired_attempt), ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
