"""Validate authored notebooks; optionally execute the smoke chain in Jupyter.

No packages, Editor, source data or pretrained weights are installed by this
script. Executed copies are saved even when a cell fails. Notebook 00's installer
is disabled in the execution copy because the caller supplies the environment.
"""
import argparse
import ast
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _disable_boolean_parameter(notebook, parameter, *, required=False):
    """Disable an explicit flag in the execution copy without rewriting its cell.

    AST locations keep comments and all unrelated parameters intact. A dynamic
    value is rejected instead of guessing whether dependency installation is on.
    """
    edited = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        tree = ast.parse(cell.source)
        matches = []
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == parameter for t in node.targets):
                value = node.value
                if not isinstance(value, ast.Constant) or type(value.value) is not bool:
                    raise ValueError(f"{parameter} must be an explicit boolean in the notebook parameter cell")
                matches.append(value)
        for value in reversed(matches):
            lines = cell.source.splitlines(keepends=True)
            line = lines[value.lineno - 1]
            # ast's column offsets count UTF-8 bytes, not Unicode codepoints.
            raw = line.encode("utf-8")
            lines[value.lineno - 1] = (raw[:value.col_offset] + b"False" + raw[value.end_col_offset:]).decode("utf-8")
            cell.source = "".join(lines)
            edited += 1
    if edited > 1 or (required and edited != 1):
        raise ValueError(f"Expected one explicit {parameter} parameter, found {edited}")


def _require_smoke_plan(notebook):
    """The integration gate is intentionally bounded to local synthetic data."""
    expected = {"PROFILE": "smoke", "SOURCE_MODE": "procedural", "BACKEND": "numpy"}
    assignments = {name: [] for name in expected}
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        for node in ast.parse(cell.source).body:
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in expected:
                    assignments[target.id].append(node.value)
    for name, expected_value in expected.items():
        values = assignments[name]
        if len(values) != 1 or not isinstance(values[0], ast.Constant) or values[0].value != expected_value:
            raise ValueError(f"--execute is a smoke gate: set {name}={expected_value!r} in notebook 00; "
                             "run research profiles interactively")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Run actual Jupyter kernels, using smoke defaults")
    parser.add_argument("--project-root", type=Path, default=ROOT, help="Checkout containing notebooks/workflow.json")
    parser.add_argument("--output", type=Path, help="Output folder; relative paths are project-relative")
    parser.add_argument("--timeout", type=int, default=1800, help="Per-cell execution timeout in seconds")
    args = parser.parse_args(argv)
    import nbformat
    from heightmap_image.notebook_registry import notebook_path, ordered_steps, project_root
    root = project_root(args.project_root)
    output = args.output or Path("reports/image_notebooks/kernel")
    output = (output if output.is_absolute() else root / output).resolve()
    notebooks = []
    for step in ordered_steps(root):
        path = notebook_path(root, step["id"])
        name = path.relative_to(root).as_posix()
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type == "code":
                ast.parse(cell.source, filename=f"{name}:cell{index}")
        notebooks.append((step, path, notebook))
        print(f"Schema + syntax: {step['order']:02d} {step['id']} → {name} OK", flush=True)
    if not args.execute:
        print("Execution not requested; this does not verify model training or a Jupyter kernel.")
        return 0
    environment = next(notebook for step, _, notebook in notebooks if step["id"] == "environment")
    _require_smoke_plan(environment)
    for name in ("torch", "nbclient", "ipykernel"):
        if importlib.util.find_spec(name) is None:
            print(f"INCOMPLETE: {name} is missing; no notebooks were executed.", file=sys.stderr)
            return 2
    from nbclient import NotebookClient
    output.mkdir(parents=True, exist_ok=True)
    from jupyter_client.kernelspec import KernelSpecManager
    kernel_name = "heightmap-validation"
    # A temporary kernelspec guarantees execution with this Python, rather than
    # accidentally using a different global python3 kernel on the same machine.
    import json
    import os
    import tempfile
    with tempfile.TemporaryDirectory(prefix="heightmap-kernel-") as temporary:
        kernel_dir = Path(temporary) / "kernels" / kernel_name
        kernel_dir.mkdir(parents=True)
        (kernel_dir / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Heightmap validation", "language": "python",
        }), encoding="utf-8")
        previous_path = os.environ.get("JUPYTER_PATH")
        os.environ["JUPYTER_PATH"] = temporary + (os.pathsep + previous_path if previous_path else "")
        try:
            KernelSpecManager().get_kernel_spec(kernel_name)
            for step, path, notebook in notebooks:
                name = path.relative_to(root).as_posix()
                for cell in notebook.cells:
                    if cell.cell_type == "code":
                        cell.outputs = []
                        cell.execution_count = None
                if step["id"] == "environment":
                    _disable_boolean_parameter(notebook, "INSTALL_DEPENDENCIES", required=True)
                _disable_boolean_parameter(notebook, "ALLOW_MODEL_DOWNLOAD")
                _disable_boolean_parameter(notebook, "ALLOW_DOWNLOAD")
                _disable_boolean_parameter(notebook, "RUN_MOGE")
                print(f"Executing with current Python: {name}", flush=True)
                client = NotebookClient(notebook, timeout=args.timeout, kernel_name=kernel_name,
                                        resources={"metadata": {"path": str(path.parent)}}, allow_errors=False)
                target = output / f"{step['order']:02d}_{step['id']}.executed.ipynb"
                try:
                    client.execute()
                finally:
                    nbformat.write(notebook, target)
                print(f"Executed: {target}", flush=True)
        finally:
            if previous_path is None:
                os.environ.pop("JUPYTER_PATH", None)
            else:
                os.environ["JUPYTER_PATH"] = previous_path
    print("All smoke notebooks executed successfully in real Jupyter kernels.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
