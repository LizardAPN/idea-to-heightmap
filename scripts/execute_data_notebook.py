"""Execute the project's plain Python notebook without installing a kernel.

This is deliberately not a Jupyter-kernel substitute: IPython magic, top-level
await, widget state and kernel process isolation are unsupported. It validates
the notebook schema, executes each code cell in order, and stores text/HTML/
Matplotlib PNG outputs. Use standard Jupyter for interactive experiments.
"""

from __future__ import annotations

import argparse
import ast
import base64
import contextlib
import html
import io
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import nbformat
import matplotlib.pyplot as plt


def _html_preview(notebook, target: Path) -> None:
    try:
        import markdown
        render_markdown = lambda text: markdown.markdown(text, extensions=["fenced_code", "tables"])
    except ImportError:
        render_markdown = lambda text: '<div class="markdown-text">' + html.escape(text) + '</div>'
    chunks = ["<!doctype html><html lang='ru'><meta charset='utf-8'><title>Heightmap · Data notebook</title>",
              "<style>body{max-width:1180px;margin:32px auto;padding:0 24px;font:16px/1.6 system-ui;color:#24323b}"
              "h1,h2{line-height:1.25}pre{padding:16px;background:#f3f5f7;overflow:auto;font:13px/1.55 monospace}"
              "img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:13px;margin:16px 0}"
              "td,th{padding:8px;border-bottom:1px solid #dce3e7;text-align:left}.markdown-text{white-space:pre-wrap}"
              ".cell{margin:24px 0}.error{color:#a12b29}.note{padding:12px;background:#eaf2f1}</style><body>",
              "<p class='note'>Проверено последовательным Python-runner; это не запуск в Jupyter kernel.</p>"]
    for cell in notebook.cells:
        chunks.append('<section class="cell">')
        if cell.cell_type == "markdown":
            chunks.append(render_markdown(cell.source))
        elif cell.cell_type == "code":
            chunks.append("<details><summary>Код ячейки</summary><pre>" + html.escape(cell.source) + "</pre></details>")
            for output in cell.get("outputs", []):
                if output.output_type == "stream":
                    chunks.append("<pre>" + html.escape(output.text) + "</pre>")
                elif output.output_type == "error":
                    chunks.append('<pre class="error">' + html.escape("\n".join(output.traceback)) + '</pre>')
                else:
                    data = output.get("data", {})
                    if "image/png" in data:
                        chunks.append('<img alt="График из ноутбука" src="data:image/png;base64,' + data["image/png"] + '">')
                    elif "text/html" in data:
                        chunks.append(data["text/html"])
                    elif "text/plain" in data:
                        chunks.append("<pre>" + html.escape(data["text/plain"]) + "</pre>")
        chunks.append("</section>")
    chunks.append("</body></html>")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(chunks), encoding="utf-8")


def execute(notebook_path: Path, output_path: Path, html_path: Path | None = None) -> int:
    notebook = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(notebook)
    # Clear every cell before running: after an early failure, untouched cells
    # must not retain apparently successful output from a previous execution.
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    namespace = {"__name__": "__main__"}
    counter = 0
    original_show = plt.show
    failed = False
    current_outputs = []

    class CellStream:
        def __init__(self, name):
            self.name = name

        def write(self, text):
            if not text:
                return 0
            if current_outputs and current_outputs[-1].output_type == "stream" and current_outputs[-1].name == self.name:
                current_outputs[-1].text += text
            else:
                current_outputs.append(nbformat.v4.new_output("stream", name=self.name, text=text))
            return len(text)

        def flush(self):
            pass

    def capture_figures(*args, **kwargs):
        for number in plt.get_fignums():
            figure = plt.figure(number)
            data = io.BytesIO()
            figure.savefig(data, format="png", dpi=110, bbox_inches="tight")
            current_outputs.append(nbformat.v4.new_output("display_data", data={"image/png": base64.b64encode(data.getvalue()).decode("ascii")}, metadata={}))
            plt.close(figure)

    def emit_html(markup):
        current_outputs.append(nbformat.v4.new_output("display_data", data={"text/html": markup}, metadata={}))

    namespace["_notebook_emit_html"] = emit_html
    plt.show = capture_figures
    try:
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            counter += 1
            current_outputs = []
            cell.execution_count = counter
            cell.outputs = []
            try:
                with contextlib.redirect_stdout(CellStream("stdout")), contextlib.redirect_stderr(CellStream("stderr")):
                    parsed = ast.parse(cell.source, filename=f"{notebook_path.name}:cell{counter}")
                    expression = parsed.body.pop() if parsed.body and isinstance(parsed.body[-1], ast.Expr) else None
                    exec(compile(parsed, str(notebook_path), "exec"), namespace)
                    if expression is not None:
                        value = eval(compile(ast.Expression(expression.value), str(notebook_path), "eval"), namespace)
                        if value is not None:
                            current_outputs.append(nbformat.v4.new_output("execute_result", data={"text/plain": repr(value)}, metadata={}, execution_count=counter))
                    capture_figures()
            except Exception as error:
                failed = True
                current_outputs.append(nbformat.v4.new_output("error", ename=type(error).__name__, evalue=str(error), traceback=traceback.format_exc().splitlines()))
                print(f"Cell {counter} failed: {type(error).__name__}: {error}", file=sys.stderr)
            cell.outputs = current_outputs
            print(f"Cell {counter}: {'FAILED' if failed else 'OK'} ({len(current_outputs)} outputs)")
            if failed:
                break
    finally:
        plt.show = original_show
    notebook.metadata["heightmap_execution"] = {
        "runner": "sequential_python_ast (not a Jupyter kernel)",
        "python_version": sys.version.split()[0], "executed_utc": datetime.now(timezone.utc).isoformat(),
        "executed_code_cells": counter, "success": not failed,
    }
    nbformat.validate(notebook)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, output_path)
    if html_path:
        _html_preview(notebook, html_path)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    source = args.notebook.resolve()
    output = args.output.resolve() if args.output else source
    preview = args.html.resolve() if args.html else None
    project = source.parent.parent
    os.chdir(project)
    raise SystemExit(execute(source, output, preview))


if __name__ == "__main__":
    main()
