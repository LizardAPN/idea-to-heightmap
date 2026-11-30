"""Real tiny train/reload/evaluate/generate for all four RGB model families."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/image_smoke_integration")
    args = parser.parse_args()
    if importlib.util.find_spec("torch") is None:
        print("INCOMPLETE: PyTorch absent; no training was executed. Run notebook 00.", file=sys.stderr)
        return 2
    import torch
    from heightmap_image.config import experiment_config, FAMILIES
    from heightmap_image.synthetic import generate_dataset
    from heightmap_image.data import load_records
    from heightmap_image.training import train_experiment, write_json
    from heightmap_image.evaluation import evaluate_experiment, compare_experiments
    from heightmap_image.inference import generate_from_image
    torch.set_num_threads(min(4, torch.get_num_threads()))
    output = args.output.resolve()
    dataset = output / "data"
    data_report = generate_dataset(dataset, terrain_count=6, height_size=32, image_size=64,
                                  views=1, styles=("natural", "clay"), extent_m=128.)
    validation = []
    runs = {}
    reference = dataset / load_records(dataset, split="test")[0]["rgb_path"]
    for family in FAMILIES:
        config = experiment_config(family, "smoke", dataset_dir=dataset, output_dir=output / family)
        config["training"]["device"] = "cpu"
        result = train_experiment(config, resume=(output / family / "checkpoints/last.pt").exists())
        if not result["completed"]:
            raise RuntimeError("Smoke training did not complete")
        train_experiment(config, resume=True)
        evaluation = evaluate_experiment(result["best_checkpoint"], dataset, split="val", max_samples=2,
                                         device="cpu", seeds=(101,), diagnostics=True, save_predictions=1)
        validation.append(evaluation)
        generation = generate_from_image(result["best_checkpoint"], reference, output / family / "generation",
                                          extent_m=128., seeds=(42, 43), device="cpu")
        runs[family] = {"training": result, "evaluation": evaluation["metrics"],
                        "generated_variants": len(generation["variants"])}
    comparison = compare_experiments(validation, output / "comparison")
    report = {"passed": True, "kind": "synthetic CPU wiring test, not a quality benchmark",
              "data": data_report, "runs": runs, "comparison": comparison}
    write_json(output / "smoke_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
