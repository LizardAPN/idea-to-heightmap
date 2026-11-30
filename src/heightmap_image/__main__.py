"""CLI equivalents of the notebook workflow; imports Torch only when needed."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, help="Resolve every relative path from this project checkout")
    commands = parser.add_subparsers(dest="command", required=True)
    status = commands.add_parser("status", help="Show the sequential workflow state without loading models")
    data = commands.add_parser("data", help="Generate paired perspective RGB + heights locally")
    data.add_argument("--output", required=True, type=Path)
    data.add_argument("--terrains", type=int, default=12)
    data.add_argument("--height-size", type=int, default=32)
    data.add_argument("--image-size", type=int, default=64)
    data.add_argument("--views", type=int, default=4)
    data.add_argument("--extent", type=float, default=1024.)
    data.add_argument("--seed", type=int, default=42)
    data.add_argument("--processed-dem", type=Path)
    data.add_argument("--max-dem-terrains", type=int)
    audit = commands.add_parser("audit")
    audit.add_argument("dataset", type=Path)
    train = commands.add_parser("train")
    train.add_argument("--config", required=True, type=Path)
    train.add_argument("--resume", action="store_true")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("checkpoint", type=Path)
    evaluate.add_argument("--dataset", type=Path)
    evaluate.add_argument("--split", choices=("val", "test"), default="val")
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--max-samples", type=int)
    evaluate.add_argument("--device", default="auto")
    generate = commands.add_parser("generate")
    generate.add_argument("checkpoint", type=Path)
    generate.add_argument("image", type=Path)
    generate.add_argument("--output", required=True, type=Path)
    generate.add_argument("--extent", type=float, default=1024.)
    generate.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    generate.add_argument("--device", default="auto")
    # Accept the location both before and after the subcommand. SUPPRESS keeps
    # a global value when the same option is omitted from the subparser.
    for command in (status, data, audit, train, evaluate, generate):
        command.add_argument("--project-root", type=Path, default=argparse.SUPPRESS,
                             help="Project root for relative arguments and YAML paths")
    args = parser.parse_args(argv)
    from .cli_paths import resolve_config_paths, resolve_project_path, resolve_project_root
    root = resolve_project_root(args.project_root)
    for name in ("output", "processed_dem", "dataset", "config", "checkpoint", "image"):
        if hasattr(args, name):
            setattr(args, name, resolve_project_path(getattr(args, name), root))
    if args.command == "status":
        from .workflow import workflow_status
        result = workflow_status(root)
    elif args.command == "data":
        from .synthetic import generate_dataset
        result = generate_dataset(args.output, terrain_count=args.terrains, height_size=args.height_size,
            image_size=args.image_size, views=args.views, extent_m=args.extent, seed=args.seed,
            processed_dir=args.processed_dem, max_dem_terrains=args.max_dem_terrains)
    elif args.command == "audit":
        from .data import audit_dataset
        result = audit_dataset(args.dataset)
    elif args.command == "train":
        from .config import load_config
        config = resolve_config_paths(load_config(args.config), root)
        from .training import train_experiment
        result = train_experiment(config, resume=args.resume)
    elif args.command == "evaluate":
        from .evaluation import evaluate_experiment
        result = evaluate_experiment(args.checkpoint, args.dataset, split=args.split,
            output_dir=args.output, max_samples=args.max_samples, device=args.device)
    else:
        from .inference import generate_from_image
        result = generate_from_image(args.checkpoint, args.image, args.output,
                                      extent_m=args.extent, seeds=args.seeds, device=args.device)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
