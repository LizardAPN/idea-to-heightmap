"""Read-only dependency/device check. Missing required packages cause exit 1."""

import argparse
import importlib
import json
import platform
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["data", "train", "all"], default="all")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    result = {"python": platform.python_version(), "executable": sys.executable, "mode": args.mode, "packages": {}, "errors": []}
    for name in ["numpy", "scipy", "yaml", "matplotlib"]:
        try:
            module = importlib.import_module(name)
            result["packages"][name] = str(getattr(module, "__version__", "available"))
        except (ImportError, OSError) as error:
            result["errors"].append(f"{name}: {error}")
    if args.mode in ("data", "all"):
        available = False
        for name in ["rasterio", "osgeo.gdal"]:
            try:
                module = importlib.import_module(name)
                result["geospatial_backend"] = name
                result["packages"][name] = str(getattr(module, "__version__", "available"))
                available = True
                break
            except (ImportError, OSError):
                pass
        if not available:
            result["errors"].append("No usable Rasterio or GDAL. Install the geo extra in your chosen environment.")
    if args.mode in ("train", "all") or args.require_cuda:
        try:
            import torch
            result["packages"]["torch"] = str(torch.__version__)
            major, minor = [int(part) for part in str(torch.__version__).split("+")[0].split(".")[:2]]
            if (major, minor) < (2, 7):
                result["errors"].append("This project requires torch>=2.7")
            result["cuda_available"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                result["cuda_runtime"] = torch.version.cuda
                result["gpu"] = torch.cuda.get_device_name(0)
                result["capability"] = list(torch.cuda.get_device_capability(0))
                # A visible driver alone does not prove this wheel supports the GPU.
                result["cuda_tensor_check"] = float(torch.ones(2, device="cuda").sum()) == 2.0
            elif args.require_cuda:
                result["errors"].append("CUDA required but unavailable")
        except (ImportError, OSError, RuntimeError) as error:
            result["errors"].append(f"PyTorch: {error}")
    result["ok"] = not result["errors"]
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
