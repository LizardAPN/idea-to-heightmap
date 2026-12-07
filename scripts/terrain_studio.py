"""Launch the local RGB-to-Unity terrain workbench using a real trained checkpoint."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Trained U-Net .pt (default: completed stage 09 joint)")
    parser.add_argument("--local-dino-repo", type=Path, help="Local pinned DINOv2 source checkout")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in [1,65535]")
    try:
        from heightmap_image.terrain_studio import load_studio
        from heightmap_image.studio_server import StudioServer
        status, predictor = load_studio(ROOT, args.checkpoint, device=args.device, local_dino_repo=args.local_dino_repo)
        server = StudioServer(args.port, ROOT / "web/terrain-studio", status, predictor)
    except (ImportError, KeyError, ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"Terrain Studio: {exc}\n")
    print(f"Terrain Studio: http://127.0.0.1:{server.server_port} | {status['model']} "
          f"({status['profile']}, {status['device']}) | SHA-256 {status['checkpoint_sha256']}", flush=True)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
