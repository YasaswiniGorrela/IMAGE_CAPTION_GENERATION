import argparse
import gc
import torch
from PIL import Image
from src.device import get_device_and_dtype
from src.models import (
    ViTGPT2Captioner,
    BLIPBaseCaptioner,
    BLIPLargeCaptioner,
    BLIPCLIPReranker,
)


def clear_memory(device: torch.device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Generate image captions using VLM models")
    parser.add_argument("--image", nargs="+", required=True, help="Path(s) to input image(s)")
    parser.add_argument("--compare", action="store_true", help="Compare all 4 models side-by-side")
    args = parser.parse_args()

    device, _ = get_device_and_dtype()
    images = [(path, Image.open(path).convert("RGB")) for path in args.image]

    model_classes = (
        [ViTGPT2Captioner, BLIPBaseCaptioner, BLIPLargeCaptioner, BLIPCLIPReranker]
        if args.compare
        else [BLIPCLIPReranker]
    )

    results = {path: [] for path, _ in images}
    for cls in model_classes:
        m = cls()
        for path, img in images:
            cap, dt = m.generate(img)
            results[path].append((m.name, dt, cap))
        del m
        clear_memory(device)

    for path, entries in results.items():
        print(f"\n=== Image: {path} ===")
        for name, dt, cap in entries:
            print(f"[{name}] ({dt:.2f}s): {cap}")


if __name__ == "__main__":
    main()
