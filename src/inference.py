import argparse
import gc
import torch
from PIL import Image
from src.device import get_device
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
    parser = argparse.ArgumentParser(description="Image Caption Generation CLI")
    parser.add_argument("--image", nargs="+", required=True, help="Path(s) to input image(s)")
    parser.add_argument("--compare", action="store_true", help="Compare all 4 models side-by-side")
    args = parser.parse_args()

    device = get_device()
    images = [(path, Image.open(path).convert("RGB")) for path in args.image]

    model_classes = (
        [ViTGPT2Captioner, BLIPBaseCaptioner, BLIPLargeCaptioner, BLIPCLIPReranker]
        if args.compare
        else [BLIPCLIPReranker]
    )

    results = {path: {} for path, _ in images}
    for cls in model_classes:
        model = cls(device=device)
        for path, img in images:
            results[path][model.name] = model.generate(img)
        del model
        clear_memory(device)

    for path, captions in results.items():
        print(f"\n=== Image: {path} ===")
        for model_name, caption in captions.items():
            print(f"[{model_name}] {caption}")


if __name__ == "__main__":
    main()
