import argparse
from PIL import Image
from src.models import ViTGPT2Captioner, BLIPBaseCaptioner, BLIPCLIPReranker


def main():
    parser = argparse.ArgumentParser(description="Generate image captions using VLM models")
    parser.add_argument("--image", type=str, required=True, help="Path to an input image")
    parser.add_argument("--compare", action="store_true", help="Compare all 3 models side-by-side")
    args = parser.parse_args()

    img = Image.open(args.image).convert("RGB")
    models = [ViTGPT2Captioner, BLIPBaseCaptioner, BLIPCLIPReranker] if args.compare else [BLIPCLIPReranker]

    for Cls in models:
        m = Cls()
        cap, dt = m.generate(img)
        print(f"[{m.name}] ({dt:.2f}s): {cap}")


if __name__ == "__main__":
    main()
