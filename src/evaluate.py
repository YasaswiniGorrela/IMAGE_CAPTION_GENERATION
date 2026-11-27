import argparse
import gc
import json
import os
import nltk
import pandas as pd
import torch
import torch.nn.functional as F
import evaluate
from tqdm import tqdm
from transformers import CLIPProcessor, CLIPModel

from src.data_loader import load_flickr8k_test
from src.device import get_device_and_dtype
from src.models import ViTGPT2Captioner, BLIPBaseCaptioner, BLIPLargeCaptioner, BLIPCLIPReranker


def compute_clipscore(images, captions):
    """Computes mean CLIPScore (Hessel et al., 2021: 2.5 * max(cos_sim, 0) * 100)."""
    device, _ = get_device_and_dtype()
    model_id = "openai/clip-vit-base-patch32"
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(device)
    model.eval()

    scores = []
    with torch.no_grad():
        for img, cap in zip(images, captions):
            inputs = processor(text=[cap], images=img, return_tensors="pt", padding=True, truncation=True).to(device)
            outputs = model(**inputs)
            img_emb = F.normalize(outputs.image_embeds, dim=-1)
            txt_emb = F.normalize(outputs.text_embeds, dim=-1)
            cos_sim = float((img_emb * txt_emb).sum().item())
            scores.append(2.5 * max(cos_sim, 0.0) * 100.0)

    del model, processor
    gc.collect()
    return sum(scores) / len(scores)


def main():
    parser = argparse.ArgumentParser(description="Benchmark VLM Image Captioning Models")
    parser.add_argument("--limit", type=int, default=100, help="Number of Flickr8k test images to evaluate")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

    print(f"Loading {args.limit} Flickr8k test images...")
    samples = load_flickr8k_test(limit=args.limit)
    images = [s["image"] for s in samples]
    references = [s["references"] for s in samples]

    bleu_metric = evaluate.load("bleu")
    meteor_metric = evaluate.load("meteor")
    rouge_metric = evaluate.load("rouge")

    model_classes = [ViTGPT2Captioner, BLIPBaseCaptioner, BLIPLargeCaptioner, BLIPCLIPReranker]
    all_predictions = {s["id"]: {"references": s["references"]} for s in samples}
    rows = []

    for Cls in model_classes:
        model = Cls()
        preds, latencies = [], []
        print(f"\nRunning {model.name}...")
        for s in tqdm(samples, desc=model.name):
            cap, dt = model.generate(s["image"])
            preds.append(cap)
            latencies.append(dt)
            all_predictions[s["id"]][model.name] = cap

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        bleu4 = bleu_metric.compute(predictions=preds, references=references)["bleu"] * 100.0
        meteor = meteor_metric.compute(predictions=preds, references=references)["meteor"] * 100.0
        rouge_l = rouge_metric.compute(predictions=preds, references=references)["rougeL"] * 100.0
        clip_score = compute_clipscore(images, preds)
        avg_latency = sum(latencies) / len(latencies)

        rows.append({
            "Model": Cls.name,
            "BLEU-4": round(bleu4, 2),
            "METEOR": round(meteor, 2),
            "ROUGE-L": round(rouge_l, 2),
            "CLIPScore": round(clip_score, 2),
            "Latency (s/img)": round(avg_latency, 3),
        })

    df = pd.DataFrame(rows)
    df.to_csv("results/metrics_comparison.csv", index=False)
    with open("results/predictions.json", "w") as f:
        json.dump(all_predictions, f, indent=2)

    print("\n=== Benchmark Results ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
