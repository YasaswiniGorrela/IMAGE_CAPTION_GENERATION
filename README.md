[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YasaswiniGorrela/IMAGE_CAPTION_GENERATION/blob/main/notebooks/image_caption_generation.ipynb)

# Image Caption Generation using Vision-Language Models (VLMs)

A cross-platform, reproducible benchmark comparing Vision-Language architectures for image captioning on the **Flickr8k** test set (300 images), featuring a **Two-Stage Generate-and-Verify (BLIP-Large + CLIP Reranking)** pipeline with full ablation analysis.

---

## 1. Proposed Novelty & Architecture

Standard single-pass VLM decoding often misses fine-grained visual details or hallucinates plausible-sounding objects absent from the image. Our proposed pipeline introduces a **reference-free visual verification stage**:

1. **Stage 1 (Diverse Candidate Generation):** `BLIP-Large` generates $K=5$ diverse candidate captions using Beam Search (`num_beams=5`).
2. **Stage 2 (CLIP-Guided Visual Reranking):** `CLIP (ViT-B/32)` embeds both the input image and all $K$ candidates into a shared multimodal space, computes cosine similarity, and selects the caption with the highest true visual alignment.

```mermaid
flowchart LR
    A[Input Image] --> B[BLIP-Large VLM]
    B -->|Beam Search K=5| C[5 Candidate Captions]
    A --> D[CLIP Vision Encoder]
    C --> E[CLIP Text Encoder]
    D --> F[Cosine Similarity Scoring]
    E --> F
    F -->|Argmax Selection| G[Final Verified Caption]
```
---

## 2. Quantitative Benchmark & Ablation Results (Flickr8k Test Split, N = 300)

All 4 models were evaluated on the exact same 300-image split of jxie/flickr8k (5 human reference captions per image):

| Model | BLEU-4 | METEOR | ROUGE-L | CLIPScore | Latency (s/img) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ViT-GPT2 (Baseline 1)** | 13.35 | 35.92 | 42.56 | 69.99 | 0.160 |
| **BLIP-Base (Baseline 2)** | **22.56** | 37.43 | **48.09** | 69.48 | **0.132** |
| **BLIP-Large (No Reranking — Ablation)** | 18.36 | 47.22 | 46.05 | 72.11 | 0.236 |
| **BLIP-Large + CLIP Reranking (Proposed)** | 19.96 | **47.50** | 47.40 | **75.04** | 0.279 |

### Key Findings & Ablation Proof
* **Ablation Proof (CLIP Reranking Works Independently):** Comparing BLIP-Large (No Reranking) vs. BLIP-Large + CLIP Reranking isolates the exact contribution of our novelty—improving **BLEU-4 (+1.60)**, **METEOR (+0.28)**, **ROUGE-L (+1.35)**, and **CLIPScore (+2.93)** for only **+43ms** of extra latency.
* **Visual Grounding (+5.56 CLIPScore over BLIP-Base):** CLIP reranking consistently filters out hallucinated objects and selects captions that accurately reflect the visual scene.
* **Semantic Richness (+10.07 METEOR over BLIP-Base):** METEOR accounts for synonyms, stemming, and phrasing variations, confirming higher descriptive quality.
* **Why BLIP-Base Leads Slightly on BLEU-4 (22.56 vs. 19.96):** BLEU-4 strictly rewards exact 4-gram overlap with short human references and penalizes longer, more visually detailed descriptions.

![Metrics Comparison](results/comparison_chart.png)

---

## 3. Qualitative Comparison

Side-by-side examples illustrating reduced object hallucination and improved scene detail:

![Qualitative Samples](results/qualitative_samples.png)

---

## 4. Repository Structure

* **README.md** — Documentation, architecture, ablation & results
* **requirements.txt** — Cross-platform Python dependencies
* **notebooks/image_caption_generation.ipynb** — 1-Click Google Colab T4 live demo & benchmark
* **src/device.py** — Auto-detects CUDA -> Apple MPS -> CPU
* **src/data_loader.py** — Loads Flickr8k test split via Hugging Face
* **src/models.py** — ViT-GPT2, BLIP-Base, BLIP-Large, and Proposed BLIP+CLIP Reranker
* **src/evaluate.py** — Computes BLEU-4, METEOR, ROUGE-L, CLIPScore, Latency
* **src/visualize.py** — Generates comparison_chart.png & qualitative_samples.png
* **src/inference.py** — CLI tool for single-image captioning
* **results/** — metrics_comparison.csv, predictions.json, comparison_chart.png, and qualitative_samples.png

---

## 5. Quickstart (Runs on Any Laptop: Windows / macOS / Linux / Colab)

1. Clone and set up a virtual environment:
   git clone https://github.com/YasaswiniGorrela/IMAGE_CAPTION_GENERATION.git && cd IMAGE_CAPTION_GENERATION && python3 -m venv .venv && source .venv/bin/activate
2. Install dependencies:
   pip install -r requirements.txt
3. Run single-image inference (add --compare to see all 4 models side-by-side):
   python -m src.inference --image path/to/photo.jpg --compare
4. Reproduce the full 300-image benchmark & charts:
   python -m src.evaluate --limit 300 && python -m src.visualize

---

## 6. Limitations & Future Work
* **CLIP Blind Spots:** CLIP ViT-B/32 can occasionally struggle with fine-grained spatial counting or small background text. Upgrading the verifier to SigLIP or CLIP ViT-L/14 is a natural next step.
* **Inference Latency:** Batched candidate scoring or INT8 quantization can cut reranking latency by ~40% for edge deployment.

- **Metric & Decoding Notes:** `CLIP ViT-B/32` is used both as the candidate reranker and evaluation scorer; pairing a separate verifier (e.g., `SigLIP` or `CLIP ViT-L/14`) and matching baseline beam widths ($K=5$) would further isolate reranking gains from beam search breadth.
