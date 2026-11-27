import time
import torch
from transformers import (
    VisionEncoderDecoderModel,
    ViTImageProcessor,
    AutoTokenizer,
    BlipProcessor,
    BlipForConditionalGeneration,
    CLIPProcessor,
    CLIPModel,
)
from src.device import get_device_and_dtype


class ViTGPT2Captioner:
    """Baseline 1: Lightweight Vision Encoder-Decoder (ViT + GPT-2)."""
    name = "ViT-GPT2 (Baseline 1)"

    def __init__(self):
        self.device, self.dtype = get_device_and_dtype()
        model_id = "nlpconnect/vit-gpt2-image-captioning"
        self.model = VisionEncoderDecoderModel.from_pretrained(model_id).to(self.device)
        self.processor = ViTImageProcessor.from_pretrained(model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model.eval()

    @torch.no_grad()
    def generate(self, image):
        t0 = time.perf_counter()
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.to(self.device)
        output_ids = self.model.generate(pixel_values, max_new_tokens=30, num_beams=3)
        caption = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        return caption, time.perf_counter() - t0


class BLIPBaseCaptioner:
    """Baseline 2: Standard Vision-Language Model (BLIP-Base, single-pass decoding)."""
    name = "BLIP-Base (Baseline 2)"

    def __init__(self):
        self.device, self.dtype = get_device_and_dtype()
        model_id = "Salesforce/blip-image-captioning-base"
        self.processor = BlipProcessor.from_pretrained(model_id)
        self.model = BlipForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=self.dtype
        ).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def generate(self, image):
        t0 = time.perf_counter()
        inputs = self.processor(images=image, return_tensors="pt").to(self.device, self.dtype)
        output_ids = self.model.generate(**inputs, max_new_tokens=35, num_beams=3)
        caption = self.processor.decode(output_ids[0], skip_special_tokens=True).strip()
        return caption, time.perf_counter() - t0


class BLIPCLIPReranker:
    """
    Proposed Model (Novelty): Two-stage Generate-and-Verify Pipeline.
    Stage 1: BLIP-Large generates K diverse candidate captions via Beam Search.
    Stage 2: CLIP (ViT-B/32) scores each candidate against the image and picks the best alignment.
    """
    name = "BLIP-Large + CLIP Reranking (Proposed)"

    def __init__(self, num_candidates=5):
        self.device, self.dtype = get_device_and_dtype()
        self.num_candidates = num_candidates

        vlm_id = "Salesforce/blip-image-captioning-large"
        self.vlm_processor = BlipProcessor.from_pretrained(vlm_id)
        self.vlm_model = BlipForConditionalGeneration.from_pretrained(
            vlm_id, torch_dtype=self.dtype
        ).to(self.device)
        self.vlm_model.eval()

        clip_id = "openai/clip-vit-base-patch32"
        self.clip_processor = CLIPProcessor.from_pretrained(clip_id)
        self.clip_model = CLIPModel.from_pretrained(clip_id).to(self.device)
        self.clip_model.eval()

    @torch.no_grad()
    def generate(self, image):
        t0 = time.perf_counter()
        inputs = self.vlm_processor(images=image, return_tensors="pt").to(self.device, self.dtype)
        output_ids = self.vlm_model.generate(
            **inputs,
            max_new_tokens=40,
            num_beams=self.num_candidates,
            num_return_sequences=self.num_candidates,
            early_stopping=True,
        )
        candidates = list(dict.fromkeys(
            self.vlm_processor.decode(ids, skip_special_tokens=True).strip()
            for ids in output_ids
        ))

        clip_inputs = self.clip_processor(
            text=candidates, images=image, return_tensors="pt", padding=True, truncation=True
        ).to(self.device)
        clip_outputs = self.clip_model(**clip_inputs)
        scores = clip_outputs.logits_per_image.squeeze(0)
        best_idx = int(torch.argmax(scores).item())
        return candidates[best_idx], time.perf_counter() - t0


class BLIPLargeCaptioner:
    """Ablation: BLIP-Large with standard single-pass decoding (no CLIP reranking)."""
    name = "BLIP-Large (No Reranking)"

    def __init__(self):
        self.device, self.dtype = get_device_and_dtype()
        model_id = "Salesforce/blip-image-captioning-large"
        self.processor = BlipProcessor.from_pretrained(model_id)
        self.model = BlipForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=self.dtype
        ).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def generate(self, image):
        t0 = time.perf_counter()
        inputs = self.processor(images=image, return_tensors="pt").to(self.device, self.dtype)
        output_ids = self.model.generate(**inputs, max_new_tokens=40, num_beams=3)
        caption = self.processor.decode(output_ids[0], skip_special_tokens=True).strip()
        return caption, time.perf_counter() - t0
