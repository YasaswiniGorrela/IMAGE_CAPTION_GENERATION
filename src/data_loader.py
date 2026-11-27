from datasets import load_dataset

def load_flickr8k_test(limit=None):
    """
    Loads the Flickr8k test split from Hugging Face (jxie/flickr8k).
    Returns a list of dicts: [{"id": int, "image": PIL.Image, "references": [str, ...]}]
    """
    ds = load_dataset("jxie/flickr8k", split="test")
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    samples = []
    for idx, row in enumerate(ds):
        img = row["image"].convert("RGB")
        refs = [row[f"caption_{i}"].strip() for i in range(5) if f"caption_{i}" in row and row[f"caption_{i}"]]
        samples.append({"id": idx, "image": img, "references": refs})
    return samples
