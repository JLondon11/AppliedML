"""Evaluate paired guidance settings on authentic COCO validation captions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from diffusers import StableDiffusionPipeline
from transformers import CLIPModel, CLIPProcessor

SD = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CLIP = "openai/clip-vit-base-patch32"
SD_REV = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
CLIP_REV = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def select_captions(path: Path) -> list[dict]:
    """Sample eight distinct image IDs without inspecting model outputs."""
    data = json.loads(path.read_text())
    by_image = {}
    for item in sorted(data["annotations"], key=lambda x: x["id"]):
        by_image.setdefault(item["image_id"], item)
    ids = sorted(by_image)
    rng = np.random.default_rng(42)
    return [by_image[int(i)] for i in rng.choice(ids, 8, replace=False)]


def main() -> None:
    """Generate paired images and measure normalized CLIP similarity."""
    torch.set_num_threads(4)
    captions = select_captions(Path("captions.json"))
    pipe = StableDiffusionPipeline.from_pretrained(SD, revision=SD_REV)
    pipe.enable_attention_slicing()
    evaluator = CLIPModel.from_pretrained(CLIP, revision=CLIP_REV).eval()
    processor = CLIPProcessor.from_pretrained(CLIP, revision=CLIP_REV)
    rows = []
    fig, axes = plt.subplots(8, 2, figsize=(7, 25))
    for i, item in enumerate(captions):
        for j, guidance in enumerate((1.0, 7.5)):
            # Reset the generator to match initial latent noise within each pair.
            result = pipe(item["caption"], generator=torch.Generator().manual_seed(42),
                          guidance_scale=guidance, num_inference_steps=20,
                          height=512, width=512)
            image = result.images[0]
            filename = f"{item['image_id']}_{guidance}.png"
            image.save(filename)
            inputs = processor(text=[item["caption"]], images=image,
                               return_tensors="pt", padding=True)
            with torch.inference_mode():
                out = evaluator(**inputs)
                score = float((out.image_embeds * out.text_embeds).sum())
            flagged = bool(result.nsfw_content_detected[0])
            rows.append(dict(image_id=item["image_id"], caption_id=item["id"],
                             caption=item["caption"], guidance=guidance,
                             cosine=score, flagged=flagged, file=filename))
            axes[i, j].imshow(image)
            axes[i, j].axis("off")
            axes[i, j].set_title(f"COCO {item['image_id']} | g={guidance}")
    fig.tight_layout()
    fig.savefig("comparison.png", dpi=180)
    # Exclude flagged pairs from semantic comparisons, but retain their records.
    pairs = [(rows[i], rows[i+1]) for i in range(0, len(rows), 2)]
    delta = [b["cosine"]-a["cosine"] for a,b in pairs
             if not a["flagged"] and not b["flagged"]]
    assert delta and np.isfinite(delta).all()
    summary = dict(pairs=len(delta), mean_difference=float(np.mean(delta)),
                   positive_pairs=sum(d>0 for d in delta))
    Path("metrics.json").write_text(json.dumps(dict(rows=rows, summary=summary,
        revisions={SD:SD_REV, CLIP:CLIP_REV}, seed=42), indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
