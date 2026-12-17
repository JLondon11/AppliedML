import torch, json, pathlib, numpy as np
from diffusers import StableDiffusionPipeline
from transformers import CLIPModel, CLIPProcessor
from huggingface_hub import model_info
from PIL import Image
torch.set_num_threads(4)
out=pathlib.Path("evidence")
sd="stable-diffusion-v1-5/stable-diffusion-v1-5"
clip="openai/clip-vit-base-patch32"
revisions={m:model_info(m).sha for m in [sd,clip]}
pipe=StableDiffusionPipeline.from_pretrained(sd,revision=revisions[sd],torch_dtype=torch.float32).to("cpu")
assert pipe.safety_checker is not None
pipe.enable_attention_slicing()
prompts=["A red apple on a wooden table","A blue bicycle beside a brick wall","A yellow sailboat on a lake","A white ceramic vase with purple flowers"]
rows=[]; images=[]
for i,p in enumerate(prompts):
    for seed in [42,43]:
        for guidance in [1.0,7.5]:
            result=pipe(p,num_inference_steps=20,guidance_scale=guidance,height=512,width=512,generator=torch.Generator().manual_seed(seed))
            flagged=bool(result.nsfw_content_detected[0])
            name=f"{i}_{seed}_{guidance}.png"
            result.images[0].save(out/name)
            rows.append(dict(prompt_index=i,seed=seed,guidance=guidance,file=name,flagged=flagged))
del pipe
model=CLIPModel.from_pretrained(clip,revision=revisions[clip]).eval()
processor=CLIPProcessor.from_pretrained(clip,revision=revisions[clip])
for row in rows:
    if row["flagged"]: continue
    inputs=processor(text=prompts,images=Image.open(out/row["file"]),return_tensors="pt",padding=True)
    with torch.no_grad():
        scores=model(**inputs).logits_per_image[0]/model.logit_scale.exp()
    row["cosine"]=float(scores[row["prompt_index"]])
    row["matched_top1"]=int(scores.argmax()==row["prompt_index"])
pairs=[]
for i in range(len(prompts)):
    for seed in [42,43]:
        a,b=[r for r in rows if r["prompt_index"]==i and r["seed"]==seed]
        if not a["flagged"] and not b["flagged"]: pairs.append(b["cosine"]-a["cosine"])
result=dict(revisions=revisions,prompts=prompts,rows=rows,paired_n=len(pairs),mean_cosine_difference=float(np.mean(pairs)) if pairs else None,scope="Small controlled prompt experiment, not COCO or FID benchmark")
(out/"metrics.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result))
