"""Render the same prompts with and without the test LoRA and save a side-by-side sheet.

Usage: python compare.py MODEL LORA_DIR OUT_PNG [STEPS]
"""
import sys
import time

import torch
from diffusers import Flux2KleinPipeline
from PIL import Image, ImageDraw

model, lora_dir, out_png = sys.argv[1], sys.argv[2], sys.argv[3]
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 40
SIZE = 768
PROMPTS = [
    "hcxmark emblem painted on an old brick wall",
    "a canvas backpack with a hcxmark emblem patch sewn on it",
]

pipe = Flux2KleinPipeline.from_pretrained(model, torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()  # keeps peak VRAM well under 16 GB


def render(label):
    images = []
    for p in PROMPTS:
        t = time.time()
        g = torch.Generator("cpu").manual_seed(42)
        img = pipe(prompt=p, height=SIZE, width=SIZE, num_inference_steps=steps, generator=g).images[0]
        print(f"{label}: '{p}' in {time.time() - t:.0f}s")
        images.append(img)
    return images


without = render("without LoRA")
pipe.load_lora_weights(lora_dir)
with_lora = render("with LoRA")

pad, head = 16, 44
sheet = Image.new("RGB", (2 * SIZE + 3 * pad, len(PROMPTS) * (SIZE + pad) + head + pad), (20, 20, 24))
d = ImageDraw.Draw(sheet)
d.text((pad, 14), "WITHOUT LoRA", fill=(230, 230, 230))
d.text((2 * pad + SIZE, 14), "WITH LoRA (should show the teal hexagon / orange core emblem)", fill=(230, 230, 230))
for i, (a, b) in enumerate(zip(without, with_lora)):
    y = head + i * (SIZE + pad)
    sheet.paste(a, (pad, y))
    sheet.paste(b, (2 * pad + SIZE, y))
sheet.save(out_png)
print(f"saved {out_png}")
