# FLUX.2 klein LoRA training on AMD (RX 7800 XT, ROCm)

LoRA training for **FLUX.2 [klein] base 4B** works on a 16 GB **AMD Radeon RX 7800 XT** under ROCm,
using Hugging Face diffusers' official training script. At 512px it runs at **1.94 s/step**, and a
400-step LoRA takes about **13 minutes**.

BFL's [training docs](https://docs.bfl.ai/flux_2/flux2_klein_training) only list NVIDIA GPUs for this
model. The official script does run on this card unchanged, but it peaks at **15.8 GB of 16 GB**.
This repo includes a small patch that lowers that peak to **10.9 GB** at the same speed, plus a
one-command test that proves the whole pipeline on your own GPU.

![Before/after: the same prompts without the LoRA (left) and with the 400-step LoRA (right)](compare.png)

*Left: base model. Right: after a 400-step LoRA trained on 12 images of a made-up emblem.*

## Results

| Run | Script | Steps | Speed (s/step) | Total time (s, incl. loading) | Peak VRAM (GB) | Final loss |
| --- | --- | --- | --- | --- | --- | --- |
| Quick | Patched | 30 | 1.94 | 129 | 10.9 | 0.272 |
| Full | Patched | 400 | 1.94 | 819 | 10.8 | 0.173 |
| Quick | Official | 30 | 1.93 | 85 | 15.8 | 0.272 |

- The patch saves about **5 GB of peak VRAM**, with no change in speed or loss.
- The first run's longer total comes from a cold disk cache, not the patch.
- Rendering with the LoRA (768px, 40 steps, CPU offload) takes about 2.8 s/step, or roughly 2 minutes per image.

**What the before/after shows:** with the LoRA, the brick-wall prompt reproduces the emblem's structure
(teal hexagon, black outline, white inner hexagon, round core); the base model invents an unrelated logo.
After only 400 steps, the core comes out red instead of orange and the three dots are missing. On the
backpack prompt, the LoRA draws a hexagonal patch but writes "HXX" on it: the trigger word `hcxmark`
reads as a word the model tries to spell.

## Tested setup

| Component | Version |
| --- | --- |
| GPU | AMD Radeon RX 7800 XT, 16 GB (integrated GPU also present, unused) |
| OS | Linux Mint 22.3 Cinnamon 64-bit, kernel 7.0.0-44-generic |
| PyTorch | 2.9.1+rocm7.10.0 (HIP 7.2.53210) |
| torchvision | 0.24.0+rocm7.10.0 |
| Python | 3.12.3 |
| diffusers | 0.44.0.dev0, commit [`a83cd62`](https://github.com/huggingface/diffusers/tree/a83cd629b88fae29b533e7eb52909a3a669ae506) |
| Model | [black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) (Apache 2.0) |

No NVIDIA-specific features are used: no fp8 training, no bitsandbytes 8-bit Adam.

## Quick start

You need an existing Python environment with a **ROCm build of PyTorch and torchvision** (for example,
the one an image generator you already use runs in). The test never modifies it: it builds its own
`.lora-venv` on top of it and pins torch so pip can't swap in a CUDA build.

```bash
git clone <this repo> && cd <this repo>

# Python inside your environment that has ROCm torch.
# Leave it unset and the script lists the candidates it finds under your home folder.
export FORGE_PY=/path/to/venv/bin/python3

./run_test.sh quick   # 30 steps: does training run, and what's the peak VRAM?
./run_test.sh full    # 400 steps, then compare.png with and without the LoRA
```

Options: `MODEL=/local/path` (default `black-forest-labs/FLUX.2-klein-base-4B`), `STEPS=600`, `RES=768`.

The run ends with `PASS` or `FAIL`, the total time and the peak VRAM. Logs go to `logs/`.

## What's in here

| File | Purpose |
| --- | --- |
| `run_test.sh` | Runs everything: environment check, venv setup, dataset, training, comparison |
| `check_env.py` | Checks for ROCm torch, a visible GPU, 16 GB of VRAM, bf16 matmul and attention with backward pass, and a matching torchvision |
| `make_dataset.py` | Generates 12 images of a made-up emblem the base model has never seen |
| `train_klein_lowvram.py` | The official diffusers FLUX.2 klein LoRA script with the low-VRAM patch applied |
| `lowvram.patch` | The patch on its own |
| `compare.py` | Renders two prompts with and without the LoRA, side by side |

### Training settings

512px, batch size 1, LoRA rank 16, learning rate 1e-4 (constant), plain AdamW, bf16 mixed precision,
gradient checkpointing, cached latents, and `--offload` (text encoder and VAE stay on the CPU when unused).
Every image uses the caption `hcxmark emblem`.

## The low-VRAM patch

With `--offload`, the official script still moves the transformer onto the GPU at load time, and the
text encoder joins it there while the prompt is encoded. The patch keeps the transformer on the CPU
until the prompt embeddings and latents are cached and the text encoder and VAE are freed, then moves
it to the GPU just before `accelerator.prepare()`.

```diff
@@ -1268,7 +1268,13 @@
     is_fsdp = getattr(accelerator.state, "fsdp_plugin", None) is not None
-    if not is_fsdp:
+    delay_transformer_placement = args.offload and not is_fsdp and args.bnb_quantization_config_path is None
+    if delay_transformer_placement:
+        transformer.to(dtype=weight_dtype)
+    elif not is_fsdp:
         transformer.to(**transformer_to_kwargs)
@@ -1688,6 +1694,11 @@
+    if delay_transformer_placement:
+        transformer.to(accelerator.device)
+        free_memory()
+
     # Prepare everything with our `accelerator`.
     transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
```

It only applies with `--offload` and without bitsandbytes quantization; every other setup behaves
exactly as before. That the 15.8 GB peak happens during prompt encoding is inferred from the script's
order of operations, not timed directly.

To reproduce the unpatched comparison:

```bash
cp train_klein_lowvram.py train_official.py && patch -R train_official.py lowvram.patch
sed 's/train_klein_lowvram.py/train_official.py/' run_test.sh > run_official.sh && chmod +x run_official.sh
./run_official.sh quick
```

## Limits

This shows that training runs and learns on this card. It does not yet show character-quality results.

- **One run each.** Speeds and peaks come from single runs, not averages.
- **VRAM sampling.** Peak VRAM is the highest whole-card `rocm-smi` reading, sampled every 2 seconds. It
  includes anything else using the GPU, and a spike shorter than 2 seconds could be missed.
- **Small synthetic test.** 12 images, one caption, 400 steps at 512px. Per-image captions,
  1,000–2,000 steps and 768–1024px have not been tested yet.

## Troubleshooting

- **Wrong GPU picked** (for example an integrated GPU): prefix the command with `HIP_VISIBLE_DEVICES=0`.
- **Out of memory:** close anything else using the GPU, or retry with `RES=384`.
- **Harmless warnings:** "expandable_segments not supported", "PYTORCH_HIP_ALLOC_CONF is deprecated",
  "Flash/Mem Efficient attention ... still experimental" and "failed to run offload-arch" all appear on
  this setup and don't stop training.
- **Reporting a failure:** include `logs/train.txt` and `logs/env.txt`.

## Credits and licenses

- `train_klein_lowvram.py` is adapted from [Hugging Face diffusers](https://github.com/huggingface/diffusers)
  (Apache 2.0). Its original license header is kept.
- FLUX.2 [klein] base 4B is by [Black Forest Labs](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B), released under Apache 2.0.
- Tested and written up by Chase.
