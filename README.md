# Honeycomb LoRA smoke test

Checks whether FLUX.2 klein base 4B LoRA training runs on the RX 7800 XT (16 GB, ROCm),
before the Honeycomb asset week depends on it.

It trains a tiny LoRA on 12 synthetic images of a made-up emblem (teal hexagon, orange core,
three dots) that the base model has never seen. If training works, the trigger
`hcxmark emblem` draws that exact emblem; without the LoRA the model invents a random one.

## Run it

```bash
unzip honeycomb-lora-test.zip && cd honeycomb-lora-test

# Point FORGE_PY at the Python inside the environment Iunar Forge runs in,
# and export any ROCm variables Iunar Forge's launcher sets (e.g. HSA_OVERRIDE_GFX_VERSION).
export FORGE_PY=~/iunar-forge/.venv/bin/python

./run_test.sh quick    # 30 steps: does training run at all, and how much VRAM?
./run_test.sh full     # 400 steps, then compare.png with/without the LoRA
```

Options: `MODEL=/local/path` (if the model isn't in your Hugging Face cache), `STEPS=600`, `RES=768`.

## What it does

1. `check_env.py` (with your Forge Python): ROCm torch build, GPU visible, 16 GB, bf16 matmul and
   attention with backward pass, torchvision matching torch.
2. Makes `./.lora-venv` that reuses the Forge's ROCm torch through a `.pth` file, pins torch/torchvision
   to those exact builds, and installs diffusers (pinned commit), transformers, peft, accelerate.
   **Your Forge environment is read, never changed.**
3. `make_dataset.py`: 12 emblem images in `data/`.
4. Trains with `train_klein_lowvram.py`: the official diffusers FLUX.2 klein LoRA script plus a
   2-hunk patch (`lowvram.patch`) that keeps the image model off the GPU while the text encoder
   is on it. Without the patch, both sit on a 16 GB card at once.
   Settings: 512px, rank 16, lr 1e-4, bf16, gradient checkpointing, cached latents, plain AdamW.
   No fp8 training and no 8-bit Adam, since those need NVIDIA-specific libraries.
5. `full` mode only: `compare.py` renders two prompts at 40 steps, with and without the LoRA.

## Reading the result

- `PASS: LoRA trained and saved` plus seconds and peak VRAM, printed at the end.
- `compare.png`: the right column should show the teal hexagon with the orange core.
- Logs are in `logs/` (`train.txt`, `env.txt`, `vram.jsonl`, `compare.txt`).

If it fails, send `logs/train.txt` and `logs/env.txt`. The usual suspects are an out-of-memory error
(retry with `RES=384`) or a HIP kernel error (a ROCm or torch version issue).
