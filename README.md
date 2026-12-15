FLUX.2 klein LoRA training on an AMD RX 7800 XT
Dec 15, 2026 @Chase
LoRA training for FLUX.2 [klein] base 4B works on a 16 GB AMD Radeon RX 7800 XT under ROCm, using the diffusers training script. At 512px it runs at 1.94 seconds per step, and a 400-step LoRA took 13 minutes.
BFL's training docs list only NVIDIA GPUs for this model (BFL docs). The official script runs here unchanged, but it peaks at 15.8 GB of the card's 16 GB. A two-hunk patch that delays moving the image model onto the GPU lowers that peak to 10.9 GB, at the same speed.
Setup
Component
Version
GPU
AMD Radeon RX 7800 XT, 16 GB (integrated GPU also present, unused)
PyTorch
2.9.1+rocm7.10.0 (HIP 7.2.53210)
torchvision
0.24.0+rocm7.10.0
Python
3.12.3
diffusers
0.44.0.dev0, commit a83cd62
Training script
examples/dreambooth/train_dreambooth_lora_flux2_klein.py from that commit
Model
black-forest-labs/FLUX.2-klein-base-4B (Apache 2.0)
OS
Linux Mint 22.3 - Cinnamon 64-bit - Kernel 7.0.0-44-generic
No NVIDIA-specific features were used: no fp8 training, no bitsandbytes 8-bit Adam.
Method
The test trains a LoRA on a made-up emblem the base model has never seen, so success is visible at a glance. The dataset is 12 generated 512px images of one emblem (a teal hexagon with a black outline, a white field, an orange core and three teal dots), on varied backgrounds, sizes and angles. Every image uses the caption hcxmark emblem.
Training settings, identical across runs:
    • 512px, batch size 1, no gradient accumulation
    • LoRA rank 16, learning rate 1e-4, constant schedule, plain AdamW
    • bf16 mixed precision, gradient checkpointing, cached latents
    • --offload, so the text encoder and VAE sit on the CPU when not in use
After training, the same two prompts were rendered at 768px and 40 steps, seed 42, with and without the LoRA.
Results
All three runs finished and saved a LoRA. Speed was the same with and without the patch; peak VRAM was not.
Run
Script
Steps
Speed (s/step)
Total time (s, incl. loading)
Peak VRAM (GB)
Final loss
Quick
Patched
30
1.94
129
10.9
0.272
Full
Patched
400
1.94
819
10.8
0.173
Quick
Official
30
1.93
85
15.8
0.272
The first run's longer total comes from a cold disk cache: latent caching took 2.4 s per image the first time, against about 6 images per second afterwards. Rendering with the LoRA ran at about 2.8 s per step at 768px with CPU offload, or about 2 minutes per 40-step image.
In the before/after image below, the left column is the base model and the right column has the 400-step LoRA.

    • Brick wall: the LoRA reproduces the emblem's structure: teal hexagon, black outline, white inner hexagon, round core. The base model invents an unrelated circular logo.
    • Misses: the core comes out red instead of orange, and the three teal dots are missing.
    • Backpack: the LoRA produces a hexagonal patch but writes "HXX" on it, while the base model writes "Hexmark". The trigger word hcxmark reads as a word the model tries to spell.
The low-VRAM patch
The patch cut peak VRAM from 15.8 GB to 10.9 GB, a drop of about 5 GB, with no change in speed or loss. On a 16 GB card, the official script leaves roughly 0.2 GB of headroom at its peak.
With --offload, the official script still moves the image model (transformer) onto the GPU at load time. The text encoder then joins it there while the prompt is encoded. The patch keeps the transformer on the CPU until the prompt embeddings and latents are cached and the text encoder and VAE are freed. It then moves the transformer to the GPU just before accelerator.prepare(). That the 15.8 GB peak happens during this encoding step is inferred from the script's order of operations; it was not timed directly.
--- a/train_dreambooth_lora_flux2_klein.py
+++ b/train_klein_lowvram.py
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
The patch only applies with --offload and without bitsandbytes quantization, so other setups behave exactly as before.
Limits of this test
This shows that training runs and learns on this card. It does not yet show character-quality results.
    • One run each. Speeds and peaks come from single runs, not averages.
    • VRAM sampling. Peak VRAM is the highest whole-card reading from rocm-smi, sampled every 2 seconds. It includes anything else using the GPU, and a spike shorter than 2 seconds could be missed.
    • Synthetic subject, small run. 12 images, one caption and 400 steps at 512px. Real character LoRAs will use per-image captions, 1,000–2,000 steps and 768–1024px, which have not been tested yet.
    • Warnings seen. ROCm printed warnings about unsupported expandable segments, the deprecated PYTORCH_HIP_ALLOC_CONF, and experimental memory-efficient attention. None stopped training.
Reproduce it
The test kit has the patched script, the dataset generator, an environment check and the comparison renderer. It builds its own virtual environment on top of an existing ROCm PyTorch install, and pins torch so pip can't replace it with a CUDA build.
unzip honeycomb-lora-test.zip && cd honeycomb-lora-test
export FORGE_PY=/path/to/venv-with-rocm-torch/bin/python3
./run_test.sh quick   # 30 steps: does it run, and peak VRAM
./run_test.sh full    # 400 steps, then compare.png with and without the LoRA
To run the unpatched official script for comparison:
cp train_klein_lowvram.py train_official.py && patch -R train_official.py lowvram.patch
sed 's/train_klein_lowvram.py/train_official.py/' run_test.sh > run_official.sh && chmod +x run_official.sh
./run_official.sh quick
