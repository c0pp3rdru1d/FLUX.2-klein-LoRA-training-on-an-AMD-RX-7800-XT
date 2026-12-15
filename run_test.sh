#!/usr/bin/env bash
# Honeycomb LoRA smoke test: can FLUX.2 klein base 4B LoRA training run on this AMD GPU?
#
#   FORGE_PY=/path/to/iunar-forge/venv/bin/python ./run_test.sh quick   # ~30 steps: does it run at all?
#   FORGE_PY=/path/to/iunar-forge/venv/bin/python ./run_test.sh full    # ~400 steps + before/after images
#
# Optional:  MODEL=/local/path/or/hf-id   STEPS=600   RES=512
# Your Iunar Forge environment is only read, never changed: the extra packages go into ./.lora-venv here.
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-quick}"
if [ -z "${FORGE_PY:-}" ]; then
  echo "FORGE_PY is not set. It must point at the Python inside Iunar Forge's environment."
  echo "Pythons under your home folder that have a ROCm build of torch:"
  find "$HOME" -path '*/bin/python3' 2>/dev/null | while read -r p; do
    "$p" -c 'import torch, sys; sys.exit(0 if torch.version.hip else 1)' >/dev/null 2>&1 && echo "  $p"
  done
  echo "Then run:  FORGE_PY=<one of those> ./run_test.sh quick"
  exit 2
fi
MODEL="${MODEL:-black-forest-labs/FLUX.2-klein-base-4B}"
RES="${RES:-512}"
DIFFUSERS_REV="a83cd629b88fae29b533e7eb52909a3a669ae506"   # same commit train_klein_lowvram.py came from
case "$MODE" in
  quick) STEPS="${STEPS:-30}" ;;
  full)  STEPS="${STEPS:-400}" ;;
  *) echo "usage: $0 quick|full"; exit 2 ;;
esac
export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}"
mkdir -p logs

echo "== 1/5 Checking the GPU with your Forge Python =="
"$FORGE_PY" check_env.py | tee logs/env.txt

echo "== 2/5 Setting up ./.lora-venv on top of your Forge packages =="
if [ ! -x .lora-venv/bin/python ]; then
  BASE_PY="$("$FORGE_PY" -c 'import sys; print(getattr(sys, "_base_executable", sys.executable))')"
  "$BASE_PY" -m venv .lora-venv
  # Let .venv see the Forge's ROCm torch without copying or touching it.
  SITE="$(.lora-venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  "$FORGE_PY" -c 'import site; print("\n".join(site.getsitepackages()))' > "$SITE/zz_iunar_forge.pth"
  # Pin torch/torchvision to the Forge's exact builds so pip can never swap in a CUDA build.
  "$FORGE_PY" -c 'import torch, torchvision; print(f"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}")' > constraints.txt
  .lora-venv/bin/python -m pip install -q --upgrade pip
  .lora-venv/bin/python -m pip install -q -c constraints.txt \
    "diffusers @ git+https://github.com/huggingface/diffusers@${DIFFUSERS_REV}" \
    "transformers>=4.51" "peft>=0.11.1" "accelerate>=0.31.0" sentencepiece tensorboard
fi
PY=.lora-venv/bin/python
"$PY" -c 'import torch; assert torch.version.hip, "torch in .venv is not the ROCm build"; print("torch", torch.__version__, "HIP", torch.version.hip)'

echo "== 3/5 Making the tiny test dataset =="
"$PY" make_dataset.py data 12

echo "== 4/5 Training $STEPS steps at ${RES}px =="
OUT="out-$MODE"
rm -rf "$OUT"
# Sample VRAM use every 2 s in the background (needs rocm-smi; skipped if missing).
( while sleep 2; do rocm-smi --showmeminfo vram --json 2>/dev/null; echo; done ) > logs/vram.jsonl 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT
START=$(date +%s)
"$PY" -m accelerate.commands.launch --num_processes 1 --num_machines 1 --mixed_precision bf16 --dynamo_backend no \
  train_klein_lowvram.py \
  --pretrained_model_name_or_path="$MODEL" \
  --instance_data_dir=data \
  --instance_prompt="hcxmark emblem" \
  --output_dir="$OUT" \
  --mixed_precision=bf16 \
  --offload \
  --cache_latents \
  --gradient_checkpointing \
  --resolution="$RES" \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --guidance_scale=1 \
  --optimizer=adamW \
  --learning_rate=1e-4 \
  --rank=16 \
  --lr_scheduler=constant \
  --lr_warmup_steps=0 \
  --max_train_steps="$STEPS" \
  --checkpointing_steps=100000 \
  --dataloader_num_workers=0 \
  --skip_final_inference \
  --report_to=tensorboard \
  --seed=0 2>&1 | tee logs/train.txt
END=$(date +%s)
kill $SAMPLER 2>/dev/null || true

PEAK="$("$PY" - <<'EOF'
import json, re
peak = 0
for line in open("logs/vram.jsonl"):
    line = line.strip()
    if not line.startswith("{"):
        continue
    try:
        data = json.loads(line)
    except ValueError:
        continue
    for card in data.values():
        for k, v in card.items():
            if "used" in k.lower() and re.fullmatch(r"\d+", str(v)):
                peak = max(peak, int(v))
print(f"{peak / 1024**3:.1f} GB" if peak else "unknown (rocm-smi not found)")
EOF
)"

if [ ! -f "$OUT/pytorch_lora_weights.safetensors" ]; then
  echo "FAIL: training did not produce a LoRA file. See logs/train.txt (look for 'out of memory' or HIP errors)."
  exit 1
fi
SECS=$((END - START))
echo "PASS: LoRA trained and saved to $OUT/pytorch_lora_weights.safetensors"
echo "      $STEPS steps in ${SECS}s total (includes model loading), peak VRAM $PEAK"

if [ "$MODE" = "full" ]; then
  echo "== 5/5 Rendering before/after comparison =="
  "$PY" compare.py "$MODEL" "$OUT" compare.png 40 | tee logs/compare.txt
  echo "Open compare.png: the right column should show the teal hexagon with the orange core."
else
  echo "== 5/5 Skipped (quick mode). Run './run_test.sh full' next for the real before/after test. =="
fi
