"""Check that this Python can train on the AMD GPU. Prints a PASS/FAIL line per check.

Usage: python check_env.py
Exit code 0 = everything needed is present.
"""
import importlib
import sys
import time

ok = True


def report(name, passed, detail=""):
    global ok
    ok = ok and passed
    print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


print(f"python {sys.version.split()[0]} at {sys.executable}")

try:
    import torch
except ImportError:
    report("torch installed", False, "point FORGE_PY at the Python inside your Iunar Forge environment")
    sys.exit(1)

hip = getattr(torch.version, "hip", None)
report("torch is a ROCm build", bool(hip), f"torch {torch.__version__}, HIP {hip}")
report("GPU visible", torch.cuda.is_available(), "ROCm GPUs show up through torch.cuda")
if not torch.cuda.is_available():
    print("Hint: if Iunar Forge sets HSA_OVERRIDE_GFX_VERSION or similar, export the same variables first.")
    sys.exit(1)

props = torch.cuda.get_device_properties(0)
vram_gb = props.total_memory / 1024**3
report("GPU memory", vram_gb >= 15, f"{props.name}, {vram_gb:.1f} GB")

try:
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(10):
        (a @ b).float().sum().backward()
    torch.cuda.synchronize()
    tflops = 10 * 3 * 2 * 4096**3 / (time.time() - t) / 1e12
    report("bf16 matmul + backward on GPU", True, f"about {tflops:.0f} TFLOPS")
except Exception as e:  # noqa: BLE001
    report("bf16 matmul + backward on GPU", False, repr(e))

try:
    import torch.nn.functional as F

    q = torch.randn(1, 8, 1024, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    F.scaled_dot_product_attention(q, q, q).sum().backward()
    report("scaled_dot_product_attention + backward", True)
except Exception as e:  # noqa: BLE001
    report("scaled_dot_product_attention + backward", False, repr(e))

for mod in ["torchvision"]:
    try:
        m = importlib.import_module(mod)
        import torchvision.ops  # noqa: F401  (fails if torchvision was built for a different torch)

        report(f"{mod} matches torch", True, m.__version__)
    except Exception as e:  # noqa: BLE001
        report(f"{mod} matches torch", False, f"{e!r}; install the ROCm torchvision that matches torch {torch.__version__}")

print("\nAll checks passed." if ok else "\nSome checks failed; fix those before training.")
sys.exit(0 if ok else 1)
