"""Step 1: download the fine-tuned FundusAI weights and the deployed backend code.

The weights are NOT in the GitHub repo (that is only the Vercel website). They are on
Hugging Face, as listed on slide 1 of the CREST deck:
    model repo:  ACH2026/fundus-ai-weights      (https://huggingface.co/ACH2026/fundus-ai-weights)
and the website's backend (static/config.js) is the Space:
    Space:       ACH2026/fundus-ai              (https://ACH2026-fundus-ai.hf.space)

The Space source matters as much as the weights: it holds the exact model class,
timm architecture name, class order and CLAHE parameters used in deployment.

    pip install huggingface_hub
    huggingface-cli login            # only if either repo is private
    python python/scripts/download_weights.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_REPO = "ACH2026/fundus-ai-weights"
SPACE_REPO = "ACH2026/fundus-ai"


def main():
    from huggingface_hub import snapshot_download
    out = ROOT / "weights"
    print(f"downloading {WEIGHTS_REPO} ...")
    w = Path(snapshot_download(WEIGHTS_REPO, local_dir=out / "hf_weights"))
    try:
        print(f"downloading Space {SPACE_REPO} source ...")
        s = Path(snapshot_download(SPACE_REPO, repo_type="space", local_dir=out / "space_src",
                                   allow_patterns=["*.py", "*.txt", "*.json", "*.yaml", "*.yml", "*.md", "Dockerfile"]))
    except Exception as e:  # noqa: BLE001
        print(f"  could not fetch the Space ({e}); weights only")
        s = None

    print("\nweight files:")
    for f in sorted(w.rglob("*")):
        if f.is_file() and ".cache" not in f.parts:
            print(f"  {f.relative_to(ROOT)}  ({f.stat().st_size / 1e6:.1f} MB)")

    if s:
        print("\nclues from the deployed code (check these against python/fundus/*.py):")
        pats = {
            "architecture": r"create_model\(\s*['\"]([^'\"]+)",
            "class names": r"(\[[^\]]*(?:[Gg]laucoma|[Cc]ataract)[^\]]*\])",
            "CLAHE": r"(createCLAHE\([^)]*\))",
            "resize": r"(\.resize\([^)]*\)|Resize\([^)]*\))",
            "normalisation": r"(Normalize\([^)]*\))",
            "weights file": r"['\"]([^'\"]+\.(?:pt|pth|bin|safetensors|onnx))['\"]",
        }
        for f in sorted(s.rglob("*.py")):
            text = f.read_text(errors="ignore")
            for label, pat in pats.items():
                for m in set(re.findall(pat, text)):
                    print(f"  {label:14s} {f.relative_to(ROOT)}: {m}")


if __name__ == "__main__":
    sys.exit(main())
