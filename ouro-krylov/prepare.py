"""Download the two pinned inputs. Set HF_ENDPOINT before running for a mirror."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("OURO_DATA", ".cache")).expanduser()
MODEL = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
REPO = "allenai/winogrande"
DATASET = "8cbe459af65b59628145a1934ad1708ac23bc37f"

if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    snapshot_download(
        "ByteDance/Ouro-1.4B",
        revision=MODEL,
        local_dir=ROOT / "model",
        allow_patterns=["*.json", "*.py", "*.safetensors", "*.txt", "*.model"],
    )
    snapshot_download(
        REPO,
        repo_type="dataset",
        revision=DATASET,
        local_dir=ROOT / "data" / REPO,
        allow_patterns=["README.md", "winogrande_xl/*.parquet"],
    )
