"""Download pretrained SmolLM2-360M weights and the SST-5 dataset into the workspace.

Both target directories (`models/` and `data/`) are listed in `.gitignore`.
"""

from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "HuggingFaceTB/SmolLM2-360M"
DATASET_ID = "SetFit/sst5"

MODEL_DIR = ROOT / "models" / "SmolLM2-360M"
DATA_DIR = ROOT / "data" / "sst5"


def main() -> None:
    print(f"Downloading model {MODEL_ID} -> {MODEL_DIR}")
    snapshot_download(
        repo_id=MODEL_ID,
        repo_type="model",
        local_dir=str(MODEL_DIR),
    )

    print(f"Downloading dataset {DATASET_ID} -> {DATA_DIR}")
    snapshot_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        local_dir=str(DATA_DIR),
    )

    print("Done! Both model and dataset are saved locally in the workspace.")


if __name__ == "__main__":
    main()
