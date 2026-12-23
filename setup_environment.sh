#!/usr/bin/env bash
# Non-destructive Linux inference setup. Does not modify global Conda settings.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENVIRONMENT_NAME="${ENVIRONMENT_NAME:-sampo}"
if [[ "$(uname -s)" != "Linux" ]]; then
    echo "This candidate environment targets Linux/NVIDIA GPUs." >&2
    exit 1
fi
command -v conda >/dev/null || { echo "Install Conda first." >&2; exit 1; }
if conda env list | awk -v name="$ENVIRONMENT_NAME" '$1 == name {found=1} END {exit !found}'; then
    echo "Environment already exists; nothing changed. Choose another ENVIRONMENT_NAME." >&2
    exit 1
fi
if [[ "${INSTALL_FINETUNING:-0}" == "1" ]]; then
    echo "Fine-tuning is not included in the validated scope of this inference recipe." >&2
    echo "See docs/RELEASE_READINESS.md; no environment was created." >&2
    exit 1
fi
conda env create --name "$ENVIRONMENT_NAME" --file "$ROOT/environment.yml" --solver libmamba
conda run -n "$ENVIRONMENT_NAME" python -c \
    'import torch, transformers, pandas, sklearn, pydantic; print("Torch:", torch.__version__, "Transformers:", transformers.__version__, "CUDA:", torch.cuda.is_available())'
echo "Created $ENVIRONMENT_NAME. Activate it with: conda activate $ENVIRONMENT_NAME"
echo "GPU/model loading is not validated by this import check. Run the synthetic smoke test."
echo "Notebook kernels and optional fine-tuning dependencies are not installed."