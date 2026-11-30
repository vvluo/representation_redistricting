#!/bin/bash
# One-time Python setup on Engaging, run from the repo root on a login node:
#     bash slurm/setup_env.sh
# Makes a conda env at ./.conda (Python 3.10, the version used locally) with the
# same package versions as the laptop; CPU-only torch.  Jobs call .conda/bin/python
# directly, so no `conda init` / activation is needed.
set -euo pipefail
cd "$(dirname "$0")/.."
module load miniforge
if [ ! -x .conda/bin/python ]; then
    mamba create -y -p "$PWD/.conda" python=3.10 pip
fi
PY="$PWD/.conda/bin/python"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
"$PY" -m pip install numpy==2.1.3 pandas==2.2.3 scipy==1.15.1 networkx matplotlib==3.10.0 \
    gymnasium==1.0.0 pillow pytest
"$PY" -c "import numpy, pandas, torch, gymnasium; print('ok', numpy.__version__, torch.__version__)"
