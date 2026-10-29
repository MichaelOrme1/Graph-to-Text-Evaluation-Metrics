# Caches to scratch (avoid home quotas and speed up)
export SCRATCH="/mnt/scratch/$USER"

export PYTHONUSERBASE="$SCRATCH/.local"
export XDG_CACHE_HOME="$SCRATCH/.cache"
export TMPDIR="$XDG_CACHE_HOME/tmp"
export CONDA_PKGS_DIRS="$XDG_CACHE_HOME/conda_pkgs"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip_cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_CACHE_DIR="$XDG_CACHE_HOME/torch"
export PYTORCH_KERNEL_CACHE_PATH="$XDG_CACHE_HOME/torch/kernels"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton_cache"
export TFHUB_CACHE_DIR="$XDG_CACHE_HOME/tensorflow"
#export TOKENIZERS_PARALLELISM=false
#export PYTHONUNBUFFERED=1
#export PYTORCH_ALLOC_CONF=expandable_segments:True

mkdir -p "$PYTHONUSERBASE" "$XDG_CACHE_HOME" "$TMPDIR" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$HF_HOME" "$HF_DATASETS_CACHE" "$TORCH_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$TFHUB_CACHE_DIR"