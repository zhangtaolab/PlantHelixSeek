# Installation

## 1. Clone the repository

```bash
git clone https://github.com/zhangtaolab/PlantHelixSeek.git
cd PlantHelixSeek
```

## 2. Create a virtual environment (recommended: [uv](https://docs.astral.sh/uv/))

```bash
# Install uv (if not already available)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create environment
uv venv --seed --python 3.12 .venv
source .venv/bin/activate
```

## 3. Install PyTorch (choose your platform)

### NVIDIA GPU (CUDA 12.x)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

### Huawei Ascend NPU

Prerequisite: [CANN Toolkit](https://www.hiascend.com/) ≥ 9.0.0 (for Ascend 910B2) — torch-npu requires the CANN runtime environment to be active (e.g. `LD_LIBRARY_PATH` pointing to the CANN libraries). Set up your CANN environment the way you normally do.

```bash
# PyTorch + Ascend extension (versions matched to CANN 9.0.0)
pip install torch==2.9.0 torch-npu==2.9.0.post2

# Triton -> Ascend compiler backend for FLA kernels
# (3.2.1 is required for CANN 9.0.0; it is not on PyPI — use the osinfra index)
pip install triton-ascend==3.2.1 --extra-index-url=https://triton-ascend.osinfra.cn/pypi/simple pybind11
```

### CPU only

Use the CPU for debugging. The KDA layers fall back to slow PyTorch operations.

```bash
pip install torch
```

### Apple Silicon (macOS, MPS)

```bash
pip install "torch>=2.12"   # 2.12.0 / 2.13.0 / 2.14.1 verified on macOS arm64
```

macOS has no Triton wheels, so the FLA kernels used by the KDA layers are
unavailable and the model runs a pure PyTorch fallback. Treat MPS as a
validation/debug target, not a throughput target. Two caveats:

- **torch <= 2.11**: MPS SDPA returns a query-shaped output when the value head
  dim is smaller than the query head dim, which crashes the MLA layers. Either
  upgrade to torch>=2.12 or patch a downloaded checkpoint:

  ```bash
  python scripts/huggingface/apply_mps_fix.py --model_path models/PlantHelixSeek
  ```

- **Accuracy**: the shipped pure-PyTorch KDA fallback does not match FLA
  semantics (mask recovery drops to ~chance). Pass `--kda_fallback` to also
  apply the exact recurrence:

  ```bash
  python scripts/huggingface/apply_mps_fix.py --model_path models/PlantHelixSeek --kda_fallback
  ```

Both patches are idempotent, keep the original as `attention.py.orig`, and are
scoped to the code path they fix, so CUDA/NPU runs are unchanged. Then pass
`--device mps` to any script.

## 4. Install PlantHelixSeek dependencies

```bash
pip install -r requirements.txt
# or editable install:
pip install -e .
```

### Optional: Flash Attention (NVIDIA GPU only)

```bash
pip install "flash-attn>=2.0.0"
```

`flash-linear-attention` is already included in `requirements.txt`.

### Ascend NPU override

`requirements.txt` pins `flash-linear-attention==0.4.1`. On Ascend NPU, install
0.5.1 after `requirements.txt` — it adds the triton-ascend NPU backend (install
`fla-core` explicitly; the metapackage does not pin it):

```bash
pip install flash-linear-attention==0.5.1 fla-core==0.5.1
```

## 5. Download model weights

```bash
# Option A: huggingface-cli
huggingface-cli download zhangtaolab/PlantHelixSeek --local-dir ./models/PlantHelixSeek

# Option B: ModelScope
modelscope download --model zhangtaolab/PlantHelixSeek --local_dir ./models/PlantHelixSeek

# Option C: git lfs
git lfs install
git clone https://huggingface.co/zhangtaolab/PlantHelixSeek ./models/PlantHelixSeek
```

> Users in China can set the mirror: `export HF_ENDPOINT=https://hf-mirror.com`

On Apple Silicon, apply the KDA fix from the [MPS instructions](#apple-silicon-macos-mps)
after downloading and before verifying the checkpoint.

## 6. Verify installation

```bash
python scripts/huggingface/verify_install.py --model_path models/PlantHelixSeek --device auto
```

On Apple Silicon use `--device mps`. You should see ✓ for all checks.

On Ascend, the first inference call may take a few minutes to compile the
Triton kernels. See [runtime options and examples](usage.md).
