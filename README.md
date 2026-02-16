# PyTorch for NVIDIA Blackwell (DGX Spark)

Pre-built PyTorch wheels with native CUDA support for NVIDIA's Blackwell architecture (sm_121).

## Why This Exists

NVIDIA's DGX Spark with the GB10 GPU is too new for the PyTorch ecosystem. Official wheels don't support:
- **sm_121** (Blackwell compute capability)
- **CUDA 13.0**
- **ARM64 + CUDA** combination

This repo provides working wheels built from source, so you don't have to spend hours compiling.

## Compatibility

| Component | Version |
|-----------|---------|
| PyTorch | 2.11.0a0+git00ab8be |
| CUDA | 13.0 |
| Architecture | sm_121 (Blackwell) |
| Platform | Linux ARM64 (aarch64) |
| Python | 3.12 |
| Tested On | NVIDIA DGX Spark (GB10, 128GB) |

## Quick Install

```bash
# Download the wheel
wget https://github.com/YOUR_USERNAME/pytorch-blackwell/releases/download/v2.11.0/torch-2.11.0a0-cp312-cp312-linux_aarch64.whl

# Install
pip install torch-2.11.0a0-cp312-cp312-linux_aarch64.whl
```

## Verify Installation

```python
import torch

print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"Device: {torch.cuda.get_device_name(0)}")

# Quick test
x = torch.tensor([1.0, 2.0, 3.0]).cuda()
print(f"CUDA tensor: {x * 2}")
```

Expected output:
```
PyTorch: 2.11.0a0+git00ab8be
CUDA available: True
CUDA version: 13.0
Device: NVIDIA GB10
CUDA tensor: tensor([2., 4., 6.], device='cuda:0')
```

## Building From Source

If you want to build yourself (takes ~45 minutes):

### Prerequisites

```bash
# Install build dependencies
sudo apt-get update
sudo apt-get install -y python3-dev python3.12-dev cmake ninja-build

# Create virtual environment
python3 -m venv ~/pytorch-build-env
source ~/pytorch-build-env/bin/activate
pip install numpy pyyaml typing_extensions cmake ninja
```

### Clone and Build

```bash
# Clone PyTorch
git clone --recursive https://github.com/pytorch/pytorch.git
cd pytorch
git submodule sync
git submodule update --init --recursive

# Configure build
export USE_CUDA=1
export TORCH_CUDA_ARCH_LIST="12.1"
export CUDA_HOME=/usr/local/cuda-13.0
export MAX_JOBS=8

# Build (this takes ~45 minutes)
python setup.py develop
```

### Key Gotchas

1. **Missing Python.h**: Install `python3-dev` and `python3.12-dev`
2. **BUILD_PYTHON=OFF**: If cmake was run with pip first, reconfigure:
   ```bash
   cd build
   cmake .. -DBUILD_PYTHON=ON -DUSE_CUDA=ON -DTORCH_CUDA_ARCH_LIST="12.1"
   cmake --build . -j8
   ```
3. **ptxas warnings**: Warnings about "threads per SM" are normal for sm_121

## What Works / What Doesn't

### ✅ Works
- PyTorch core (tensors, autograd, nn.Module)
- CUDA operations (matmul, convolutions, etc.)
- Training loops (forward + backward)
- Ollama (uses its own CUDA compilation)
- llama.cpp (if built with `-DCMAKE_CUDA_ARCHITECTURES=121`)

### ❌ Not Yet Working
- **vLLM**: ARM64 wheel bundles CPU-only PyTorch
- **SGLang**: Same issue
- **Unsloth**: Needs PyTorch CUDA (use this wheel!)
- **NeMo containers**: x86 only, no ARM64 builds

## Performance

On DGX Spark (GB10, 128GB unified memory):

| Operation | Performance |
|-----------|-------------|
| Prompt processing (llama.cpp) | ~820 tokens/sec |
| Generation (llama.cpp) | ~309 tokens/sec |
| Matrix multiply (16384x16384) | < 1 sec |

## Contributing

Found an issue? Built for a different Python version? PRs welcome!

## License

PyTorch is BSD licensed. This repo just provides pre-built binaries.

## Acknowledgments

- Built on NVIDIA DGX Spark
- PyTorch team for the excellent build system
- The LocalLLaMA community for pushing the boundaries
