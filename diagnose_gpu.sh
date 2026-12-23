#!/bin/bash
# =============================================================================
# GPU Diagnostics Script
# Run this to identify why CUDA is not detecting your GPU
# =============================================================================

echo "=============================================="
echo "GPU DIAGNOSTICS"
echo "=============================================="

# 1. Check NVIDIA driver and supported CUDA version
echo ""
echo "1. NVIDIA Driver Info (nvidia-smi):"
echo "-----------------------------------"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
    echo ""
    echo "IMPORTANT: Look at 'CUDA Version' in the top right."
    echo "Your pytorch-cuda version must be <= this version."
else
    echo "ERROR: nvidia-smi not found. NVIDIA drivers may not be installed."
    echo "Contact your cluster administrator."
fi

# 2. Check CUDA environment variables
echo ""
echo "2. CUDA Environment Variables:"
echo "-------------------------------"
echo "CUDA_HOME: ${CUDA_HOME:-'Not set'}"
echo "CUDA_PATH: ${CUDA_PATH:-'Not set'}"
echo "LD_LIBRARY_PATH: ${LD_LIBRARY_PATH:-'Not set'}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-'Not set (all GPUs visible)'}"

# 3. Check nvcc
echo ""
echo "3. CUDA Compiler (nvcc):"
echo "------------------------"
if command -v nvcc &> /dev/null; then
    nvcc --version
else
    echo "nvcc not found in PATH (this is OK if using PyTorch with bundled CUDA)"
fi

# 4. Check PyTorch CUDA
echo ""
echo "4. PyTorch CUDA Detection:"
echo "--------------------------"
python << 'EOF'
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version (PyTorch built with): {torch.version.cuda}")
print(f"cuDNN version: {torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'N/A'}")
print(f"Device count: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"    Capability: {torch.cuda.get_device_capability(i)}")
        print(f"    Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB")
else:
    print("")
    print("CUDA NOT AVAILABLE - Possible causes:")
    print("  1. driver does not support the selected PyTorch runtime (see nvidia-smi CUDA Version)")
    print("  2. CUDA_VISIBLE_DEVICES is set incorrectly")
    print("  3. PyTorch was installed without CUDA support")
    print("  4. Driver/library mismatch")
EOF

# 5. List installed PyTorch packages
echo ""
echo "5. Installed PyTorch Packages:"
echo "------------------------------"
conda list | grep -E "pytorch|cuda|cudnn" || echo "No pytorch/cuda packages found"

# 6. Recommendations
echo ""
echo "=============================================="
echo "RECOMMENDED ACTIONS"
echo "=============================================="
echo ""
echo "The driver must support the selected PyTorch CUDA runtime."
echo "The nvidia-smi CUDA field is a driver capability, not the installed Torch runtime."
echo "Use a fresh candidate environment and validate actual local model loading."
echo "See docs/RELEASE_READINESS.md; do not blindly reinstall into a working environment."
