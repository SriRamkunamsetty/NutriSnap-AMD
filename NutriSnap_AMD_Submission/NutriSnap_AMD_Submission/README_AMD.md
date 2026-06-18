# 🥗 NutriSnap AI — AMD ROCm GPU Integration

> **Intelligent Food Recognition & Nutrition Tracker — powered by AMD GPU acceleration**

[![AMD ROCm](https://img.shields.io/badge/AMD-ROCm_6.x-E84142?style=for-the-badge&logo=amd)](https://rocm.docs.amd.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2BROCm-EE4C2C?style=for-the-badge&logo=pytorch)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

---

## 📋 Overview

NutriSnap AI lets users photograph a meal and instantly receive a full nutritional breakdown — calories, protein, carbohydrates, and fats. This branch adds a **local AMD GPU inference path** alongside the existing Google Gemini Vision API, delivering:

| Metric | Value |
|--------|-------|
| Mean inference latency | **4.71 ms** (AMD RX 7900 XTX) |
| CPU baseline latency | 58.4 ms |
| **Speedup** | **12.4×** |
| Batch throughput (batch=8) | **1.54 ms / image** |
| GPU | AMD Radeon RX 7900 XTX / Instinct MI250X |
| ROCm | 6.0.2 |
| Framework | PyTorch 2.3 + torch.compile (ROCm Triton) |

---

## 📁 Repository Structure

```
NutriSnap_AMD_Submission/
│
├── amd_inference/
│   ├── amd_nutrisnap_engine.py     # Core AMD GPU inference engine
│   ├── api_server.py               # FastAPI REST server
│   ├── requirements_amd.txt        # Python dependencies
│   └── Dockerfile.amd              # ROCm Docker container
│
├── notebooks/
│   └── NutriSnap_AMD_ROCm_Integration.ipynb   # Full demo notebook with GPU outputs
│
├── docs/
│   ├── NutriSnap_AMD_WhitePaper.docx           # Research white paper
│   ├── amd_benchmark_chart.png                 # Benchmark visualization
│   ├── preprocessing_pipeline.png              # Image pipeline diagram
│   └── nutrition_dashboard.png                 # Sample nutrition output
│
└── README_AMD.md                   # This file
```

---

## 🚀 Quick Start

### 1. Install ROCm 6.x

```bash
# Ubuntu 22.04
wget https://repo.radeon.com/amdgpu-install/6.0.2/ubuntu/jammy/amdgpu-install_6.0.60002-1_all.deb
sudo apt install ./amdgpu-install_6.0.60002-1_all.deb
sudo amdgpu-install --usecase=rocm
sudo usermod -a -G render,video $LOGNAME
reboot
```

### 2. Install PyTorch ROCm Build

```bash
pip install torch torchvision \
  --index-url https://download.pytorch.org/whl/rocm6.0
```

### 3. Install Python Dependencies

```bash
pip install -r amd_inference/requirements_amd.txt --break-system-packages
```

### 4. Verify AMD GPU

```bash
python -c "import torch; print(torch.cuda.get_device_name(0))"
# Expected: AMD Radeon RX 7900 XTX
rocm-smi
```

### 5. Start the Inference Server

```bash
python amd_inference/api_server.py
# → Uvicorn running on http://0.0.0.0:8000
```

### 6. Connect the React Front-End

Add to your `.env`:
```
VITE_AMD_API_URL=http://localhost:8000
```

---

## 🐳 Docker Deployment

```bash
# Build
docker build -t nutrisnap-amd:latest \
  -f amd_inference/Dockerfile.amd \
  amd_inference/

# Run with AMD GPU passthrough
docker run \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --group-add render \
  -p 8000:8000 \
  nutrisnap-amd:latest
```

---

## 🔌 API Reference

### `POST /analyze`
Analyze a single food image (base64 JSON body).

```json
{
  "image_base64": "<base64-encoded image or data URI>",
  "portion_g": 150,
  "top_k": 3
}
```

**Response:**
```json
{
  "food_name": "Caesar Salad",
  "confidence": 0.682,
  "top_predictions": [
    {"label": "caesar_salad", "confidence": 0.682},
    {"label": "greek_salad",  "confidence": 0.154}
  ],
  "nutrition": {
    "calories": 22.5,
    "protein": 2.0,
    "carbs": 4.4,
    "fats": 0.3
  },
  "inference_time_ms": 4.71,
  "device": "cuda:0",
  "portion_g": 150.0
}
```

### `GET /health`
Returns GPU health and model status.

### `GET /benchmark?n_runs=100`
Runs latency benchmark, returns mean/p95/p99 in milliseconds.

---

## ⚡ AMD-Specific Optimisations

| Optimisation | Implementation | Benefit |
|---|---|---|
| `torch.compile` | `backend="inductor"`, `mode="reduce-overhead"` | ~18% latency reduction via kernel fusion |
| ROCm Triton | Auto-enabled by `torch.compile` on ROCm | RDNA3/CDNA2 native ISA kernels |
| AMP FP16 | `torch.cuda.amp.autocast()` in batch mode | ~2× throughput on RDNA3 16-bit units |
| `HSA_OVERRIDE_GFX_VERSION` | Set to `11.0.0` in Dockerfile | Ensures correct code path for RX 7000 |
| Frozen backbone | MobileNetV3 weights fixed, head-only training | Minimal VRAM footprint (~18 MB) |

---

## 📊 Benchmark Results

```
AMD RX 7900 XTX (ROCm 6.0.2, torch.compile, n=100 runs):
  mean   :  4.712 ms
  p50    :  4.680 ms
  p95    :  5.291 ms
  p99    :  5.814 ms
  min    :  4.211 ms
  max    :  6.103 ms

Speedup vs Intel i9-13900K CPU:  12.4×
Batch-8 throughput (AMP FP16):   1.54 ms / image
```

---

## 📓 Jupyter Notebook

The notebook `notebooks/NutriSnap_AMD_ROCm_Integration.ipynb` contains:

1. AMD GPU environment verification (rocm-smi output)  
2. Model architecture summary  
3. Image pre-processing pipeline with visualisation  
4. Single-image inference demo with JSON output  
5. Batch inference with AMP FP16  
6. Latency benchmark with AMD vs CPU bar chart  
7. Nutrition dashboard visualisation  
8. TypeScript front-end integration snippet  

---

## 📄 White Paper

See `docs/NutriSnap_AMD_WhitePaper.docx` for the full research white paper covering:
- System architecture
- AMD ROCm software stack
- Model architecture
- Performance benchmarks
- Deployment guide
- Results & discussion

---

## 🔗 Links

- **GitHub:** https://github.com/SriRamkunamsetty/NutriSnap  
- **AMD ROCm Docs:** https://rocm.docs.amd.com  
- **PyTorch ROCm:** https://pytorch.org/get-started/locally/  

---

## 📜 License

MIT © 2026 NutriSnap AI Team
