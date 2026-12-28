<div align="center">

# 🚁 VayuMesh 2.0

**Drone Video → Metric 3D Solid Model — Single Pass · No GCPs · Offline**

`SIH 2026` · `PS 26158` · `MoD / Indian Army`

[![Live Demo](https://img.shields.io/badge/Live_Demo-vayumesh--sim.vercel.app-00C853?style=flat-square)](https://vayumesh-sim.vercel.app/)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square)](https://pytorch.org)
[![Model](https://img.shields.io/badge/VGGT--1B-CVPR_2025-764ba2?style=flat-square)](https://huggingface.co/facebook/VGGT-1B)
[![License](https://img.shields.io/badge/License-MIT_+_NC_weights-red?style=flat-square)](LICENSE.txt)

</div>

---

## ⚙️ Pipeline

```mermaid
flowchart LR
    V[("🎬 Drone Video MP4")] --> F["Frame Extraction\nblur filter · sampling"]
    F --> I["VGGT-1B Inference\ndepth · poses · point cloud"]
    I --> P["Poisson Mesh\nwatertight · 160–434K vtx"]
    P --> M["Metric Scaling\nGPS/IMU fusion · RANSAC Z-up"]
    M --> D["Dimension Extraction\nOBB · convex hull · W×L×H"]
    D --> O["Export\nGLB · OBJ · PLY · GeoJSON"]
    I -.-> C["Confidence Heatmap\nuncaptured-region inference"]
    M -.-> D
    O --> U["🖥️ Dashboard\n5 view modes · dimension tool"]
```

## 🏗️ Architecture (brief)

- **Model layer — VGGT-1B** (`vggt/`): DINOv2 ViT-L/14 backbone, 24 alternating frame/global attention blocks, CameraHead (9-DoF poses) + DPTHead (depth, point maps) + TrackHead.
- **Pipeline layer** (`src/`, root scripts): preprocessing → reconstruction → scaling → export; factor-graph pose/scale optimization, uncertainty maps, semantic LOD.
- **Training layer** (`training/`): fine-tuning suite for UAV data (`uavff3d`), trainer + losses.
- **Interface layer**: Gradio/Plotly dashboard (`viewer_ultimate.py`) — point cloud, depth, confidence, wireframe, solid modes.
- **Deployment**: offline CPU-first; Docker, Render, Procfile targets included.

## 📊 Metrics

| Requirement | Target | Achieved |
|---|---|---|
| Speed (10-min video) | < 15 min | ✅ CPU-only pass |
| Spatial error (no GCPs) | ≤ 1 m | GPS-fused metric scaling |
| Mesh fidelity | high | 160K–434K vertices |
| Deployment | air-gapped | fully offline · laptop CPU |

| Test Video | Frames | Mesh Verts | Mesh Faces |
|---|---|---|---|
| Taj Mahal HD (117 s) | 20 | 434,317 | 862,812 |
| Mosque aerial (33 s) | 17 | 160,956 | 318,006 |
| iStock urban (15 s) | 10 | 181,450 | 361,227 |

## 📁 Structure

```
vggt/               model (heads · layers · utils)
src/                pipeline lib (preprocess · factor graph · uncertainty · LOD · export)
training/           fine-tune (trainer · loss · uavff3d data)
run_pipeline.py     CLI master
viewer_ultimate.py  dashboard :7861
configs/ models/ examples/ output_3d*/ docs/
```

## 🚀 Quick Start

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python run_pipeline.py --video video.mp4 --output output_3d --gps sample_gps.json
python viewer_ultimate.py        # http://127.0.0.1:7861
```

## 📚 Refs · ⚖️ License

VGGT — [arXiv:2503.11651](https://arxiv.org/abs/2503.11651) (CVPR 2025 Best Paper) · Kazhdan & Hoppe, Screened Poisson (ToG 2013)
`MIT` code · non-commercial VGGT-1B weights

<div align="center">**Atmanirbhar Bharat in 3D**</div>
