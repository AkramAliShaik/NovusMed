<div align="center">

# 🧬 NovusMed | Core Diagnostic AI

### *Hybrid GNN-VLM Architecture for Multi-Organ MRI/CT Pathology Detection*

*Automated segmentation, explainability, and vision-language reporting — powered by Graph Neural Networks and locally-hosted LLaVA-Med.*

---

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyTorch_Geometric-GNN-orange?style=for-the-badge&logo=pytorch&logoColor=white)](https://pyg.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Ollama](https://img.shields.io/badge/Ollama-LLaVA--Med-black?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![License](https://img.shields.io/badge/License-Research_Only-8A2BE2?style=for-the-badge)](LICENSE)
[![Organ Support](https://img.shields.io/badge/Organs-Brain_%7C_Liver_%7C_Kidney-2ea44f?style=for-the-badge)](#)
[![Status](https://img.shields.io/badge/Status-Active_Development-brightgreen?style=for-the-badge)](#)

> **⚠️ Research Disclaimer:** This system is intended exclusively for academic research and educational purposes. It must **not** be used for clinical diagnosis, treatment planning, or any medical decision-making. Always consult a qualified radiologist or medical professional.

</div>

---

## 📌 Table of Contents

1. [What Is This Repository?](#-what-is-this-repository)
2. [Architecture Overview](#-architecture-overview)
3. [Pipeline Flowchart](#-pipeline-flowchart)
4. [Tech Stack](#-tech-stack)
5. [Repository Structure](#-repository-structure)
6. [Models & Training Data](#-models--training-data)
7. [System Output & Companion App Integration](#-system-output--companion-app-integration)
8. [Installation](#-installation)
9. [Running the Application](#-running-the-application)
10. [Supported Scan Formats](#-supported-scan-formats)
11. [GNNExplainer & Interpretability](#-gnnexplainer--interpretability)
12. [Roadmap](#-roadmap)

---

## 🔬 What Is This Repository?

This is the **NovusMed Core Diagnostic System** — a research-grade pipeline that transforms raw 3D volumetric medical scans (MRI / CT) into structured, explainable diagnostic insights using a **Hybrid Graph Neural Network + Vision-Language Model (VLM)** architecture.

> This repository is **not** the NovusMed Companion App (the health & food analyzer). It is the **upstream AI engine** that generates the diagnostic JSON payload which the Companion App ingests. See [Section 7](#-system-output--companion-app-integration) for cross-repo integration details.

### Core Capabilities

| Capability | Description |
|---|---|
| 🧠 **Brain Tumor Segmentation** | Classifies supervoxels into Necrotic Core, Edema, and Enhancing Tumor from FLAIR MRI |
| 🫀 **Liver Tumor Detection** | Detects hepatocellular carcinoma and liver tumors from CT + MONAI segmentation mask |
| 🫘 **Kidney Pathology Analysis** | Identifies Kidney Tumors and Kidney Cysts across both kidneys from CT + MONAI mask |
| 🔎 **GNNExplainer Integration** | Produces node-level, edge-importance attribution maps for model decision explainability |
| 💬 **LLaVA-Med Chat Interface** | Feeds GNN output + 2D scan slice into a locally-hosted multimodal LLM for interactive Q&A |
| 📄 **Auto PDF Report Generation** | Generates structured clinical-style PDF reports with overlay visualizations and findings |
| 📦 **Structured JSON Output** | Emits a machine-readable diagnostic payload for ingestion by the NovusMed Companion App |

---

## 🏛 Architecture Overview

The system implements a **two-stage Hybrid AI pipeline**:

**Stage 1 — Structural Analysis (GNN):** The 3D volumetric scan is decomposed into a graph of supervoxels using SLIC. A 3-layer Graph Convolutional Network (GCN) with BatchNorm and Dropout classifies each supervoxel node into a tissue category. GNNExplainer then computes edge-importance masks for the most suspicious nodes, providing a structural ground truth.

**Stage 2 — Visual Reasoning (VLM):** The GNN classification summary is fused with the VOTE-MI–selected 2D representative scan slice into a single multimodal prompt. This is sent to a locally-hosted LLaVA-Med model via the Ollama inference server, which acts as an interactive radiologist's assistant grounded in the GNN's findings.

---

## 🗺 Pipeline Flowchart

```mermaid
flowchart TD
    A["📂 Raw 3D Scan Input<br/>(NIfTI .nii/.nii.gz or CT .nrrd)"]
    B["🔬 SLIC Supervoxel Segmentation<br/>(scikit-image, ~2000 segments)"]
    C["📊 Regional Adjacency Graph (RAG)<br/>Construction via rag_mean_color"]
    D["🧩 Node Feature Extraction<br/>[Mean Intensity, Size, Z, Y, X Coords]"]
    E["🕸️ PyTorch Geometric Data Object<br/>x=node features, edge_index=adjacency"]
    F["🧠 3-Layer GCN Forward Pass<br/>GCNConv → BatchNorm → ReLU → Dropout × 2"]
    G["🏷️ Per-Node Classification<br/>log_softmax → argmax prediction"]
    H{"Pathological<br/>Nodes Found?"}
    I["🔎 GNNExplainer<br/>(Up to 3 tumor nodes,<br/>50 epochs, edge_mask attribution)"]
    J["📈 Edge Importance Maps<br/>+ Subgraph Visualization"]
    K["🖼️ VOTE-MI Slice Selection<br/>(shared_utils/slice_selection.py)"]
    L["🎨 Coloured Supervoxel Overlay<br/>(Red=Necrotic, Yellow=Edema,<br/>Orange=Enhancing Tumor)"]
    M["🖥️ GNN Text Summary<br/>(class counts + percentages)"]
    N["💬 LLaVA-Med Multimodal Prompt<br/>Ollama API — llava:7b-v1.6-vicuna"]
    O["📄 Auto PDF Report<br/>(ReportLab — Clinical Style)"]
    P["📦 Structured JSON Payload<br/>(Diagnostic Insights Output)"]
    Q["🌿 NovusMed Companion App<br/>(Dietary & Food Analysis)"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H -- "Yes" --> I
    H -- "No" --> K
    I --> J
    J --> K
    K --> L
    L --> M
    M --> N
    N --> O
    O --> P
    P --> Q

    style A fill:#1e3a5f,color:#ffffff,stroke:#4a90d9
    style F fill:#4a235a,color:#ffffff,stroke:#9b59b6
    style I fill:#7b241c,color:#ffffff,stroke:#e74c3c
    style N fill:#1a5276,color:#ffffff,stroke:#2e86c1
    style P fill:#145a32,color:#ffffff,stroke:#27ae60
    style Q fill:#784212,color:#ffffff,stroke:#e67e22
```

---

## 🛠 Tech Stack

| # | Technology | Role | Version |
|---|---|---|---|
| 🐍 | **Python** | Core language | `≥ 3.10` |
| 🔥 | **PyTorch** | Deep learning backbone | `≥ 2.0` |
| 📐 | **PyTorch Geometric** | GNN layers, `GCNConv`, `GNNExplainer`, `Data` | `≥ 2.3` |
| 🧪 | **NiBabel** | NIfTI MRI volume loading (`.nii`, `.nii.gz`) | `≥ 5.0` |
| 🖼️ | **scikit-image** | SLIC supervoxel decomposition, RAG construction, boundary marking | `≥ 0.21` |
| 🔬 | **scikit-learn / scipy** | Centroid computation, statistical mode for label assignment | `≥ 1.3` |
| 🕸️ | **NetworkX** | GNNExplainer subgraph construction and spring-layout visualization | `≥ 3.0` |
| 🏥 | **Ollama + LLaVA** | Locally-hosted VLM for multimodal radiology Q&A | `llava:7b-v1.6-vicuna` |
| 🌐 | **Streamlit** | Interactive web dashboard UI | `≥ 1.30` |
| 📄 | **ReportLab** | Programmatic clinical PDF report generation | `≥ 4.0` |
| 🗂️ | **pynrrd** | CT segmentation mask loading (`.nrrd` MONAI format) | `≥ 1.0` |
| 🖼️ | **Pillow** | Image conversion and Base64 encoding for VLM input | `≥ 10.0` |
| 📊 | **Matplotlib** | GNNExplainer subgraph plot rendering | `≥ 3.8` |
| 🔢 | **NumPy** | Volumetric array operations, overlay blending | `≥ 1.26` |

---

## 📁 Repository Structure

```
NovusMed/                            # ← Core Diagnostic AI (this repo)
│
├── app.py                           # Single-organ Brain GNN pipeline (standalone entry point)
│   ├── GCN                          #   3-layer Graph Convolutional Network
│   ├── GCNWrapper                   #   Wrapper for GNNExplainer compatibility
│   ├── process_files_to_graph()     #   NIfTI → supervoxel → PyG Data object
│   ├── get_gnn_pipeline_results()   #   Full inference + GNNExplainer pass
│   ├── generate_colored_overlay()   #   RGB label overlay on axial MRI slice
│   ├── generate_pdf_report()        #   ReportLab clinical PDF builder
│   └── call_ollama()               #   LLaVA-Med Ollama API integration
│
├── multi_organ_system/              # Multi-organ production system
│   ├── main.py                      #   Streamlit entry point, organ selector UI
│   │
│   ├── organ_pipelines/             # Per-organ GNN pipelines
│   │   ├── brain_pipeline.py        #   GCN(5-feat, 5-class) — FLAIR MRI Brain
│   │   ├── liver_pipeline.py        #   LiverTumorGNN(4-feat, 4-class) — CT Liver
│   │   └── kidney_pipeline.py      #   KidneyPathologyGNN(4-feat, 4-class) — CT Kidney
│   │
│   ├── models/                      # Pre-trained GNN weights (binary .pth files)
│   │   ├── brain_gnn_model.pth      #   Brain GCN weights (~10 KB)
│   │   ├── liver_gnn_model.pth      #   Liver GNN weights (~13 KB)
│   │   └── kidney_gnn_model.pth    #   Kidney GNN weights (~13 KB)
│   │
│   └── shared_utils/               # Shared utility modules
│       ├── graph_utils.py           #   Universal RAG builder (build_rag_graph)
│       ├── vlm_integration.py       #   Ollama API caller, Base64 converter
│       ├── report_generator.py      #   Shared ReportLab PDF generation
│       ├── slice_selection.py       #   VOTE-MI informativeness slice selector
│       └── __init__.py
│
├── kidneygnnanalysis.py             # Kidney GNN training/analysis notebook script (Colab origin)
├── livergnnanalysis.py              # Liver GNN training/analysis notebook script (Colab origin)
│
├── icons8-brain-98.png             # Brain organ icon asset
├── icons8-kidney-64.png            # Kidney organ icon asset
├── icons8-liver-64.png             # Liver organ icon asset
│
└── .gitignore                       # Standard Python .gitignore
```

---

## 🤖 Models & Training Data

The system ships with three pre-trained GCN model weights located in `multi_organ_system/models/`:

| Model File | Architecture | Input Features | Output Classes | Tissue Labels |
|---|---|---|---|---|
| `brain_gnn_model.pth` | `GCN` (3-layer GCNConv + BN) | 5 *(intensity, size, Z, Y, X)* | 5 | Background, Necrotic Core, Edema, Unused, Enhancing Tumor |
| `liver_gnn_model.pth` | `LiverTumorGNN` (3-layer GCNConv + BN) | 4 *(intensity, norm-Z, norm-Y, norm-X)* | 4 | Background, Healthy Liver, Liver Tumor, Unused |
| `kidney_gnn_model.pth` | `KidneyPathologyGNN` (3-layer GCNConv + BN) | 4 *(intensity, norm-Z, norm-Y, norm-X)* | 4 | Background, Healthy Kidney, Kidney Tumor, Kidney Cyst |

> Training data source references and Colab notebooks for each organ's GNN training are in `kidneygnnanalysis.py` and `livergnnanalysis.py`.

---

## 📦 System Output & Companion App Integration

### The Diagnostic JSON Payload

The final output of this pipeline is a **highly detailed, structured JSON object** containing the complete diagnostic findings for a given scan. This payload is the machine-readable "medical handshake" between the Core Diagnostic AI and downstream consumer applications.

The JSON output structure contains the following key sections:

```json
{
  "metadata": {
    "scan_filename": "patient_001_flair.nii.gz",
    "organ_analyzed": "Brain",
    "analysis_model": "GCN (3-layer GCNConv)",
    "report_timestamp": "2026-08-14T13:17:52+05:30",
    "device_used": "cuda"
  },
  "gnn_classification_summary": {
    "total_supervoxel_nodes": 1987,
    "class_distribution": {
      "Background/Healthy": { "node_count": 1654, "percentage": 83.24 },
      "Necrotic Core":      { "node_count": 87,   "percentage": 4.38, "severity": "High" },
      "Edema":              { "node_count": 156,   "percentage": 7.85, "severity": "Moderate" },
      "Enhancing Tumor":    { "node_count": 90,    "percentage": 4.53, "severity": "High" }
    },
    "total_pathological_nodes": 333,
    "total_pathological_percentage": 16.76,
    "has_pathology": true
  },
  "gnn_explainer_findings": [
    {
      "explained_node_index": 412,
      "predicted_class": "Enhancing Tumor",
      "mean_edge_importance": 0.6142,
      "max_edge_importance": 0.9873,
      "important_edges_above_threshold": 14
    }
  ],
  "vlm_analysis": {
    "model_used": "llava:7b-v1.6-vicuna-q2_K",
    "radiologist_summary": "The GNN identifies a region of enhancing tumor in the right frontal lobe, with surrounding edema. Necrotic core is present centrally. Findings are consistent with high-grade glioma morphology.",
    "slice_selected_by": "VOTE-MI"
  },
  "patient_insights": {
    "primary_diagnosis_flag": "Brain Tumor — High Grade",
    "dietary_restrictions_context": [
      "Anti-inflammatory diet recommended",
      "Limit processed sugars and saturated fats",
      "Increase Omega-3 and antioxidant intake"
    ],
    "food_interaction_flags": ["alcohol", "high-sodium", "processed-carbohydrates"]
  }
}
```

### 🔗 Integration with the NovusMed Companion App

The `patient_insights` block — particularly `dietary_restrictions_context` and `food_interaction_flags` — is the **primary data contract** between this Core System and the NovusMed Companion App.

The **NovusMed Companion App** is a separate, dedicated application that:
- Ingests the structured JSON payload produced by this pipeline
- Performs **condition-aware dietary filtering** based on the detected pathology
- Provides **food analysis**, meal recommendations, and ingredient-level safety checks tailored to the patient's diagnosis
- Acts as the patient-facing health management layer built on top of this clinical AI engine

[🔗 View the NovusMed Companion App Repository Here](https://github.com/AkramAliShaik/NovusMed-Companion-App)

---

## ⚙️ Installation

### Prerequisites

- Python `>= 3.10`
- [Ollama](https://ollama.com/) installed and running locally (for the LLaVA-Med chat feature)
- A CUDA-capable GPU is strongly recommended (CPU inference is supported but slow)

### 1. Clone the Repository

```bash
git clone https://github.com/AkramAliShaik/NovusMed.git
cd NovusMed
```

### 2. Create & Activate a Virtual Environment

```bash
# Using venv
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Core Dependencies

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install torch_geometric
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
    -f https://data.pyg.org/whl/torch-2.3.0+cu121.html
pip install streamlit nibabel scikit-image scipy networkx matplotlib numpy pillow
pip install reportlab pynrrd st-clickable-images requests
```

> **Note:** Match your CUDA version in the PyTorch and PyG install URLs. For CPU-only: replace `cu121` with `cpu`.

### 4. Pull the LLaVA-Med Model via Ollama

```bash
# Install Ollama first: https://ollama.com/download
ollama pull llava:7b-v1.6-vicuna-q2_K
```

### 5. Verify Model Weights are Present

Ensure the pre-trained `.pth` files exist at the expected paths:

```bash
# Should output all three files
ls multi_organ_system/models/
# brain_gnn_model.pth  kidney_gnn_model.pth  liver_gnn_model.pth
```

---

## 🚀 Running the Application

### Multi-Organ System (Recommended)

```bash
cd multi_organ_system
streamlit run main.py
```

Open `http://localhost:8501` in your browser. Select an organ from the interactive card UI, upload the corresponding scan, and click **Run Pipeline**.

### Single-Organ Brain Assistant (Legacy)

```bash
# From the repository root
streamlit run app.py
```

### Starting the Ollama LLaVA Server

Ollama must be running in a separate terminal for the chat assistant to function:

```bash
# Terminal 1 — start the inference server
ollama serve

# Terminal 2 — pre-load the model into VRAM
ollama run llava:7b-v1.6-vicuna-q2_K
```

---

## 📋 Supported Scan Formats

| Organ | Scan Type | Format | Notes |
|---|---|---|---|
| **Brain** | FLAIR MRI (3D) | `.nii` / `.nii.gz` | No segmentation mask required |
| **Liver** | CT Scan (3D) | `.nii` / `.nii.gz` | Requires MONAI Multi-Organ mask |
| **Kidney** | CT Scan (3D) | `.nii` / `.nii.gz` | Requires MONAI Multi-Organ mask |
| **Segmentation Mask** | MONAI Multi-Organ | `.nrrd` | For Liver and Kidney pipelines |

> Public datasets compatible with this system include **BraTS** (Brain Tumor Segmentation), **LiTS** (Liver Tumor Segmentation), and **KiTS** (Kidney Tumor Segmentation).

---

## 🔎 GNNExplainer & Interpretability

A key design goal of this system is **explainability-by-design**. Unlike black-box convolutional approaches, the graph-structured inference enables rigorous post-hoc attribution:

- **GNNExplainer** (`torch_geometric.explain`) is applied to the top-3 most suspicious (pathological) supervoxel nodes after classification.
- For each explained node, an **edge importance mask** is computed over 50 optimization epochs, identifying which graph connections (inter-supervoxel adjacencies) were most influential in the classification decision.
- The resulting **subgraph visualizations** (spring-layout, color-coded by tissue class, edge width ∝ importance score) are rendered both in the Streamlit UI and embedded in the generated PDF report.
- The explainability threshold is `> 0.3` for Brain and `> 0.1` for Liver/Kidney to account for differences in graph density.

This makes NovusMed Core a valid tool for **interpretable AI in medical imaging** research.

---

## 🗺 Roadmap

- [ ] **JSON Export Button** — Direct download of the structured diagnostic payload from the Streamlit UI
- [ ] **MONAI Label Auto-Segmentation** — Replace manual mask upload with integrated MONAI Label server
- [ ] **Multi-scan Longitudinal Tracking** — Compare findings across time-series scans for the same patient
- [ ] **REST API Mode** — Expose the pipeline as a FastAPI service for programmatic integration with the Companion App
- [ ] **Transformer-based GNN Backbone** — Upgrade from GCN to Graph Transformer (GT) or Graph Attention Network (GAT) layers
- [ ] **Quantitative Volumetric Reporting** — Report tumor volume in cm³ using voxel spacing from NIfTI header metadata
- [ ] **DICOM Support** — Add `pydicom` ingestion layer to support standard hospital DICOM formats

---

<div align="center">

**NovusMed Core Diagnostic AI** — *Bridging Graph Intelligence and Medical Vision*

Made with ❤️ for research by [AkramAliShaik](https://github.com/AkramAliShaik)

</div>
