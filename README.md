# Multimodal-VMSST

**Variational Multimodal Shared Semantic-Specific Transfer for Vision-Language Alignment**

PyTorch Lightning implementation of a multimodal VAE that learns aligned representations of images and text by decomposing the latent space into **semantic** (shared) and **noise** (modality-specific) components. Includes a **CLIP-style baseline** for comparison.

---

## Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Installation](#-installation)
- [Usage](#-usage)
- [Hyperparameter Optimization](#-hyperparameter-optimization)
- [Project Structure](#-project-structure)
- [Training Details](#-training-details)
- [Evaluation Metrics](#-evaluation-metrics)
- [Visualization](#-visualization)
- [References](#-references)

---

## Overview

This project implements two models for multimodal learning:

### **1. VMSST (Variational Multimodal Shared Semantic Transfer)**
- Learns **aligned embeddings** for images and text
- **Disentangles** semantic (shared) from modality-specific features
- Enables **cross-modal retrieval** and **zero-shot matching**
- Uses **pre-trained frozen features** (DINOv2 + RoBERTa) for efficient training

### **2. CLIP Baseline (Contrastive)**
- Dual-encoder architecture with symmetric InfoNCE loss
- Direct embedding alignment via contrastive learning
- Learnable temperature parameter

---
## Architecture
### **1. Pre-processing Pipeline**

Extracts frozen features from pre-trained models:

| Modality | Model | Output Dim | File |
|----------|-------|------------|------|
| **Images** | DINOv2 ViT-L/14 | 1024 | [`pre_processing.py`](dataset/pre_processing.py) |
| **Text** | RoBERTa-large (NLI) | 1024 | [`pre_processing.py`](dataset/pre_processing.py) |

**Features:**
- Processes COCO or Flickr30k datasets
- Each image gets **5 captions**
- Mixed precision (FP16) for faster extraction
- Features saved as `.pt` files for fast training

### **2. Model Architecture**
```mermaid
flowchart LR
    subgraph INPUT["**Inputs**"]
        direction TB
        IMG[Image] --> DINO[DINOv2]
        TXT[Caption] --> ROB[RoBERTa]
    end

    subgraph ENCODER["**Encoders**"]
        direction TB
        DINO --> IMG_ENC[Image Encoder<br/>4 DeepProjectionHeads]
        ROB --> TXT_ENC[Text Encoder<br/>4 DeepProjectionHeads]
    end

    subgraph LATENT["**Latent Space**"]
        direction TB
        IMG_ENC --> Z_SEM_I[z_sem_img<br/>512-dim]
        IMG_ENC --> Z_NOI_I[z_noise_img<br/>512-dim]
        TXT_ENC --> Z_SEM_T[z_sem_txt<br/>512-dim]
        TXT_ENC --> Z_NOI_T[z_noise_txt<br/>512-dim]
        Z_SEM_I <-.->|Alignment Loss| Z_SEM_T
    end

    subgraph RECON["**Reconstruction**"]
        direction TB
        SELF_I[Self<br/>z_sem_img ⊕ z_noise_img]
        CROSS_I[Cross<br/>μ_sem_txt ⊕ z_noise_img]
        PURE_I[Pure<br/>z_sem_img ⊕ zeros]
        SELF_T[Self<br/>z_sem_txt ⊕ z_noise_txt]
        CROSS_T[Cross<br/>μ_sem_img ⊕ z_noise_txt]
        PURE_T[Pure<br/>z_sem_txt ⊕ zeros]
    end

    subgraph DECODER["**Decoders**"]
        direction TB
        IMG_DEC[Image Decoder<br/>2 ResBlocks]
        TXT_DEC[Text Decoder<br/>2 ResBlocks]
    end

    Z_SEM_I & Z_NOI_I --> SELF_I
    Z_SEM_T & Z_NOI_I --> CROSS_I
    Z_SEM_I --> PURE_I
    Z_SEM_T & Z_NOI_T --> SELF_T
    Z_SEM_I & Z_NOI_T --> CROSS_T
    Z_SEM_T --> PURE_T

    SELF_I & CROSS_I & PURE_I --> IMG_DEC --> OUT_I[Output<br/>1024-dim]
    SELF_T & CROSS_T & PURE_T --> TXT_DEC --> OUT_T[Output<br/>1024-dim]

    style Z_SEM_I fill:#4A90D9,color:#fff
    style Z_SEM_T fill:#4A90D9,color:#fff
    style Z_NOI_I fill:#7CB342,color:#fff
    style Z_NOI_T fill:#FF9800,color:#fff
```
**File:** [`model/MultimodalVMSST.py`](model/MultimodalVMSST.py)

**Key Components:**
- **`DeepProjectionHead`**: Multi-layer network with residual connections
  - Input projection: 1024 → `encoder_hidden_dim` (default 1024)
  - Residual blocks: `Linear → LayerNorm → GELU → Dropout → Skip`
  - Output projection: `encoder_hidden_dim` → 512
- **Decoder**: Symmetric structure with larger hidden dim (2048)
- **Total latent dim**: 1024 (512 semantic + 512 noise)

### **3. CLIP Baseline Architecture**

**File:** [`model/CLIP.py`](model/CLIP.py)

```python
Input (1024-dim DINO/RoBERTa features)
    ↓
[VISUAL HEAD] → 3-layer MLP → 512-dim normalized embedding
[TEXT HEAD]   → 3-layer MLP → 512-dim normalized embedding
    ↓
Symmetric InfoNCE Loss with learnable temperature
```

---

## Installation

### **1. Clone Repository**
```bash
git clone <repository-url>
cd Multimodal-VMSST
```

### **2. Create Virtual Environment**
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows
```

### **3. Install Dependencies**
```bash
pip install -r requirements.txt
```

**Key Dependencies:**
- `pytorch-lightning`
- `transformers` (RoBERTa)
- `torch` (DINOv2 via torch.hub)
- `wandb` (logging)
- `rich` (terminal output)
- `scikit-learn` (t-SNE/PCA visualization)
- `optuna` (hyperparameter optimization)

---

## Usage

### **Step 1: Preprocess Dataset**

Extract frozen features from images and text:

```bash
python dataset/pre_processing.py
```

**Configuration** (edit in file):
- `FLICKR_ROOT` or `COCO_ROOT`: Dataset path
- `OUTPUT_DIR`: Where to save `.pt` files
- `split`: 'train', 'val', or 'test'

**Output:**
```
data/COCO/
├── train_imgs.pt     # (N×5, 1024) - 5 captions per image
├── train_txts.pt     # (N×5, 1024)
├── train_tokens.pt   # (N×5, seq_len)
└── val_*, test_*
```

### **Step 2: Train VMSST Model**

```bash
python mainVMSST.py
```

**Configuration** (edit [`mainVMSST.py`](mainVMSST.py)):

```python
# Training
TRAIN_MODEL = True
EPOCHS = 50
BATCH_SIZE = 64
LR = 0.000134         # Optuna-optimized (0.001 for original VMSST)

# Architecture
ENCODER_HIDDEN_DIM = 1024
DECODER_HIDDEN_DIM = 2048

# Loss Weights (Optuna-optimized)
LAMBDA = 0.0044       # ELBO weight (0.025 for original VMSST)
BETA = 0.0138         # KL weight (0.025 for original VMSST)
WA = 1.18             # Alignment weight (1 for original VMSST)
WP = 7.02             # Pure semantic weight (0 for original VMSST)

# Regularization
NOISE_DROPOUT = 0.37  # Optuna-optimized (0 for original VMSST)
DROPOUT = 0.12
WD = 0.01             # Weight decay
WARM_UP_EPOCHS = 10   # (0 for original VMSST)
```

### **Step 3: Train CLIP Baseline**

```bash
python mainCLIP.py
```

**Configuration** (edit [`mainCLIP.py`](mainCLIP.py)):

```python
TRAIN_MODEL = True
EPOCHS = 100
BATCH_SIZE = 2048
LR = 1e-4
DROPOUT = 0.35
```

### **Step 4: Evaluate / Inference**

**Option A: Automatic (after training)**
Both scripts auto-evaluate after training completes.

**Option B: Evaluate existing checkpoint**
```python
# In mainVMSST.py or mainCLIP.py
TRAIN_MODEL = False
LOAD_BEST_CHECKPOINT = True
CHECKPOINT_FOLDER = "checkpoints/VMSST/COCO"  # or CLIP
```

**Evaluation Outputs:**
- Text-to-Image and Image-to-Text Recall@1,5,10
- COCO 1K metrics (5-fold cross-validation on 1000 images)
- Semantic similarity metrics
- t-SNE visualization → `latent_space_tsne_2d.png`

---

## Hyperparameter Optimization

The project includes **Optuna-based** hyperparameter search.

**File:** [`optuna_search.py`](optuna_search.py)

### **Run Optimization**

```bash
python optuna_search.py --data_dir ./data/COCO/ --n_trials 50 --epochs 50
```

### **Resume a Study**

```bash
python optuna_search.py --data_dir ./data/COCO/ --n_trials 100 --resume
```

### **Optimized Hyperparameters**

| Parameter | Search Range |
|-----------|--------------|
| `lr` | 1e-5 to 1e-2 (log scale) |
| `batch_size` | [32, 64, 128, 256] |
| `dropout` | 0.0 to 0.5 |
| `noise_dropout` | 0.0 to 0.9 |
| `lambda_elbo` | 0.001 to 0.1 (log scale) |
| `beta_kl` | 0.001 to 0.1 (log scale) |
| `weight_alignment` | 0.1 to 10.0 |
| `weight_pure` | 0.0 to 20.0 |

### **Best Parameters Found**

Results are saved to `optuna_results/best_params.json`:

```json
{
  "best_val_R@1": 28.92,
  "best_params": {
    "lr": 0.000134,
    "batch_size": 64,
    "dropout": 0.122,
    "noise_dropout": 0.369,
    "lambda_elbo": 0.0044,
    "beta_kl": 0.0138,
    "weight_alignment": 1.18,
    "weight_pure": 7.02
  }
}
```

---

## Project Structure

```
Multimodal-VMSST/
├── dataset/
│   ├── CocoKarpathyDataset.py      # COCO dataset loader
│   ├── FlickrKarpathyDataset.py    # Flickr30k dataset loader
│   ├── pre_processing.py           # Feature extraction script
│   └── data_module.py              # PyTorch Lightning DataModule
│
├── model/
│   ├── MultimodalVMSST.py          # Core VAE architecture
│   ├── MultimodalVMSST_Trainer.py  # VMSST training/validation/test logic
│   ├── CLIP.py                     # CLIP baseline model
│   └── CLIP_Trainer.py             # CLIP training/validation/test logic
│
├── utils/
│   ├── eval_metrics.py             # Retrieval & semantic metrics
│   ├── results.py                  # Pretty-print results table
│   ├── visualize_latent.py         # t-SNE visualization (2D/3D)
│   └── radar_chart.py              # Model comparison radar charts
│
├── optuna_results/
│   ├── best_params.json            # Best hyperparameters found
│   └── optuna_study.db             # SQLite database with all trials
│
├── mainVMSST.py                     # VMSST training/evaluation script
├── mainCLIP.py                      # CLIP baseline training/evaluation
├── optuna_search.py                 # Hyperparameter optimization
├── requirements.txt
└── README.md
```

---

## 📊 Evaluation Metrics

**File:** [`utils/eval_metrics.py`](utils/eval_metrics.py)

### **1. Retrieval Performance (R@K)**

**Text-to-Image (T2I):**
- Given a caption, retrieve the correct image from 5000 candidates
- Metrics: `R@1`, `R@5`, `R@10` (Recall at top-K)

**Image-to-Text (I2T):**
- Given an image, retrieve correct caption from 25000 candidates

**CSLS Similarity:**
- Uses Cross-Domain Similarity Local Scaling
- Reduces "hubness" problem in high-dimensional retrieval
- Formula: `2·cos(x,y) - mean_sim_x - mean_sim_y`

### **2. COCO 1K Metrics (5-Fold)**

Follows standard protocol for fair comparison:
- Divides 5000 test images into 5 folds of 1000 images
- Computes R@K for each fold
- Reports mean across folds

### **3. Semantic Quality**

- **Alignment Score**: `sim_positive - sim_negative`
- **Sim Positive**: Cosine similarity of matched (img, txt) pairs
- **Sim Negative**: Average similarity of unmatched pairs

### **4. Zero-Shot Classification**

Proxy task: classify image among 1 correct + K-1 random captions.
Measures quality of semantic embeddings for downstream tasks.

---

## Visualization

### **t-SNE Latent Space**

**File:** [`utils/visualize_latent.py`](utils/visualize_latent.py)

Generates 2D/3D t-SNE projections of latent space:
- **VMSST**: Shows separation between semantic and noise spaces
- **CLIP**: Shows image/text embedding alignment

**Output:** `latent_space_tsne_2d.png`

---

## Training Details

### **VMSST Multi-Objective Loss Function**

The model optimizes a composite objective function balanced by dynamic weights. The loss is computed using **Cosine Distance** on the high-dimensional embeddings.

| Loss Term | Formula | Weight | Purpose |
|-----------|---------|--------|---------|
| **Cross-Translation** | `Dist(Dec(μ_sem_src ⊕ z_noise_tgt*), x_tgt)` | `1.0` | **Primary Objective:** Reconstructs modality B using the *semantic mean* of A and the (potentially zeroed) noise of B. |
| **Self-Reconstruction** | `Dist(Dec(z_sem ⊕ z_noise*), x_orig)` | `λ_elbo` | Standard VAE reconstruction using sampled latents and subject to noise dropout. |
| **Pure Semantic Loss** | `Dist(Dec(z_sem ⊕ 0), x_orig)` | `λ_pure` | **Anti-Shortcut:** Forces reconstruction solely from semantics by explicitly zeroing the noise channel. |
| **Alignment Loss** | `Dist(μ_sem_img, μ_sem_txt)` | `λ_align` | Geometrically minimizes the distance between the semantic centroids of positive pairs. |
| **KL Divergence** | `-0.5 * ∑(1 + logvar - μ² - exp(logvar))` | `β` | Regularizes the latent distributions towards a standard normal distribution. |

> **Legend:**
> * `Dist`: Cosine Distance ($1 - \text{CosineSimilarity}$).
> * `⊕`: Concatenation.
> * `z_noise*`: The noise vector is subject to **Noise Dropout** (replaced with zeros with probability $p$) to prevent information leakage.

### **CLIP Symmetric InfoNCE Loss**

For the baseline, we optimize the standard contrastive loss with a learnable temperature parameter $\tau$:

$$
\mathcal{L}_{CLIP} = - \frac{1}{2} \left( \sum_i \log \frac{e^{sim(I_i, T_i)/\tau}}{\sum_j e^{sim(I_i, T_j)/\tau}} + \sum_i \log \frac{e^{sim(T_i, I_i)/\tau}}{\sum_j e^{sim(T_i, I_j)/\tau}} \right)
$$

### **Optimizer**
- **AdamW** with weight decay
- **Cosine Annealing** learning rate schedule

### **Early Stopping**
- Monitor: `val_R@1`
- Patience: 10-20 epochs
- Mode: maximize

### **Logging**
- **WandB**: Real-time metrics, loss curves
- **Console**: Rich formatted result tables
- **Checkpoints**: Top-5 models saved
