# Cross-Domain Transfer Learning of a Hybrid CNN-GNN Framework for Regional Landslide Detection in the Nepal Himalaya

**An ongoing research project exploring deep learning and graph neural networks for landslide segmentation, with the goal of transferring knowledge from the Landslide4Sense dataset to the Nepal Himalayan region.**

## Overview

Landslides are a significant natural hazard in the Himalayan region, where steep terrain, geological conditions and seasonal rainfall contribute to slope instability.

This project investigates a hybrid deep learning framework that combines Convolutional Neural Networks (CNNs) and Graph Neural Networks (GNNs) for landslide detection and segmentation.

The primary objective is to leverage the learned representations from the Landslide4Sense dataset and investigate their applicability to regional satellite imagery from the Nepal Himalaya.

Unlike conventional CNN-based segmentation approaches that primarily capture local spatial features, the proposed architecture incorporates a Graph Attention Network (GAT) at the feature bottleneck to explore relationships between spatial regions.

**Project status:** Ongoing research and experimentation.

## Research Objectives

- Develop a baseline U-Net model for landslide segmentation.
- Investigate cross-domain transfer learning from Landslide4Sense to Nepal Himalayan imagery.
- Develop a hybrid CNN-GNN architecture combining spatial feature extraction with graph-based attention.
- Evaluate model performance using segmentation metrics such as IoU, Dice/F1, precision and recall.
- Investigate the challenges of regional domain adaptation and generalization.

## Proposed Architecture

The proposed framework follows an encoder-decoder segmentation architecture with a graph-based feature learning component.

**Architecture pipeline:**

```text
8-Channel Satellite Imagery
          |
          v
    CNN Encoder
      (ResU-Net)
          |
          v
    Feature Bottleneck
          |
          v
 Graph Attention Network
        (GAT)
          |
          v
    CNN Decoder
          |
          v
 Landslide Segmentation
        Mask
```

### Key Components

**1. ResU-Net Encoder**

Uses residual convolutional blocks to extract hierarchical spatial features from multispectral and auxiliary input channels.

**2. Graph Attention Network**

Introduces graph-based feature interactions at the bottleneck. The attention mechanism is intended to capture relationships between spatial feature representations.

**3. Decoder**

Reconstructs spatial resolution and generates pixel-level landslide segmentation predictions.

**4. Input Representation**

The model uses 8-channel satellite imagery with a spatial resolution of 128 × 128 pixels.

The hybrid architecture is currently under development and evaluation.

## Dataset

### Landslide4Sense

The Landslide4Sense dataset serves as the primary source for developing and evaluating the initial segmentation models.

Current experimental split:

| Split | Samples |
|---|---:|
| Training | 3,799 |
| Validation | 245 |
| Testing | 800 |

### Nepal Himalayan Dataset

A regional dataset is being prepared using satellite imagery and associated landslide information from the Nepal Himalaya.

Approximately 2,500 image patches have been extracted for regional experimentation.

The regional dataset is intended to support cross-domain evaluation and investigation of model generalization beyond the original training domain.

## Model Training

The experiments are implemented using **PyTorch**.

Current training configuration includes:

- Random seed: 1234
- Mixed Precision Training (AMP): Enabled
- DataLoader workers: 2
- Sampling: WeightedRandomSampler
- Augmentation: Horizontal/vertical flips, RandomRotate90 and affine transformations
- Loss functions under investigation: Dice Loss, Binary Focal Loss and combined Focal-Dice objectives

The experiments aim to address class imbalance and improve segmentation performance, particularly for landslide regions.

## Preliminary Results

A baseline U-Net model was trained for 50 epochs using a combined Dice and Focal Loss objective.

**Baseline validation performance:**

| Metric | Score |
|---|---:|
| Validation Loss | 0.1603 |
| IoU | 0.5453 |
| F1 / Dice Score | 0.7005 |
| Precision | 0.6670 |
| Recall | 0.7436 |

These results represent the initial baseline, not the proposed hybrid CNN-GNN model.

The baseline will be used as a reference for evaluating subsequent architectural improvements and cross-domain experiments.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Computer Vision | CNN, U-Net, ResU-Net |
| Graph Learning | Graph Neural Networks, Graph Attention Networks |
| Data Processing | Multispectral satellite imagery |
| Training | Mixed Precision, Data Augmentation |
| Evaluation | IoU, Dice/F1, Precision, Recall |

## Current Development Status

The project is actively being developed.

| Component | Status |
|---|---|
| Landslide4Sense data preparation | Experimental pipeline established |
| Baseline U-Net | Implemented and evaluated |
| Training and evaluation pipeline | Implemented |
| Nepal Himalayan dataset preparation | In progress |
| Hybrid ResU-Net + GAT architecture | Under development |
| Cross-domain transfer experiments | Planned / ongoing |
| Comparative evaluation | Pending further experiments |

## Future Work

- Complete the hybrid CNN-GNN architecture.
- Evaluate the proposed architecture against the baseline U-Net.
- Conduct cross-domain experiments using Nepal Himalayan imagery.
- Investigate domain adaptation and generalization performance.
- Perform ablation studies to understand the contribution of graph attention.
- Improve segmentation performance through architectural and loss-function experimentation.

## Research Scope

This project is an ongoing investigation into the combination of CNN-based image segmentation and graph-based feature learning for regional landslide detection.

The reported results are preliminary and should not be interpreted as evidence of successful cross-domain generalization until the corresponding experiments are completed.
