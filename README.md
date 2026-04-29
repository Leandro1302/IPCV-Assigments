# IPCV Assignments

Course assignments for **Image Processing and Computer Vision (IPCV)**.

---

## Module 1 — Product Recognition of Books

**Notebook:** `IPCV_assignment_module_one.ipynb`

The goal is to detect and localize book covers inside bookshelf scene images using classical computer vision techniques, without any deep learning.

### Pipeline

| Step | Technique |
|------|-----------|
| 1. Data Analysis | EDA on image dimensions and aspect ratios |
| 2. Preprocessing | CLAHE (Contrast Limited Adaptive Histogram Equalization) in LAB color space |
| 3. Feature Extraction | RootSIFT keypoint detection and description |
| 4. Descriptor Matching | FLANN-based matcher with Lowe's ratio test |
| 5. Localization | Homography estimation via RANSAC |
| 6. Detection | Bounding box projection from model corners to scene |
| 7. Iteration | Keypoint filtering inside found bounding boxes for multi-book detection |

The pipeline runs iteratively on each scene: after a book is found, its bounding box region is masked out from the scene keypoints, and the search continues for remaining books.

### Libraries
`opencv-python`, `numpy`, `matplotlib`, `pandas`

---

## Module 2 — Pet Classification

**Notebook:** `IPCV_assignment_module_two.ipynb`

The goal is to classify 37 breeds of cats and dogs from the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/), using both a custom CNN and a fine-tuned pretrained model.

### Part 1 — Custom Network: PetNet

A convolutional neural network designed and trained from scratch.

**Architecture:**
- Initial convolutional layer followed by configurable `ConvBlock` stages
- Each `ConvBlock` contains two Conv layers with optional Batch Normalization and downsampling
- Global Average Pooling (GAP) as the final spatial reduction
- Fully connected classification head

**Training setup:**
- Input size: 128×128
- Data augmentation: `RandomResizedCrop`, `RandomHorizontalFlip`, `ColorJitter`, `RandomGrayscale`, `GaussianBlur`, MixUp (from epoch 10)
- Loss: `CrossEntropyLoss` with label smoothing (0.1)
- Optimizer: `AdamW` with weight decay
- Scheduler: `OneCycleLR`
- 150 epochs

**Ablation study** — 7 ablations evaluated against the baseline:

| Ablation | Change |
|----------|--------|
| 1 | Reduced depth (3 ConvBlocks instead of 4) |
| 2 | No label smoothing |
| 3 | No Batch Normalization |
| 4 | Max Pooling instead of Global Average Pooling |
| 5 | No MixUp augmentation |
| 6 | Only resize (no augmentation pipeline) |
| 7 | No OneCycleLR scheduler |

Results confirm that data augmentation (especially MixUp), Batch Normalization, and the learning rate scheduler are the most impactful components.

### Part 2 — Fine-tuning ResNet-18

A pretrained ResNet-18 (ImageNet weights) is adapted to the 37-class pet dataset.

**Experiments:**

| Configuration | Key Change |
|---------------|-----------|
| Original hyperparameters | Same hyperparams as PetNet (128×128 input) |
| Resized | Input resized to 256→crop 224 (native ResNet resolution) |
| Lowered augmentations | Reduced aggressive transforms (no scale jitter) |
| No label smoothing & MixUp | Removed regularization techniques |
| Unfreezing layer4 | Fine-tuned last residual block |
| Unfreezing layer3–1 | Progressive unfreezing with layer-specific learning rates |

Progressive unfreezing with adapted input resolution and controlled augmentations yielded the best performance, significantly outperforming the custom PetNet trained from scratch.

### Libraries
`torch`, `torchvision`, `torchinfo`, `numpy`, `matplotlib`

---

## Repository Structure

```
IPCV_Assignments/
├── IPCV_assignment_module_one.ipynb   # Book detection pipeline
└── IPCV_assignment_module_two.ipynb   # Pet classification
```

## Authors

| ID | Name | Email |
|----|------|-------|
| 0001157160 | Leandro Battistoni | leandro.battistoni@studio.unibo.it |
| 0001189368 | Giovanni Ponzuoli | giovanni.ponzuoli@studio.unibo.it |
| 0001189110 | Simone Rimondi | simone.rimondi5@studio.unibo.it |
