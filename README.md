# Fine-Grained Animal Image Classification
## Research Plan and Development Log

**Project:** Fine-Grained Animal Image Classification Using Deep Learning  
**Dataset:** Oxford-IIIT Pet Dataset  
**Framework:** PyTorch  
**Hardware:** NVIDIA RTX 3050 (4 GB VRAM)  
**Language:** Python  
**Status:** Baseline completed; data augmentation experiment next.

---

# 1. Project Objective

Develop a deep learning system capable of classifying images into 37 different cat and dog breeds using fine-grained image classification.

The primary objective is to investigate how different deep learning architectures and training strategies affect classification performance.

### Research Questions

1. How effectively can a CNN trained from scratch classify 37 animal breeds?
2. Does data augmentation improve generalisation?
3. How do regularisation techniques affect overfitting?
4. How does transfer learning compare with training a CNN from scratch?
5. How do CNN architectures compare with Vision Transformers?
6. Which breeds are most difficult to distinguish?
7. Can Grad-CAM help explain the visual regions influencing model predictions?

---

# 2. Dataset

**Oxford-IIIT Pet Dataset**

Dataset source: https://www.robots.ox.ac.uk/~vgg/data/pets/

| Property | Details |
|---|---|
| Total trainval images | 3,680 |
| Number of classes | 37 |
| Cat breeds | 12 |
| Dog breeds | 25 |
| Training images | 2,944 |
| Validation images | 736 |
| Official test set | Reserved for final evaluation |

### Dataset preparation

- Downloaded and extracted dataset locally.
- Inspected image dimensions and class distribution.
- Loaded annotations from `trainval.txt`.
- Created an 80:20 stratified training-validation split.
- Kept the official test set untouched.
- Converted labels from 1–37 to 0–36.

### Preprocessing

- Resize images to 224 × 224.
- Convert images to RGB.
- Convert images into PyTorch tensors.
- Scale pixel values to the 0–1 range.
- Batch size: 32.

---

# 3. Development Environment

- Python virtual environment: `.venv`
- Jupyter kernel: Python (Computer Vision)
- PyTorch with CUDA support
- GPU: NVIDIA GeForce RTX 3050
- NumPy, Pandas, Matplotlib, Scikit-learn, Pillow
- Graphviz and torchview for architecture visualisation

### Project Structure

```text
fine-grained-image-classification/
├── .venv/
├── data/
│   └── oxford-iiit-pet/
│       ├── images/
│       └── annotations/
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── model_training.ipynb
│   └── model_augmentation.ipynb
├── src/
│   └── model.py
├── results/
├── README.md
├── requirements.txt
├── .gitignore
└── plan.md
```

---

# 4. Experiment 1 — CNN From Scratch

**Status: Completed**

### Objective

Build a basic convolutional neural network without pretrained weights and establish a baseline for comparison.

### Architecture

1. Input: 3 × 224 × 224
2. Conv2D: 3 → 32 channels
3. ReLU
4. MaxPooling
5. Conv2D: 32 → 64 channels
6. ReLU
7. MaxPooling
8. Conv2D: 64 → 128 channels
9. ReLU
10. MaxPooling
11. Adaptive Average Pooling
12. Flatten
13. Fully Connected: 128 → 256
14. ReLU
15. Fully Connected: 256 → 37

### Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Batch size | 32 |
| Image size | 224 × 224 |
| Initialisation | Random |

### Implementation Completed

- Custom PetDataset class.
- Training DataLoader.
- Validation DataLoader.
- CNN architecture.
- Forward propagation.
- Loss calculation.
- Backpropagation.
- Optimizer updates.
- Training function.
- Validation function.
- GPU execution.

### Debugging: Small-Subset Overfitting Test

Trained a fresh CNN on 32 training images.

Results:
- Initial accuracy was low.
- Loss decreased consistently.
- Achieved 100% training accuracy after 120 additional epochs.
- Maintained 100% accuracy through the remaining additional epochs.
- Final loss: 0.0416.

**Conclusion:** The model and training pipeline can successfully memorise a small subset.

### Full-Dataset Baseline Results

At epoch 15:

| Metric | Value |
|---|---:|
| Training loss | 3.1915 |
| Training accuracy | 12.23% |
| Validation loss | 3.3255 |
| Validation accuracy | 8.70% |

Later reported checkpoint:

| Metric | Value |
|---|---:|
| Training loss | 2.1808 |
| Training accuracy | 36.51% |
| Validation loss | 3.4059 |
| Validation accuracy | 18.75% |

The plotted learning curves extended to approximately epoch 56.

### Observations

- Training loss decreased consistently.
- Validation loss initially decreased, then increased.
- Training accuracy continued improving.
- Validation accuracy improved more slowly.
- A substantial training-validation gap developed.

**Conclusion:** Evidence of overfitting and limited generalisation.

### Files

- `src/model.py`
- `notebooks/model_training.ipynb`
- `results/`

---

# 5. Experiment 2 — CNN With Data Augmentation

**Status: Setup prepared; training pending.**

### Objective

Investigate whether data augmentation improves the generalisation ability of the CNN.

### Planned Transformations

- Resize to 224 × 224.
- Random horizontal flip.
- Random rotation (±10 degrees).
- Random brightness adjustment.
- Random contrast adjustment.
- Random saturation adjustment.
- Convert to tensor.

Validation images will not be augmented.

### Training Configuration

| Parameter | Value |
|---|---|
| Architecture | PetCNN |
| Initialisation | Random |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Batch size | 32 |
| Epochs | 40 |
| Augmentation | Enabled |

### Research Questions

1. Does validation accuracy improve?
2. Does validation loss decrease?
3. Does the training-validation accuracy gap become smaller?
4. Does augmentation reduce overfitting?
5. Which augmentation strategy is most effective?

### Evaluation

Compare Experiment 2 against Experiment 1 using:
- Training accuracy.
- Validation accuracy.
- Training loss.
- Validation loss.
- Best validation checkpoint.
- Learning curves.

---

# 6. Future Experiments

## Experiment 3 — Regularisation

Investigate:
- Dropout.
- Weight decay (L2 regularisation).
- Early stopping.

Objective: Reduce overfitting and improve generalisation.

## Experiment 4 — CNN Architecture Improvements

Investigate:
- Additional convolutional blocks.
- Batch Normalisation.
- Different channel configurations.
- Different pooling strategies.

Objective: Determine how model capacity affects classification performance.

## Experiment 5 — Transfer Learning

Investigate pretrained models:
- ResNet.
- EfficientNet.

Compare:
- Frozen feature extractor.
- Partial fine-tuning.
- Full fine-tuning.

Objective: Evaluate the benefits of pretrained visual representations.

## Experiment 6 — Vision Transformers

Investigate:
- Vision Transformer (ViT).
- Transfer learning using pretrained ViT weights.

Objective: Compare convolution-based and attention-based visual representations.

## Experiment 7 — Model Evaluation

Evaluate selected models using:
- Accuracy.
- Precision.
- Recall.
- Macro F1-score.
- Confusion matrix.
- Per-class performance.
- Training time and model size.

Use the official test set only after selecting the final model.

## Experiment 8 — Explainable AI

Implement Grad-CAM to visualise which regions of an image influence CNN predictions.

Investigate:
- Correct predictions.
- Incorrect predictions.
- Visually similar breeds.
- Background dependence.

---

# 7. Daily Development Log

Use this section to document every working session.

## Day 1 — Environment and Dataset Setup

**Completed:**
- Created project directory.
- Created Python virtual environment.
- Installed dependencies.
- Configured Jupyter kernel.
- Installed CUDA-enabled PyTorch.
- Downloaded Oxford-IIIT Pet Dataset.
- Explored image dimensions and class distribution.
- Created training and validation split.
- Implemented preprocessing and DataLoaders.

**Challenges:**
- Python execution policy.
- PyTorch CUDA installation.
- Notebook kernel and import paths.

## Day 2 — CNN Implementation

**Completed:**
- Implemented PetCNN.
- Verified forward pass.
- Implemented training function.
- Implemented validation function.
- Configured CrossEntropyLoss and Adam optimizer.
- Ran initial training.

**Challenges:**
- Kernel restarts and missing variables.
- Initial model predictions were nearly constant.
- Initial training accuracy was close to random.

## Day 3 — Debugging and Baseline Analysis

**Completed:**
- Conducted 32-image overfitting test.
- Achieved 100% training accuracy on the subset.
- Trained CNN on full training dataset.
- Extended baseline training.
- Generated training and validation learning curves.
- Identified evidence of overfitting.

**Key observation:**
Training accuracy improved substantially faster than validation accuracy.

**Next:** Investigate data augmentation.

## Day 4 — Data Augmentation

**Status:** Pending.

**Planned:**
- Create augmented training transformations.
- Keep validation transformations unchanged.
- Initialise fresh CNN.
- Train for 40 epochs.
- Save best validation checkpoint.
- Compare against baseline.

---

# 8. Research Log Template

Copy this template for every new working day.

## Day [Number] — [Date]

### Objectives
- 

### Work Completed
- 

### Experiments Conducted
- 

### Results

| Metric | Result |
|---|---|
| Training loss | |
| Training accuracy | |
| Validation loss | |
| Validation accuracy | |

### Observations
- 

### Problems Encountered
- 

### Decisions Made
- 

### Next Steps
- 

### References / Papers
- 

---

# 9. Important Research Practices

1. Keep the official test set untouched until final evaluation.
2. Use the same train-validation split across comparable experiments.
3. Initialise fresh model weights for independent experiments.
4. Change one major experimental factor at a time.
5. Record hyperparameters and results.
6. Save model checkpoints.
7. Keep training and validation metrics separate.
8. Do not report training accuracy as model generalisation performance.
9. Do not discard experiments just because results are poor.
10. Record negative results and explain possible reasons.

---

# 10. Learning Resources

- Oxford-IIIT Pet Dataset: https://www.robots.ox.ac.uk/~vgg/data/pets/
- PyTorch Tutorials: https://docs.pytorch.org/tutorials/beginner/basics/intro.html
- Stanford CS231n: https://cs231n.github.io/
- NumPy Learning: https://numpy.org/learn/
- ResNet Paper: https://arxiv.org/abs/1512.03385
- Vision Transformer Paper: https://arxiv.org/abs/2010.11929
- Grad-CAM Paper: https://arxiv.org/abs/1610.02391

---

# 11. Overall Project Status

| Component | Status |
|---|---|
| Environment setup | Completed |
| Dataset exploration | Completed |
| Data preprocessing | Completed |
| Dataset and DataLoaders | Completed |
| CNN implementation | Completed |
| Training pipeline | Completed |
| Small-subset debugging | Completed |
| Baseline training | Completed |
| Learning-curve analysis | Completed |
| Data augmentation experiment | Pending |
| Regularisation | Planned |
| Improved CNN architectures | Planned |
| Transfer learning | Planned |
| Vision Transformers | Planned |
| Final evaluation | Planned |
| Grad-CAM | Planned |

**Current research stage:** Establishing a reliable baseline and investigating generalisation improvements.

**Next immediate task:** Complete Experiment 2 — CNN with Data Augmentation.
