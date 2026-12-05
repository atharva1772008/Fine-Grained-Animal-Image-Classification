# Fine-Grained Animal Image Classification
## Research Project Plan and Experimental Log

**Project:** Fine-Grained Animal Image Classification Using Deep Learning  
**Dataset:** Oxford-IIIT Pet Dataset  
**Task:** Multi-class image classification  
**Number of Classes:** 37  
**Framework:** PyTorch  
**Primary Hardware:** NVIDIA RTX 3050 (4 GB VRAM)

---

# 1. Project Overview

## 1.1 Objective

The objective of this project is to develop and evaluate deep learning models capable of identifying different breeds of cats and dogs from images.

The project uses the Oxford-IIIT Pet Dataset, which contains 37 different pet breeds.

The primary focus is to investigate how different deep learning architectures and training strategies affect fine-grained image classification performance.

The project will progressively explore:

- Convolutional Neural Networks (CNNs) trained from scratch.
- Data augmentation and regularisation.
- Transfer learning using pretrained CNN architectures.
- Fine-tuning pretrained networks.
- Vision Transformers.
- Model evaluation and explainability.

## 1.2 Research Questions

1. How well can a custom CNN classify 37 pet breeds when trained from scratch?
2. Does data augmentation improve the generalisation ability of a CNN?
3. Does transfer learning using pretrained ImageNet features improve classification performance?
4. Does fine-tuning pretrained layers improve performance further?
5. How do CNN architectures compare with Vision Transformers for fine-grained classification?
6. Which pet breeds are most frequently confused by the models?
7. Can explainability techniques help us understand the visual features used by the models?

---

# 2. Dataset Information

## 2.1 Oxford-IIIT Pet Dataset

Official dataset source:

https://www.robots.ox.ac.uk/~vgg/data/pets/

Dataset characteristics:

- Approximately 7,400 images.
- 37 pet breeds.
- 12 cat breeds.
- 25 dog breeds.
- Different image dimensions and orientations.
- Images contain different backgrounds, lighting conditions and poses.

## 2.2 Dataset Split

The dataset provides a training and validation collection (`trainval.txt`) and a separate official test collection.

The training and validation collection was divided using:

```python
train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["class_id"]
)
```

Result:

| Dataset | Images |
|---|---:|
| Training | 2,944 |
| Validation | 736 |
| Official test | Kept separate |

The stratified split maintains approximately the same class distribution in the training and validation sets.

**Important:** The official test set will remain untouched until final model evaluation.

## 2.3 Label Processing

Original class labels range from 1 to 37.

They are converted to 0 to 36 because PyTorch's `CrossEntropyLoss` expects class indices starting at zero.

```python
label = int(row["class_id"]) - 1
```

---

# 3. Development Environment

## 3.1 Hardware

| Component | Configuration |
|---|---|
| Laptop | ASUS TUF Gaming A15 |
| GPU | NVIDIA RTX 3050 |
| VRAM | 4 GB |
| Framework | PyTorch |
| Acceleration | CUDA |
| Development environment | VS Code / Jupyter Notebook |

CUDA availability was verified successfully.

## 3.2 Software and Libraries

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Pillow
- Jupyter Notebook
- Graphviz
- Torchview

## 3.3 Project Directory Structure

```text
fine-grained-image-classification/
│
├── .venv/
│
├── data/
│   └── oxford-iiit-pet/
│       ├── images/
│       └── annotations/
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── model_training.ipynb
│   ├── model_augmentation.ipynb
│   └── 03_resnet18_transfer_learning.ipynb
│
├── src/
│   └── model.py
│
├── results/
│
├── README.md
├── requirements.txt
├── .gitignore
└── plan.md
```

---

# 4. Data Preprocessing

## 4.1 Image Processing

All images are:

- Converted to RGB.
- Resized to 224 × 224 pixels.
- Converted into PyTorch tensors.

Input tensor shape:

```text
[3, 224, 224]
```

For the custom CNN experiments, pixel values are converted to the range [0, 1].

For ResNet18, ImageNet normalisation is additionally applied.

## 4.2 Data Augmentation

The augmentation pipeline uses:

- Random horizontal flipping.
- Random rotation of up to 10 degrees.
- Random brightness adjustment.
- Random contrast adjustment.
- Random saturation adjustment.

Example:

```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.15
    ),
    transforms.ToTensor()
])
```

Validation images do not receive random augmentation.

For ResNet18, the same training augmentation is followed by ImageNet normalisation:

```python
transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)
```

---

# 5. Experiment 1 — Custom CNN From Scratch

## 5.1 Objective

The first experiment establishes a baseline by training a custom CNN without using pretrained weights.

The objective is to understand how well a relatively simple convolutional architecture can learn pet-breed representations directly from the dataset.

## 5.2 Architecture

Custom CNN architecture:

```text
Input Image: 3 × 224 × 224
        |
Conv2D: 3 → 32
        |
ReLU
        |
MaxPooling
        |
Conv2D: 32 → 64
        |
ReLU
        |
MaxPooling
        |
Conv2D: 64 → 128
        |
ReLU
        |
MaxPooling
        |
Adaptive Average Pooling
        |
Flatten
        |
Linear: 128 → 256
        |
ReLU
        |
Linear: 256 → 37
        |
Output
```

Implementation is stored in:

`src/model.py`

## 5.3 Training Configuration

| Parameter | Value |
|---|---|
| Architecture | Custom CNN |
| Initialisation | Random |
| Input size | 224 × 224 |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Data augmentation | None |
| Output classes | 37 |

## 5.4 Training Methodology

- Train the model using the training DataLoader.
- Evaluate using the validation DataLoader.
- Monitor training and validation loss.
- Monitor training and validation accuracy.
- Plot learning curves.
- Save model checkpoints.

A 32-image overfitting test was also performed to verify the training pipeline.

The model eventually achieved 100% accuracy on that small subset, demonstrating that the forward pass, loss calculation, backpropagation and optimiser were functioning.

This test verifies the ability to memorise a small subset, not the ability to generalise.

## 5.5 Results

Initial training showed slow convergence.

Reported later training checkpoint:

| Metric | Value |
|---|---:|
| Training loss | 2.1808 |
| Training accuracy | 36.51% |
| Validation loss | 3.4059 |
| Validation accuracy | 18.75% |

The exact best validation accuracy and minimum validation loss must be extracted from the original training history.

## 5.6 Observations

- The model learned training patterns gradually.
- Training accuracy increased over time.
- Validation accuracy remained relatively low.
- Validation loss began increasing after an initial improvement.
- The learning curves suggested overfitting and limited generalisation.

## 5.7 Conclusion

The custom CNN demonstrated that learning 37 visually similar pet breeds from scratch is challenging with the available training data.

This experiment establishes the baseline against which more advanced approaches will be evaluated.

---

# 6. Experiment 2 — Custom CNN With Data Augmentation

## 6.1 Objective

The second experiment investigates whether data augmentation improves the generalisation performance of the custom CNN.

The architecture remains unchanged. The primary experimental modification is the introduction of data augmentation.

## 6.2 Architecture

The same custom CNN from Experiment 1 is used.

No pretrained weights are introduced.

## 6.3 Training Configuration

| Parameter | Value |
|---|---|
| Architecture | Custom CNN |
| Initialisation | Random |
| Input size | 224 × 224 |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Epochs | 40 |
| Data augmentation | Enabled |

## 6.4 Augmentation Techniques

1. Random horizontal flip.
2. Random rotation.
3. Random brightness adjustment.
4. Random contrast adjustment.
5. Random saturation adjustment.

These transformations introduce additional visual variations during training without requiring new labelled images.

## 6.5 Reported Results

Final epoch:

| Metric | Value |
|---|---:|
| Training loss | 2.5910 |
| Training accuracy | 25.34% |
| Validation loss | 3.1328 |
| Validation accuracy | 18.48% |

The best validation accuracy and minimum validation loss must be extracted from `history_aug`.

## 6.6 Observations

- Training accuracy was lower than the reported later checkpoint from Experiment 1.
- Validation accuracy remained approximately in the same range.
- Validation loss was lower than the reported Experiment 1 checkpoint.
- Data augmentation reduced the model's ability to fit the training data as quickly.
- However, a meaningful improvement in validation accuracy was not established.

## 6.7 Conclusion

Data augmentation changed the training behaviour of the custom CNN but did not produce a clear improvement in validation accuracy in the reported results.

This suggests that augmentation alone may not be sufficient to overcome the limitations of the custom architecture and available dataset.

Further investigation using pretrained representations is justified.

---

# 7. Experiment 3 — ResNet18 Transfer Learning (Feature Extraction)

## 7.1 Objective

The third experiment investigates the effectiveness of pretrained ImageNet features for fine-grained pet-breed classification.

Instead of learning all visual representations from scratch, the model uses features learned from ImageNet.

The pretrained classification layer is replaced with a new layer containing 37 output classes.

## 7.2 Architecture

ResNet18 is used with pretrained ImageNet weights.

ResNet introduces residual connections that allow information to pass through shortcut connections between layers.

The original classification layer is replaced:

```python
num_features = model.fc.in_features

model.fc = nn.Linear(
    num_features,
    37
)
```

## 7.3 Transfer Learning Strategy

All pretrained ResNet18 parameters are frozen.

Only the final fully connected classification layer is trainable.

```python
for param in model.parameters():
    param.requires_grad = False

model.fc = nn.Linear(
    model.fc.in_features,
    37
)
```

This approach is called **feature extraction**.

The pretrained network acts as a fixed feature extractor, while the new classification layer learns to map those features to the 37 pet breeds.

## 7.4 Training Configuration

| Parameter | Value |
|---|---|
| Architecture | ResNet18 |
| Pretrained weights | ImageNet |
| Input size | 224 × 224 |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Epochs | 20 |
| Data augmentation | Enabled |
| Trainable component | Final FC layer |
| Number of classes | 37 |

ImageNet mean and standard deviation are used for normalisation.

## 7.5 Training Results

### Epoch-wise results

| Epoch | Train Loss | Train Acc. | Val Loss | Val Acc. |
|---:|---:|---:|---:|---:|
| 1 | 2.2205 | 47.69% | 1.1283 | 78.67% |
| 2 | 0.9608 | 80.54% | 0.7385 | 81.25% |
| 3 | 0.6794 | 86.21% | 0.5703 | 85.60% |
| 4 | 0.5410 | 87.64% | 0.4941 | 86.96% |
| 5 | 0.4530 | 89.95% | 0.4682 | 88.04% |
| 6 | 0.4124 | 90.35% | 0.4654 | 85.46% |
| 7 | 0.3692 | 90.46% | 0.4199 | 88.45% |
| 8 | 0.3323 | 91.30% | 0.4206 | 87.50% |
| 9 | 0.3085 | 92.43% | 0.4130 | 88.04% |
| 10 | 0.2902 | 92.22% | 0.4282 | 87.64% |
| 11 | 0.2735 | 93.10% | 0.4087 | 87.91% |
| 12 | 0.2634 | 93.04% | 0.3892 | 88.04% |
| 13 | 0.2427 | 94.09% | 0.3867 | 88.45% |
| 14 | 0.2332 | 94.29% | 0.3870 | 88.86% |
| 15 | 0.2142 | 94.84% | 0.3849 | **89.27%** |
| 16 | 0.2090 | 94.57% | 0.3915 | 87.77% |
| 17 | 0.2039 | 94.84% | 0.3757 | 88.86% |
| 18 | 0.1878 | 95.14% | 0.4004 | 87.09% |
| 19 | 0.1888 | 94.94% | 0.3852 | 87.50% |
| 20 | 0.1781 | **95.45%** | **0.3616** | 88.45% |

### Best results

| Metric | Value |
|---|---:|
| Best validation accuracy | **89.27%** |
| Epoch with best validation accuracy | 15 |
| Training accuracy at epoch 20 | 95.45% |
| Validation accuracy at epoch 20 | 88.45% |
| Lowest validation loss | 0.3616 |
| Epoch with lowest validation loss | 20 |

## 7.6 Observations

1. The model achieved 78.67% validation accuracy in its first epoch.
2. Validation accuracy increased rapidly during the initial training epochs.
3. The model achieved its highest validation accuracy of 89.27% at epoch 15.
4. Training accuracy continued increasing until the final epoch.
5. A generalisation gap developed between training and validation accuracy.
6. Validation accuracy fluctuated slightly during later epochs.
7. The lowest validation loss occurred at epoch 20, while the highest validation accuracy occurred at epoch 15.

## 7.7 Interpretation

The results indicate that pretrained ImageNet representations provide highly useful visual features for pet-breed classification.

Compared with the reported scratch-CNN checkpoints, ResNet18 achieved substantially better validation performance.

The difference between training and validation accuracy suggests that some overfitting remains.

## 7.8 Conclusion

ResNet18 feature extraction achieved 89.27% validation accuracy.

This demonstrates the effectiveness of transfer learning for the current fine-grained image classification task.

The results motivate the next experiment, in which selected pretrained layers will be unfrozen and fine-tuned using the pet dataset.

## 7.9 Saved Results

Expected result files:

```text
results/
│
├── resnet18_feature_extraction_best.pth
└── resnet18_feature_extraction_history.csv
```

---

# 8. Experiment 4 — ResNet18 Fine-Tuning

**Status: Planned**

## 8.1 Objective

Investigate whether adapting pretrained ResNet18 features to the Oxford-IIIT Pet Dataset can improve breed classification performance.

Unlike Experiment 3, selected pretrained layers will be allowed to update during training.

## 8.2 Proposed Strategy

- Load pretrained ResNet18 weights.
- Replace the final classification layer with 37 outputs.
- Unfreeze the final residual block (`layer4`).
- Keep earlier layers frozen initially.
- Train the final residual block and classification layer.
- Use a lower learning rate for pretrained parameters.
- Use a separate, higher learning rate for the new classification layer.

## 8.3 Proposed Training Configuration

| Parameter | Proposed value |
|---|---|
| Architecture | ResNet18 |
| Pretrained weights | ImageNet |
| Input size | 224 × 224 |
| Batch size | 32 |
| Optimizer | Adam |
| Backbone learning rate | 0.0001 |
| Classifier learning rate | 0.001 |
| Loss | CrossEntropyLoss |
| Initial epochs | 20 |
| Data augmentation | Enabled |
| Trainable layers | layer4 and FC |

These are initial experimental settings and may be adjusted based on validation performance.

## 8.4 Research Question

Does fine-tuning the final residual block improve performance compared with using a completely frozen pretrained backbone?

## 8.5 Evaluation

- Training and validation accuracy.
- Training and validation loss.
- Precision, recall and F1-score.
- Confusion matrix.
- Comparison with Experiment 3.

---

# 9. Experiment 5 — Vision Transformer (ViT)

**Status: Planned**

## 9.1 Objective

Investigate transformer-based image classification and compare its performance with convolutional neural networks.

## 9.2 Proposed Architecture

Vision Transformer (ViT).

Reference paper:

https://arxiv.org/abs/2010.11929

## 9.3 Key Concepts

- Image patch embedding.
- Positional embeddings.
- Self-attention.
- Transformer encoder blocks.
- Classification token.
- Classification head.

## 9.4 Experimental Approach

Use an appropriate pretrained Vision Transformer and adapt its classification head to the 37 pet breeds.

Evaluate whether attention-based visual representations offer advantages over ResNet18.

The specific model size and fine-tuning strategy will be selected based on GPU memory constraints.

---

# 10. Experiment 6 — Final Evaluation and Explainability

**Status: Planned**

## 10.1 Objective

Evaluate the selected model on the untouched official test set and understand how it makes classification decisions.

## 10.2 Final Test Evaluation

The selected model will be evaluated using:

- Test accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Per-class performance.

The official test set must not be used to repeatedly tune hyperparameters or select checkpoints.

## 10.3 Explainability Using Grad-CAM

Grad-CAM will be used to visualise regions of an image that influence the model's prediction.

Reference paper:

https://arxiv.org/abs/1610.02391

Research objectives:

- Identify image regions important for breed classification.
- Determine whether the model focuses on relevant animal features.
- Investigate incorrect predictions.
- Identify possible background-related biases.

## 10.4 Error Analysis

Investigate:

- Frequently confused breeds.
- Incorrect predictions.
- Images with unusual lighting.
- Different animal poses.
- Occlusion and background variations.
- Similar-looking breeds.

---

# 11. Overall Experimental Comparison

The following table will be maintained throughout the project.

| Experiment | Architecture | Pretrained | Augmentation | Best Val Accuracy |
|---|---|---|---|---:|
| 1 | Custom CNN | No | No | Pending verification |
| 2 | Custom CNN | No | Yes | Pending verification |
| 3 | ResNet18 | Yes | Yes | **89.27%** |
| 4 | ResNet18 Fine-Tuning | Yes | Yes | Pending |
| 5 | Vision Transformer | To be decided | Yes | Pending |

The comparison will use the best validation accuracy from each experiment, alongside validation loss and macro F1-score.

---

# 12. Research Practices and Reproducibility

The following practices will be maintained throughout the project.

## 12.1 Reproducibility

- Use fixed random seeds where possible.
- Maintain consistent train-validation splits.
- Record model architecture and hyperparameters.
- Save training histories.
- Save the best validation checkpoints.
- Record experimental observations.

## 12.2 Fair Comparison

- Keep the same training and validation split.
- Keep the official test set separate.
- Record preprocessing differences.
- Compare validation metrics rather than arbitrary training checkpoints.
- Clearly document differences between experiments.

## 12.3 Model Selection

Validation accuracy and validation loss will be monitored throughout training.

The best checkpoint will be selected using validation performance.

The official test set will only be used for final evaluation.

---

# 13. Learning Resources

### Deep Learning and PyTorch

- PyTorch Tutorials: https://docs.pytorch.org/tutorials/beginner/basics/intro.html
- Stanford CS231n: https://cs231n.github.io/
- NumPy Learning Resources: https://numpy.org/learn/

### Research Papers

- ResNet: https://arxiv.org/abs/1512.03385
- Vision Transformer: https://arxiv.org/abs/2010.11929
- Grad-CAM: https://arxiv.org/abs/1610.02391

### Dataset

- Oxford-IIIT Pet Dataset: https://www.robots.ox.ac.uk/~vgg/data/pets/

---

# 14. Research Progress Log

## Completed Work

### Stage 1 — Dataset Exploration

- Downloaded the Oxford-IIIT Pet Dataset.
- Inspected the image collection.
- Examined class distributions.
- Loaded annotation files.
- Created stratified training and validation splits.
- Established image preprocessing.

### Stage 2 — Custom CNN

- Designed a custom CNN.
- Implemented training and evaluation functions.
- Tested the training pipeline using a small subset.
- Trained the baseline model.
- Analysed learning curves.

### Stage 3 — Data Augmentation

- Created a separate augmentation experiment.
- Applied random image transformations.
- Trained the custom CNN again.
- Recorded training and validation metrics.

### Stage 4 — ResNet18 Feature Extraction

- Loaded pretrained ImageNet ResNet18.
- Froze pretrained layers.
- Replaced the final classification layer.
- Applied ImageNet normalisation.
- Trained the classification head for 20 epochs.
- Achieved 89.27% best validation accuracy.
- Saved the best checkpoint and training history.

## Current Project Status

**Completed:** Experiments 1, 2 and 3.

**Next task:** Complete detailed classification analysis and proceed to Experiment 4 — ResNet18 Fine-Tuning.

---

# 15. Final Project Goal

The overall goal is to develop a systematic experimental study of fine-grained animal image classification.

The project will compare different approaches, understand their strengths and limitations, and investigate how pretrained representations, fine-tuning and attention-based architectures affect classification performance.

The final outcome should include:

- Multiple trained deep learning models.
- Reproducible experimental configurations.
- Comparative performance analysis.
- Class-wise error analysis.
- Explainability visualisations.
- Final evaluation on the official test set.
- A documented research report.
x