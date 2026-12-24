# Fine-Grained Animal Image Classification

**Project:** Fine-Grained Animal Image Classification Using Deep Learning  
**Dataset:** Oxford-IIIT Pet Dataset (37 cat and dog breeds)  
**Framework:** PyTorch  
**Hardware:** NVIDIA RTX 3050 (4 GB VRAM)  
**Language:** Python  

---

## 1. Project Objective

Develop a deep learning system capable of classifying images into 37 different
cat and dog breeds, and compare a CNN trained from scratch with a transfer-learning
ResNet18 pipeline.

### Research Questions

1. How effectively can a CNN trained from scratch classify 37 animal breeds?
2. Does data augmentation improve generalisation?
3. How do regularisation techniques affect overfitting?
4. How does transfer learning compare with training a CNN from scratch?
5. Which breeds are most difficult to distinguish?
6. Can Grad-CAM help explain the visual regions influencing model predictions?

---

## 2. Dataset

**Oxford-IIIT Pet Dataset** — https://www.robots.ox.ac.uk/~vgg/data/pets/

| Property | Details |
|---|---|
| Total trainval images | 3,680 |
| Number of classes | 37 (12 cat breeds, 25 dog breeds) |
| Official train/validation split | 2,944 train / 736 validation (80:20 stratified, seed 42) |
| Official test set | Reserved for final evaluation; untouched |

The official ResNet18 pipeline reads `annotations/trainval.txt` only and never
touches `annotations/test.txt`. Images are resized to 224 x 224, converted to
RGB, converted to tensors, and normalized with ImageNet statistics for ResNet18.

---

## 3. Project Structure

```text
fine-grained-image-classification/
│
├── data/
│   └── oxford-iiit-pet/
│       ├── images/
│       └── annotations/
│
├── models/
│   ├── pet_cnn/
│   │   ├── model.py          # PetCNN architecture (from scratch)
│   │   ├── train.py          # PetCNN training script
│   │   ├── evaluate.py       # PetCNN validation evaluation
│   │   └── inference.py      # PetCNN single-image prediction
│   │
│   └── resnet18/
│       ├── model.py          # PetResNet18 wrapper (ResNet18 + 37-class head)
│       ├── train.py          # Official two-stage training pipeline
│       ├── evaluate.py       # Official validation evaluation + error analysis
│       └── inference.py      # ResNet18 single-image prediction
│
├── src/
│   ├── __init__.py
│   ├── dataset.py            # Shared Dataset, transforms and PetCNN loader
│   ├── official_data_loader.py  # Official trainval split + ImageNet transforms
│   └── trainer.py            # Shared train_one_epoch / validate utilities
│
├── app/
│   └── streamlit_app.py      # Streamlit UI using the official ResNet18 checkpoint
│
├── results/
│   ├── pet_cnn/
│   │   ├── petcnn_best.pth
│   │   ├── petcnn_history.csv
│   │   └── evaluation/       # Created when models/pet_cnn/evaluate.py is run
│   │
│   └── resnet18/
│       ├── resnet18_official_feature_best.pth
│       ├── resnet18_official_feature_history.csv
│       ├── resnet18_official_finetuned_best.pth
│       ├── resnet18_official_finetuned_history.csv
│       ├── resnet18_best.pth                 # Legacy experimental checkpoint
│       ├── resnet18_finetuned_best.pth       # Legacy experimental checkpoint
│       ├── resnet18_history.csv              # Legacy experimental history
│       ├── resnet18_finetuned_history.csv    # Legacy experimental history
│       ├── evaluation/                       # Legacy validation evaluation
│       └── official_evaluation/              # Official validation evaluation
│
├── notebooks/
├── archive/                  # Preserved legacy scripts and root artifacts
├── requirements.txt
├── README.md
└── .gitignore
```

All model modules include `__init__.py` files, and scripts add the project root
to `sys.path` so they can be executed directly from the project root.

---

## 4. Models and Training Pipelines

### PetCNN (from scratch)

Architecture: 3 convolutional blocks (3→16→32→64 channels) with ReLU and
max-pooling, followed by flatten, linear 64×28×28→256, ReLU, Dropout(0.5), and
linear 256→37.

Training configuration (unchanged): Adam, lr=0.001, CrossEntropyLoss, batch
size 32, 30 epochs, seed 42, random initialisation.

### ResNet18 (official two-stage transfer learning)

1. **Stage 1 — Feature extraction:** ImageNet-pretrained ResNet18 with the
   backbone frozen; only the 37-class classification head is trained with Adam
   (lr=0.001) for 15 epochs.
2. **Stage 2 — Fine-tuning:** Load the best Stage 1 checkpoint, unfreeze
   `layer4` and `fc`; train with Adam (layer4 lr=1e-5, fc lr=1e-4,
   weight_decay=1e-4) for 10 epochs.

The best validation checkpoints and histories from both stages are saved in
`results/resnet18/`. The Streamlit application and ResNet18 inference default
to `results/resnet18/resnet18_official_finetuned_best.pth`.

---

## 5. Commands (run from the project root)

### Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Training (do not run a full training run unless intended)

```powershell
python models/pet_cnn/train.py
python models/resnet18/train.py
```

### Evaluation

```powershell
python models/pet_cnn/evaluate.py
python models/resnet18/evaluate.py
```

### Inference on a sample image

```powershell
python models/resnet18/inference.py data/oxford-iiit-pet/images/Abyssinian_1.jpg
python models/pet_cnn/inference.py data/oxford-iiit-pet/images/Abyssinian_1.jpg
```

Optional: pass `--checkpoint path/to/checkpoint.pth` to use another checkpoint.

### Streamlit application

```powershell
streamlit run app/streamlit_app.py
```

### Notebooks

```powershell
jupyter notebook notebooks/
```

---

## 6. Results

- `results/pet_cnn/` — PetCNN best checkpoint and training history.
- `results/resnet18/` — official two-stage checkpoints/histories, legacy
  experimental checkpoints/histories, `evaluation/` (legacy split evaluation),
  and `official_evaluation/` (official validation classification report,
  confusion matrix, misclassifications, confusion pairs, and error galleries).
- `archive/` — superseded scripts and root-level architecture diagrams/PDFs
  preserved for reference.

---

## 7. Research Log Summary

- **Experiment 1 — CNN from scratch:** Completed baseline; overfitting observed
  beyond early epochs.
- **Experiment 2 — CNN with augmentation:** Planned; transforms are in place.
- **Transfer learning — ResNet18 official pipeline:** Two-stage feature
  extraction + fine-tuning completed on the official split.
- **Future work:** Regularisation, architecture improvements, ResNet50 /
  EfficientNet / ViT comparisons, Grad-CAM explainability, final test-set
  evaluation.

### References

- Oxford-IIIT Pet Dataset: https://www.robots.ox.ac.uk/~vgg/data/pets/
- PyTorch Tutorials: https://docs.pytorch.org/tutorials/beginner/basics/intro.html
- Stanford CS231n: https://cs231n.github.io/
- ResNet Paper: https://arxiv.org/abs/1512.03385
- Vision Transformer Paper: https://arxiv.org/abs/2010.11929
- Grad-CAM Paper: https://arxiv.org/abs/1610.02391

### Model checkpoint

The trained model weights are excluded from this repository because of their file size.

To run the Streamlit application, download the official fine-tuned ResNet18 checkpoint and place it at:

`results/resnet18/resnet18_official_finetuned_best.pth`

The application requires this checkpoint to perform predictions. Without it, model loading will fail.

The checkpoint is currently not included in the GitHub repository.