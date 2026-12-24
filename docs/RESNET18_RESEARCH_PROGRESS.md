# ResNet18 Model Evaluation and Explainability Analysis

> Research notes for the **Fine-Grained Animal Image Classification** project.  
> Dataset: Oxford-IIIT Pet | Task: 37-class cat and dog breed classification

## 1. Research overview

This project investigates fine-grained animal breed classification using transfer learning and convolutional neural networks. Beyond measuring classification accuracy, the work examines model errors and explores which image regions contribute to class predictions.

The current analysis focuses on three questions:

1. How well does a pretrained ResNet18 distinguish the 37 breeds?
2. Which breeds are most frequently confused?
3. Do predicted-class and ground-truth-class Grad-CAM maps reveal useful differences in the model's spatial evidence?

The results below are from the current development and validation experiments. They should be interpreted as an ongoing investigation, not as final claims about breed recognition.

## 2. Dataset and evaluation protocol

The experiments use the Oxford-IIIT Pet Dataset:

- **37 classes:** 12 cat breeds and 25 dog breeds.
- **Official trainval set:** 3,680 images.
- **Official test set:** 3,669 images.

The official trainval annotations were split into training and validation subsets using a stratified 80/20 split with `random_state=42`.

| Subset | Images |
|---|---:|
| Training | 2,944 |
| Validation | 736 |
| Official test | 3,669 |

The official test set is kept separate and has not been used for model selection or hyperparameter tuning.

### Preprocessing

Images are resized to 224 × 224 pixels and normalized using ImageNet channel statistics.

Training augmentation currently includes:

- Random horizontal flip
- Random rotation (up to 10 degrees)
- Color jitter

Validation preprocessing uses resizing, tensor conversion, and ImageNet normalization without random augmentation.

## 3. Model development

### Initial baseline: custom CNN

A custom CNN (PetCNN) was trained from scratch. Its validation accuracy was approximately **23.68%**, motivating the use of transfer learning.

### ResNet18 transfer learning

A ResNet18 pretrained on ImageNet was adapted to predict 37 pet breeds by replacing its final fully connected layer.

The training procedure had two stages:

| Stage | Trainable parameters | Duration | Best validation accuracy |
|---|---|---:|---:|
| 1 | New classification layer; backbone frozen | 15 epochs | 89.13% |
| 2 | `layer4` and classification layer | 10 epochs | 90.90% |

The best checkpoint was selected using validation accuracy:

`results/resnet18/resnet18_official_finetuned_best.pth`

The checkpoint is not included in the repository if it is excluded by `.gitignore`. Reproduce the training process to generate it locally.

## 4. Official validation performance

The selected ResNet18 checkpoint was evaluated on the 736-image validation split.

| Measure | Result |
|---|---:|
| Validation images | 736 |
| Correct predictions | 669 |
| Incorrect predictions | 67 |
| Accuracy | **90.90%** |
| Macro F1-score | Approximately 0.91 |
| Weighted F1-score | Approximately 0.91 |

The following breeds had comparatively lower F1-scores in this evaluation:

| Breed | F1-score |
|---|---:|
| Bengal | 0.71 |
| Havanese | 0.79 |
| Ragdoll | 0.81 |
| Miniature Pinscher | 0.81 |
| Abyssinian | 0.83 |
| Egyptian Mau | 0.83 |

These values identify possible areas for further investigation; they do not by themselves explain why errors occur.

### Most frequent directional confusion pairs

| Ground-truth breed | Predicted breed | Validation errors |
|---|---|---:|
| Bengal | Egyptian Mau | 5 |
| Ragdoll | Birman | 3 |
| Birman | Siamese | 3 |
| Abyssinian | Bengal | 3 |
| Shiba Inu | Beagle | 2 |
| Miniature Pinscher | Chihuahua | 2 |
| Havanese | Wheaten Terrier | 2 |
| Boxer | American Bulldog | 2 |
| American Pit Bull Terrier | Chihuahua | 2 |
| Egyptian Mau | Bengal | 2 |

The Bengal → Egyptian Mau pair was selected for a closer case study because it was the most frequent directional confusion in the validation results.

## 5. Grad-CAM explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) was implemented to inspect spatial regions associated with model class scores.

### Implementation

- Target layer: final residual block of ResNet18 `layer4` (`layer4[-1]`).
- Forward hook: captures feature activations.
- Gradient hook: captures gradients for the selected class score.
- Channel weights: computed by global-average-pooling the gradients over spatial dimensions.
- The weighted feature maps are summed, passed through ReLU, normalized, and resized to the input resolution.
- A Jet colormap is applied and blended with the original image for visualization.

For each selected image, the implementation can generate maps for both:

- The model's predicted class.
- The ground-truth class.

Grad-CAM is a qualitative diagnostic. It indicates spatial regions associated with a class score; it does not prove that a highlighted region is causally responsible for a prediction or that the model has learned breed-specific features.

### Validation-wide visualization run

Grad-CAM visualizations were generated for the validation set:

| Measure | Result |
|---|---:|
| Validation images processed | 736 |
| Correct predictions | 669 |
| Incorrect predictions | 67 |
| Correct examples saved | 74 |
| Incorrect examples saved | 67 |

For correct predictions, up to two examples per breed were saved. All 67 misclassified examples were saved with their original image and predicted-/true-class visualizations.

The run reproduced the previously measured validation accuracy of 90.90%, providing a consistency check on the checkpoint and validation split.

Output directory:

`results/resnet18/grad_cam_validation/`

Each misclassified example folder contains:

- `original.png`
- `predicted_heatmap.png`
- `predicted_overlay.png`
- `true_class_heatmap.png`
- `true_class_overlay.png`

## 6. Case study: Bengal predicted as Egyptian Mau

Five validation images were misclassified as Egyptian Mau when their ground-truth label was Bengal.

Two examples were inspected in more detail.

### 6.1 Visual observations

**Bengal_125**

- Predicted class: Egyptian Mau.
- The predicted-class and true-class Grad-CAM maps highlighted broadly similar regions.
- The predicted-class map appeared slightly displaced relative to the true-class map.

**Bengal_188**

- Predicted class: Egyptian Mau.
- The ground-truth Bengal map appeared to emphasize the cat's face.
- The predicted Egyptian Mau map appeared to emphasize the middle of the cat's body.
- The two maps looked substantially different spatially.

These are visual observations from the generated maps. They do not establish which anatomical or coat features the network used.

### 6.2 Class probabilities and logits

The existing checkpoint was run again on the two images to obtain class probabilities and raw logits.

| Measure | Bengal_125 | Bengal_188 |
|---|---:|---:|
| Ground-truth Bengal probability | 13.4958% | 8.8251% |
| Predicted Egyptian Mau probability | 86.4889% | 89.8948% |
| Bengal logit | 2.4805 | -0.4482 |
| Egyptian Mau logit | 4.3382 | 1.8729 |
| Bengal minus Egyptian Mau logit | -1.8576 | -2.3210 |

Top-five predictions:

**Bengal_125**
1. Egyptian Mau — 86.4889%
2. Bengal — 13.4958%
3. Abyssinian — 0.0059%
4. Russian Blue — 0.0023%
5. British Shorthair — 0.0023%

**Bengal_188**
1. Egyptian Mau — 89.8948%
2. Bengal — 8.8251%
3. Maine Coon — 0.7947%
4. Abyssinian — 0.3776%
5. Sphynx — 0.0672%

Both are high-confidence misclassifications in terms of softmax output. Softmax confidence should not be interpreted as calibrated probability or as a direct measure of correctness.

## 7. Quantitative comparison of Grad-CAM maps

A script was used to compare the predicted-class and ground-truth-class heatmaps for the five Bengal → Egyptian Mau errors.

### Metrics

1. **Cosine similarity:** compares the overall spatial activation patterns.
2. **Pearson correlation:** measures linear association between the activation values at corresponding spatial positions.
3. **Top-20% intersection over union (IoU):** thresholds each map at its own 80th percentile and measures overlap between the resulting high-activation regions.

The saved heatmaps were Jet-coloured PNG files. The analysis approximately reconstructed grayscale activation values by matching RGB colours to the 256-entry Jet lookup table. Consequently, these measurements are approximate and should not be treated as measurements on the original, unquantized Grad-CAM arrays.

### Per-image results

| Image | Cosine similarity | Pearson correlation | Top-20% IoU |
|---|---:|---:|---:|
| Bengal_156 | 0.9152 | 0.8818 | 0.6917 |
| Bengal_189 | 0.8707 | 0.7450 | 0.4277 |
| Bengal_166 | 0.8665 | 0.8347 | 0.6091 |
| Bengal_125 | 0.9348 | 0.8743 | 0.5790 |
| Bengal_188 | 0.4264 | 0.1305 | 0.0936 |
| **Mean** | **0.8027** | **0.6933** | **0.4802** |
| **Standard deviation** | **0.2124** | **0.3193** | **0.2363** |

### Preliminary interpretation

Four of the five examples have relatively high cosine similarity, while Bengal_188 is a clear low-similarity outlier across all three metrics.

This suggests that the predicted and ground-truth class maps often emphasize broadly similar spatial patterns for this confusion pair, but not in every image. The small sample size and approximate heatmap reconstruction limit the strength of this conclusion.

The comparison is descriptive; it does not demonstrate that attention-map similarity causes a classification error.

## 8. Current findings and limitations

### Findings supported by the experiments

- The ResNet18 transfer-learning pipeline achieved 90.90% accuracy on the 736-image validation split.
- Bengal → Egyptian Mau was the most frequent directional confusion, with five validation errors.
- The two inspected examples were classified as Egyptian Mau with high softmax scores.
- Their predicted-/true-class Grad-CAM maps showed different patterns: broadly similar regions for Bengal_125 and visibly different regions for Bengal_188.
- Across all five errors, the reconstructed heatmap similarity metrics showed substantial variation, with Bengal_188 as an outlier.

### Limitations

- The detailed Bengal → Egyptian Mau analysis covers only five validation examples.
- The similarity metrics were computed from reconstructed, colour-mapped and quantized PNG heatmaps rather than the original floating-point Grad-CAM arrays.
- Grad-CAM has limited spatial resolution and should not be treated as a precise segmentation or feature-localization method.
- High softmax scores do not establish calibrated confidence.
- Visual inspection and heatmap similarity cannot establish causal explanations for predictions.
- No occlusion experiment has yet been completed.
- The official test set has not yet been evaluated.

## 9. Next experiment: occlusion sensitivity

The next planned experiment is a controlled occlusion analysis of the five Bengal → Egyptian Mau errors.

For each image:

1. Record baseline Bengal and Egyptian Mau logits.
2. Mask a defined face region and recalculate both logits.
3. Mask a defined body region and recalculate both logits.
4. Mask a defined background region and recalculate both logits.
5. Compare each perturbed result with the unmasked baseline.

The analysis will investigate whether masking different regions changes the two class scores differently and whether the pattern is consistent across examples.

The masking protocol should be consistent and should include a suitable baseline. Because masking can create out-of-distribution inputs, results will be interpreted as sensitivity to image perturbations rather than definitive causal evidence.

## 10. Reproducibility and repository artifacts

Relevant implementation files:

```text
models/resnet18/
    model.py
    train.py
    evaluate.py
    inference.py
    grad_cam.py
    grad_cam_validation.py
    analyze_gradcam_similarity.py
    analyze_class_scores.py
```

Relevant generated results:

```text
results/resnet18/
    official_evaluation/
    grad_cam/
    grad_cam_validation/
        grad_cam_validation_results.csv
        correct_visualization_counts.csv
        bengal_egyptian_mau_similarity.csv
        bengal_egyptian_mau_class_scores.csv
        correct/
        incorrect/
```

The trained checkpoint may be excluded from version control due to its size. To reproduce inference and explainability experiments, first train the model using the documented training pipeline and generate:

`results/resnet18/resnet18_official_finetuned_best.pth`

Run Python modules from the repository root, with the project's virtual environment activated.

## 11. Current project status

| Component | Status |
|---|---|
| Dataset preparation and stratified split | Completed |
| Custom CNN baseline | Completed |
| ResNet18 transfer learning | Completed |
| Official validation evaluation | Completed |
| Confusion-pair analysis | Completed |
| Individual Grad-CAM implementation | Completed |
| Validation-wide Grad-CAM generation | Completed |
| Initial Grad-CAM similarity analysis | Completed |
| Class probability and logit analysis | Completed |
| Occlusion sensitivity experiment | Planned |
| Additional architecture comparisons | Planned |
| Final evaluation on official test set | Pending |

---

**Research status:** This is an ongoing project. The current results establish a validation baseline and an initial explainability/error-analysis workflow. Further controlled experiments are needed before making stronger claims about breed-specific feature learning or the causes of misclassification.
