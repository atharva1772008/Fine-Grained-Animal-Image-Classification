# My Journey: Fine-Grained Animal Image Classification Using Deep Learning

## 1. Introduction — Why I Started

My interest in machine learning and computer vision led me to explore how deep learning models understand and distinguish visual information.

I wanted to build a project that went beyond simply training a model and obtaining an accuracy score. I was particularly interested in fine-grained image classification: identifying categories that may look very similar to one another.

Animal breed classification offered an interesting opportunity to explore this problem. Different breeds can share similar physical characteristics, while small differences in their appearance may influence how a model classifies an image.

This became the motivation behind my project, **Fine-Grained Animal Image Classification Using Deep Learning**.

I chose the Oxford-IIIT Pet Dataset, which contains images belonging to 37 categories: 25 dog breeds and 12 cat breeds.

My initial objective was to develop a working classification system. As the project progressed, however, my interests expanded towards understanding the model's behaviour, investigating the visual information it uses, and studying the reasons behind its predictions.

## 2. How I Started

I began by exploring the dataset and understanding the requirements of a multi-class image classification problem.

The initial dataset preparation involved:
- Understanding the 37 classification categories.
- Organising the images and corresponding labels.
- Preparing training and validation datasets.
- Exploring image dimensions and visual characteristics.
- Establishing a consistent preprocessing pipeline.

The dataset contained 3,680 images, which I divided into:
- Training set: 2,944 images.
- Validation set: 736 images.

I initially wanted to understand how much classification performance I could achieve by building a convolutional neural network myself.

This led to my first implementation, a CNN-based model called PetCNN.

## 3. Challenges and How I Addressed Them

### Challenge 1: Building a classifier from scratch

My first approach was to train a CNN without relying on pretrained model weights.

Although the model successfully learned the training process, its performance remained poor. Even after 40 epochs, the model achieved approximately 25.34% training accuracy and 18.48% validation accuracy.

This made me reconsider my approach.

**My solution:**

I explored transfer learning and selected ResNet18 with pretrained ImageNet weights.

Instead of learning all visual representations from the beginning, the model could use previously learned image features and adapt them to the animal classification task.

This produced a substantial improvement in performance.

### Challenge 2: Distinguishing visually similar breeds

Achieving reasonable overall accuracy was not enough. Some breeds have similar visual characteristics, making it important to understand where the model succeeds and where it struggles.

**My solution:**

I expanded the evaluation process beyond overall accuracy.

I implemented:
- Confusion matrix analysis.
- Per-class performance evaluation.
- Precision, recall and F1-score analysis.
- Investigation of frequently confused breed pairs.

This helped me examine the model's performance at the individual breed level rather than relying on a single aggregate metric.

### Challenge 3: Understanding the influence of colour information

One question that particularly interested me was whether the model relied on colour information when distinguishing between breeds.

I wanted to investigate whether removing or modifying colour information would affect classification performance.

**My solution:**

I conducted controlled image transformation experiments, comparing:
- Original RGB images.
- Reduced-saturation images.
- Grayscale images.

I also investigated the relationship between colour characteristics and changes in classification behaviour.

These experiments demonstrated that colour information can influence classification performance, although its effect varies across breeds.

I used statistical methods, including McNemar's test, correlation analysis and permutation-based analysis, to investigate these observations.

Importantly, I treated these findings as evidence of associations and performance changes rather than proof that colour alone determines the model's decisions.

### Challenge 4: Moving beyond aggregate performance

I realised that a classifier's overall accuracy does not explain everything about its behaviour.

I wanted to investigate whether global colour characteristics and spatial colour variations were associated with changes in classification outcomes.

**My solution:**

I developed additional analysis pipelines to extract global and spatial colour features.

I then examined their relationships with changes in classification margins, including within-breed correlation analysis.

This allowed me to investigate more specific research questions about the relationship between image characteristics and model behaviour.

### Challenge 5: Making the research accessible

As the number of experiments increased, analysing results through separate scripts and output files became inconvenient.

I wanted a central interface through which model performance and experimental findings could be explored.

**My solution:**

I developed an interactive Streamlit research dashboard incorporating:
- Overall model performance.
- Class-level evaluation.
- Confusion analysis.
- Explainability and visual analysis.
- Colour laboratory experiments.
- Spatial colour analysis.
- Research artifact exploration.

I also integrated a live image-classification interface that allows users to upload images and receive the model's top-three breed predictions.

The model checkpoint is hosted separately so that the application can retrieve it when needed, rather than requiring the checkpoint to be committed to the source repository.

## 4. Results Achieved

The project evolved from a basic CNN implementation into a fine-grained classification and model-analysis framework.

Some of the key results include:

| Metric | Result |
|---|---:|
| Classification categories | 37 |
| Dog breeds | 25 |
| Cat breeds | 12 |
| Training images | 2,944 |
| Validation images | 736 |
| ResNet18 validation accuracy | 90.90% |
| Correct validation predictions | 669 / 736 |

The project also produced several experimental findings:

- Classification performance changes when colour information is removed.
- The effect of colour transformations is not uniform across breeds.
- Some global and spatial colour features show associations with changes in classification margins.
- Overall accuracy alone is insufficient to describe the behaviour of a fine-grained classifier.

These findings encouraged me to look at deep learning models not merely as prediction systems, but as systems whose behaviour can be investigated experimentally.

## 5. Limitations and Current Scope

One important limitation of the current implementation is that it performs closed-set classification.

The model has been trained to recognise 37 predefined categories from the Oxford-IIIT Pet Dataset. It does not currently have a validated mechanism for identifying unsupported breeds.

If an image belonging to an untrained breed or an unrelated category is uploaded, the classifier may still assign it to one of its existing classes.

This is an important distinction between classifying known categories and recognising whether an input belongs to any known category.

Other limitations and future evaluation requirements include:
- Independent evaluation using the official test set.
- Further investigation of model confidence and calibration.
- Evaluation under different lighting, backgrounds and image-quality conditions.
- Development and validation of unknown-breed detection methods.

I consider documenting these limitations an important part of presenting the research honestly.

## 6. What I Learned

This project taught me that developing a machine learning system involves considerably more than selecting an architecture and training it.

Some of my most important takeaways were:

1. **Experimentation matters:** My initial CNN did not perform well, but that failure helped me understand why transfer learning was worth exploring.

2. **Accuracy is not the complete picture:** Evaluating individual classes and investigating misclassifications can reveal problems hidden by aggregate metrics.

3. **Research requires controlled experiments:** Changing image characteristics and studying their effects helped me investigate how visual information relates to classification behaviour.

4. **Statistical evidence matters:** Observations should be supported by appropriate analysis, and conclusions should not exceed what the experiments establish.

5. **Limitations are part of research:** Understanding where a model cannot be trusted is as important as demonstrating where it performs well.

6. **Reproducibility and presentation matter:** Organising experiments, preserving model checkpoints and building an interactive dashboard made the project easier to inspect and communicate.

## 7. Conclusion and Future Direction

What began as an attempt to build an animal breed classifier gradually developed into an exploration of fine-grained visual recognition and deep learning model behaviour.

The project helped me gain practical experience with PyTorch, convolutional neural networks, transfer learning, computer vision, statistical analysis and application development.

More importantly, it changed the way I approach machine learning problems. I became increasingly interested in understanding why models make particular predictions, what information influences their decisions, and how their limitations can be measured.

My next objective is to complete a more rigorous evaluation of the existing classifier and investigate methods for identifying unsupported inputs.

I also intend to explore more advanced questions related to visual feature representation, model robustness and explainability.

**For me, this project is not just about achieving a high classification accuracy. It is about learning how to investigate a machine learning system, question its behaviour, and use experimental evidence to understand its capabilities and limitations.**

---

*Project: Fine-Grained Animal Image Classification Using Deep Learning*  
*Dataset: Oxford-IIIT Pet Dataset*  
*Primary architecture: ResNet18*  
*Implementation: Python, PyTorch, Streamlit*  
*Repository: https://github.com/atharva1772008/Fine-Grained-Animal-Image-Classification*