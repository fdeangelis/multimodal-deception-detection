# Multimodal Deception Detection Using AI

This repository presents a **multimodal deception detection** project that combines computer vision, audio processing, natural language processing, and deep learning to classify statements as **truthful** or **deceptive**.  
The project is based on the analysis of real-life trial videos and focuses on integrating visual, acoustic, and linguistic cues into a unified prediction pipeline.

## Overview

The goal of this project is to explore whether deception can be detected automatically through a multimodal AI system.  
The proposed approach analyzes short video clips together with their transcripts and audio tracks, extracting meaningful features from each modality and combining them within a neural architecture designed for binary classification.

A detailed technical description of the project is available in the accompanying report:

- `Report-Deception-Detection.pdf` 

## Dataset

The project uses the **Real-life Deception Detection 2016** dataset, composed of **121** video clips extracted from public judicial proceedings.  
The dataset is nearly balanced, with **61 deceptive** and **60 truthful** samples, and includes video, audio, transcripts, and gestural annotations. 

## Methodology

The system is built around three main sources of information:

### Video branch
Visual features are extracted from video frames using **ResNet-18**, together with additional cues such as facial behavior, brightness, contrast, and optical flow. 

### Audio branch
Audio features are derived from speech using **OpenSMILE** and **Librosa**, including prosodic and spectral descriptors such as MFCCs, pitch, jitter, and shimmer. 

### Text branch
Textual representations are obtained from **DistilBERT** embeddings combined with linguistic and readability-based features, including sentiment, POS ratios, negations, and lexical complexity.

### Multimodal fusion
The extracted modality-specific features are integrated through a custom neural architecture with separate branches and an attention-based fusion mechanism for final prediction. 

## Results

The final model achieved approximately **72% accuracy**, with an **F1-score of 0.7586** and an **AUC-ROC of 0.7885** on the validation setup reported in the project. 
The results are promising, but they are still limited by the small dataset size and by the variability of real-world audiovisual data.

## Repository contents

```text
multimodal-deception-detection/
├── README.md
├── Report-Deception-Detection.pdf
├── requirements.txt
└── assets/
    └── figures/
        │   ├── length_transcriptions.png
        │   ├── pca_3d_features_videos.png
        │   ├── top_10_videos.png
        │   ├── video_distributions.png
        │   ├── violin_distributions.png
        │   └── violin_on_videos_distributions.png
        ├── outputs/
        │   ├── deceptive_trial_lie_001.mp4
        │   ├── truthful_trial_truth_001.mp4
        │   ├── trial_lie_001_segmentation.png
        │   ├── trial_lie_002_segmentation.png
        │   ├── trial_truth_001_segmentation.png
        │   └── trial_truth_002_segmentation.png
        └── training/
            ├── conf_matrix.png
            ├── roc_curve.png
            └── training_history.png
```

## Main challenges

Some of the main difficulties encountered during the project were:

- Limited dataset size.
- High feature dimensionality.
- Noise in real-world video and audio data.
- Difficulty in generalizing from a relatively small number of samples. 

## Limitations and future work

Although the project demonstrates the feasibility of multimodal deception detection, the current model is not yet reliable enough for real-world deployment.  
Future improvements could include larger datasets, multimodal transformers, better fusion strategies, and interpretability tools such as SHAP or LIME. 

