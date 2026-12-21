# 🎵 Multimodal Deep Learning for Music Emotion Recognition (MER)

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mer-hybrid-app.streamlit.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **🚀 Live Interactive Demo:** Want to test the trained models on your own MP3/WAV tracks without running any code?  
> 👉 **[Try the Web App here](https://mer-hybrid-app.streamlit.app)**

---

## 📖 Overview

This repository contains the code, trained models, experimental results and full text of my undergraduate thesis on **Music Emotion Recognition (MER)**, evaluated on the **PMEmo** dataset.

Music emotion classification is a challenging machine learning problem. Not only is human emotional perception subjective, but a single song rarely stays in one mood from start to finish—it shifts between calm verses, energetic choruses and emotional bridges.

In this project, I designed and evaluated a **Multimodal Hybrid Deep Learning Architecture** that analyzes music from two complementary perspectives at the same time:
1. **Visual representation:** Mel-Spectrogram images processed by a Convolutional Neural Network (CNN).
2. **Acoustic & statistical representation:** 40 handcrafted Music Information Retrieval (MIR) features processed by a Multi-Layer Perceptron (MLP).

To test whether combining visual and tabular audio data actually improves performance in practice, I trained and compared **five deep learning models** evaluating the proposed hybrid model against four simpler baseline and lightweight architectures—using 5-fold cross-validation, statistical testing and Explainable AI (XAI) techniques.

---

## 💡 Why This Matters (Real-World Applications)

Automatic emotion recognition plays a practical role in modern digital audio systems:
* **Music Streaming & Recommendations:** Powering mood-based playlists and context-aware recommendations tailored to a listener's activity or vibe.
* **Dynamic Song Timeline Analysis:** Instead of assigning a single static label to an entire track, slicing songs into 3-second windows captures how emotion evolves over time—useful for video editing, game soundtracks and media indexing.
* **Music Therapy & Well-being Apps:** Helping curate tracks with specific emotional profiles in a transparent, explainable way.

---

## 🖥️ Interactive Web Application

To make this research easy to explore without installing Python or retraining models, I deployed a web application with Streamlit. Anyone can:
* Upload an MP3 or WAV track.
* Switch between all five trained architectures (Proposed Hybrid, ResNet-18 Baseline, MobileNetV2 Baseline, Lightweight Hybrid and Standalone MLP).
* View the overall emotion distribution (majority voting across the full song) alongside a 3-second timeline plot showing how the predicted mood changes throughout the track.

<p align="center">
  <img src="assets/app_interface.png" alt="Streamlit App Upload & Prediction Interface" width="85%"/>
</p>

<p align="center">
  <img src="assets/app_results.png" alt="Emotion Distribution and 3-Second Timeline Results" width="85%"/>
</p>

---

## 🧠 Methodology & Model Architectures

Audio tracks from the PMEmo dataset are resampled to 22,050 Hz and split into 3-second non-overlapping segments, classified into four emotion classes: **Angry, Calm, Happy, and Sad**.

For every 3-second clip, two types of inputs are extracted:
* **Mel-Spectrogram (224×224 RGB image):** Captures time-frequency energy patterns.
* **40 MIR Acoustic Features (standardized via `StandardScaler`):**
  * 20 **MFCCs** (timbre and spectral shape)
  * 12 **Chroma** features (harmonic and pitch content)
  * 7 **Spectral Contrast** bands (peaks vs. valleys in the spectrum)
  * 1 **Tempo** estimate (BPM)

### The 5 Architectures Compared

| Model | Type | Backbone / Input | Description |
| :--- | :--- | :--- | :--- |
| **`1_ResNet18_Baseline`** | Unimodal (Vision) | ResNet-18 (Spectrograms) | Standard CNN baseline using only Mel-Spectrograms. |
| **`2_Hybrid_Proposed`** | **Multimodal (Fusion)** | **ResNet-18 + 2-Layer MLP** | **Proposed model** fusing visual features with all 40 MIR features via feature concatenation. |
| **`3_MobileNet_Baseline`** | Unimodal (Vision) | MobileNetV2 (Spectrograms) | Lightweight CNN baseline for resource-constrained settings. |
| **`4_Hybrid_Lightweight`** | Multimodal (Fusion) | MobileNetV2 + Compact MLP | Lighter multimodal version pairing MobileNetV2 with a smaller MIR branch. |
| **`5_Standalone_MLP`** | Unimodal (Tabular) | 2-Layer MLP (40 MIR features) | Purely acoustic baseline without spectrogram images. |

---

## 📊 Experimental Results

Because the dataset contains noticeable class imbalance (with *Happy* segments making up the majority of samples), all five models were evaluated primarily using **Macro F1-Score** across **5-Fold Cross-Validation** so that minority emotions (*Calm*, *Angry*, *Sad*) carry equal weight.

### 1. 5-Fold Cross-Validation Comparison (3-Second Segment Level)

| Architecture | Mean Macro F1-Score (± Std) | Best Fold (Macro F1) |
| :--- | :---: | :---: |
| `1_ResNet18_Baseline` | 0.5066 ± 0.0321 | 0.5541 |
| **`2_Hybrid_Proposed`** | **0.5190 ± 0.0262** | **0.5603** |
| `3_MobileNet_Baseline` | 0.5000 ± 0.0084 | 0.5081 |
| `4_Hybrid_Lightweight` | 0.5002 ± 0.0131 | 0.5115 |
| `5_Standalone_MLP` | 0.4748 ± 0.0294 | 0.5184 |

**Key Takeaways:**
* **Consistent improvement from multimodal fusion:** `2_Hybrid_Proposed` achieved the highest mean Macro F1 (**0.5190**) and the highest single-fold score (**0.5603**), outperforming every unimodal baseline in 4 out of 5 folds while reducing variance compared to the standalone ResNet-18 (`±0.0262` vs. `±0.0321`).
* **Strong full-song accuracy:** When segment predictions are aggregated across full tracks via majority voting, the proposed hybrid model reaches **80.00% song-level accuracy**.
* **Efficiency trade-off:** The MobileNetV2 models achieve remarkably stable results (`±0.0084` std for the baseline) at a fraction of ResNet-18's parameter count, making them strong candidates for mobile or edge deployment.

<p align="center">
  <img src="assets/fold_comparison.png" alt="Model Performance Comparison per Fold" width="85%"/>
</p>

<p align="center">
  <img src="assets/f1_boxplot.png" alt="Overall F1-Score Distribution by Architecture" width="75%"/>
</p>

---

### 2. Detailed Performance of `2_Hybrid_Proposed`

Across all 5,811 evaluated 3-second segments:

| Emotion Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Angry** | 0.3333 | 0.3547 | 0.3437 | 592 |
| **Calm** | 0.3101 | 0.4837 | 0.3779 | 459 |
| **Happy** | 0.8737 | 0.8123 | 0.8419 | 3,910 |
| **Sad** | 0.5217 | 0.5094 | 0.5155 | 850 |
| **Macro Avg** | **0.5097** | **0.5400** | **0.5197** | **5,811** |
| **Weighted Avg** | **0.7227** | **0.6954** | **0.7067** | **5,811** |

As shown in the confusion matrix below, the model rarely confuses emotionally opposite arousal states (only 18 *Calm* segments were misclassified as *Angry*), whereas most remaining errors occur between acoustically overlapping moods or reflect the dominance of the *Happy* class.

<p align="center">
  <img src="assets/confusion_matrix.png" alt="Confusion Matrix - 2_Hybrid_Proposed" width="65%"/>
</p>

---

## 🔍 Explainable AI (XAI) Insights

Deep learning models are often treated as black boxes. To understand *why* the hybrid network makes its predictions, I analyzed the relative importance of the 40 MIR acoustic features.

<p align="center">
  <img src="assets/explainable_ai.png" alt="Top 10 Most Important Acoustic Features" width="80%"/>
</p>

The top 10 contributing features are split evenly between timbral and harmonic descriptors:
- **MFCCs (`MFCC_1`, `MFCC_10`, `MFCC_20`, `MFCC_16`, `MFCC_7`):** Hold the highest ranks overall (`MFCC_1` at 100%, `MFCC_10` at ~99%, `MFCC_20` at ~93%, `MFCC_16` at ~79%, and `MFCC_7` at ~70%)—reflecting timbral richness and vocal/instrumental texture.
- **Chroma features (`Chroma_5`, `Chroma_8`, `Chroma_11`, `Chroma_7`, `Chroma_10`):** Account for the remaining half of the top 10 (`Chroma_5` at ~78%, with the rest around 68%–72%)—capturing tonal and harmonic structure (such as major vs. minor tonalities linked to musical valence).
- **Spectral Contrast & Tempo:** Neither appears in the top 10 for this experiment, indicating that the acoustic branch relied primarily on timbre and harmony rather than spectral contrast or tempo.

---

## 📂 Repository Structure

```text
music-emotion-recognition-hybrid/
├── app.py                        # Streamlit web application (Live Demo)
├── requirements.txt              # Python dependencies (CPU-compatible PyTorch)
├── packages.txt                  # Linux audio codecs (ffmpeg, libsndfile1)
├── models/                       # Pre-trained PyTorch weights (.pth) & scaler.pkl
├── notebooks/                    # Training, 5-fold CV, statistical tests & XAI notebook
├── assets/                       # Plots, confusion matrix & evaluation visuals
├── thesis/
│   └── Thesis_Full_Text.pdf      # Complete undergraduate thesis (Greek, with English abstract)
└── README.md
```

---

## ⚙️ Run Locally

You do **not** need to retrain the models to run the app—the pre-trained `.pth` weights and `scaler.pkl` are already included.

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/ElenhMaria/music-emotion-recognition-hybrid.git](https://github.com/ElenhMaria/music-emotion-recognition-hybrid.git)
   cd music-emotion-recognition-hybrid
   ```

2. **Install the required packages:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Make sure `ffmpeg` is installed on your system if you plan to upload `.mp3` files.)*

3. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

To inspect the full training pipeline, data preprocessing, statistical tests and XAI analysis, open the notebook inside `notebooks/`.

---

## 📄 Full Thesis Document

You can read the complete thesis PDF (written in Greek) here:  
👉 **[Download Full Thesis (PDF)](thesis/Thesis_Full_Text.pdf)**

---

## 👩‍💻 Author

**[Anastasiou Eleni Maria]**  
Τhesis advisor [Eftychios Protopapadakis]
B.Sc. in [Applied Informatics-Computer Science and Technology], [University of Macedonia]  
* GitHub: [https://github.com/ElenhMaria]
* LinkedIn: [https://www.linkedin.com/in/eleni-maria-anastasiou-708b73329]
