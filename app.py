import os
import io
import tempfile
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
import librosa
import librosa.display
import numpy as np
from PIL import Image
import joblib

# ==========================================
# 1. ΡΥΘΜΙΣΕΙΣ ΣΕΛΙΔΑΣ
# ==========================================
st.set_page_config(
    page_title="Hybrid Music Emotion Recognition",
    page_icon="🎵",
    layout="wide"
)

# ==========================================
# 2. ΟΡΙΣΜΟΣ ΤΩΝ 5 ΜΟΝΤΕΛΩΝ
# ==========================================
class BaselineResNet(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.resnet = models.resnet18(weights=None)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)

    def forward(self, image, mir_data):
        return self.resnet(image)


class ProposedHybridModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        resnet = models.resnet18(weights=None)
        self.image_features = nn.Sequential(*list(resnet.children())[:-1])
        self.image_out_size = resnet.fc.in_features
        self.mir_net = nn.Sequential(
            nn.Linear(40, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(self.image_out_size + 64, 128), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(128, num_classes)
        )

    def forward(self, image, mir_data):
        img_out = self.image_features(image).squeeze()
        if len(img_out.shape) == 1:
            img_out = img_out.unsqueeze(0)
        mir_out = self.mir_net(mir_data)
        fused = torch.cat((img_out, mir_out), dim=1)
        return self.classifier(fused)


class BaselineMobileNet(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.mobilenet = models.mobilenet_v2(weights=None)
        self.mobilenet.classifier[1] = nn.Linear(self.mobilenet.last_channel, num_classes)

    def forward(self, image, mir_data):
        return self.mobilenet(image)


class HybridLightweightModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        mobilenet = models.mobilenet_v2(weights=None)
        self.image_features = mobilenet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.image_out_size = mobilenet.last_channel
        self.mir_net = nn.Sequential(nn.Linear(40, 32), nn.ReLU())
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.image_out_size + 32, num_classes)
        )

    def forward(self, image, mir_data):
        img_out = self.pool(self.image_features(image)).squeeze()
        if len(img_out.shape) == 1:
            img_out = img_out.unsqueeze(0)
        mir_out = self.mir_net(mir_data)
        fused = torch.cat((img_out, mir_out), dim=1)
        return self.classifier(fused)


class StandaloneMLP(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.mir_net = nn.Sequential(
            nn.Linear(40, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(64, 128), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(128, num_classes)
        )

    def forward(self, image, mir_data):
        mir_out = self.mir_net(mir_data)
        return self.classifier(mir_out)


# ==========================================
# 3. ΒΟΗΘΗΤΙΚΕΣ ΣΥΝΑΡΤΗΣΕΙΣ & CACHING
# ==========================================
def resolve_path(filename):
    for candidate in (os.path.join("models", filename), filename):
        if os.path.exists(candidate):
            return candidate
    return None


@st.cache_resource
def load_scaler():
    scaler_path = resolve_path("scaler.pkl")
    if scaler_path is None:
        return None
    return joblib.load(scaler_path)


@st.cache_resource
def load_model(model_name, _model_class, weights_path):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = _model_class(num_classes=4).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model, device


CLASSES = ["Angry", "Calm", "Happy", "Sad"]
COLORS = {
    "Angry": "#c44e52",
    "Calm": "#4c72b0",
    "Happy": "#55a868",
    "Sad": "#8172b2"
}

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

ALL_MODELS = {
    "Proposed Hybrid (ResNet-18 + MLP)": (ProposedHybridModel, "2_Hybrid_Proposed_Fold_2.pth"),
    "Baseline ResNet-18 (Spectrogram only)": (BaselineResNet, "1_ResNet18_Baseline_Fold_2.pth"),
    "Hybrid Lightweight (MobileNetV2 + MLP)": (HybridLightweightModel, "4_Hybrid_Lightweight_Fold_2.pth"),
    "Baseline MobileNetV2 (Spectrogram only)": (BaselineMobileNet, "3_MobileNet_Baseline_Fold_3.pth"),
    "Standalone MLP (MIR features only)": (StandaloneMLP, "5_Standalone_MLP_Fold_2.pth"),
}

AVAILABLE_MODELS = {}
for name, (cls, fname) in ALL_MODELS.items():
    path = resolve_path(fname)
    if path is not None:
        AVAILABLE_MODELS[name] = (cls, path)


def generate_spectrogram_image(y, sr):
    fig = plt.figure(figsize=(3, 3), dpi=100)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_dB = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(S_dB, sr=sr)
    plt.axis("off")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def extract_mir_features(y, sr, scaler):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20).mean(axis=1)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr).mean(axis=1)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr).mean(axis=1)

    tempo_val = float(np.atleast_1d(tempo)[0])
    features = np.concatenate([mfcc, chroma, [tempo_val], contrast])
    features_scaled = scaler.transform([features])[0]
    return torch.tensor(features_scaled, dtype=torch.float32)


def analyze_audio(audio_path, model_name, scaler):
    ModelClass, weights_path = AVAILABLE_MODELS[model_name]
    model, device = load_model(model_name, ModelClass, weights_path)

    needs_image = ModelClass is not StandaloneMLP
    needs_mir = ModelClass not in (BaselineResNet, BaselineMobileNet)

    y, sr = librosa.load(audio_path, sr=22050)
    chunk_samples = 3 * sr
    total_chunks = len(y) // chunk_samples

    if total_chunks == 0:
        return None, None, "Audio clip must be at least 3 seconds long."

    predictions = []
    progress_bar = st.progress(0, text="Analyzing 3-second segments...")

    with torch.no_grad():
        for i in range(total_chunks):
            y_chunk = y[i * chunk_samples : (i + 1) * chunk_samples]

            img_tensor = None
            if needs_image:
                img = generate_spectrogram_image(y_chunk, sr)
                img_tensor = TRANSFORM(img).unsqueeze(0).to(device)

            mir_tensor = None
            if needs_mir:
                mir_tensor = extract_mir_features(y_chunk, sr, scaler).unsqueeze(0).to(device)

            outputs = model(img_tensor, mir_tensor)
            probs = F.softmax(outputs, dim=1)
            _, pred_idx = torch.max(probs, 1)
            predictions.append(CLASSES[pred_idx.item()])

            progress_bar.progress((i + 1) / total_chunks, text=f"Analyzed segment {i + 1}/{total_chunks}")

    progress_bar.empty()

    counts = Counter(predictions)
    percentages = {cls: (counts.get(cls, 0) / total_chunks) * 100 for cls in CLASSES}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))

    labels = [k for k, v in percentages.items() if v > 0]
    sizes = [v for k, v in percentages.items() if v > 0]
    pie_colors = [COLORS[l] for l in labels]

    ax1.pie(
        sizes,
        labels=labels,
        colors=pie_colors,
        autopct="%1.1f%%",
        startangle=140,
        textprops={"fontsize": 12, "weight": "bold"},
        wedgeprops={"edgecolor": "black"}
    )
    ax1.set_title("Overall Emotion Distribution", fontsize=14, fontweight="bold")

    time_axis = np.arange(0, total_chunks * 3, 3)
    y_map = {"Sad": 0, "Calm": 1, "Happy": 2, "Angry": 3}
    y_values = [y_map[p] for p in predictions]

    ax2.step(time_axis, y_values, where="post", color="black", linewidth=1.5, alpha=0.5)
    ax2.scatter(time_axis, y_values, c=[COLORS[p] for p in predictions], s=100, edgecolor="black", zorder=5)
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_yticklabels(["Sad", "Calm", "Happy", "Angry"], fontsize=12, fontweight="bold")
    ax2.set_xlabel("Time (Seconds)", fontsize=12)
    ax2.set_title("Emotion Timeline (3-sec Windows)", fontsize=14, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    return fig, percentages, None


# ==========================================
# 4. STREAMLIT UI
# ==========================================
st.title("🎵 Deep Learning Music Emotion Recognition")
st.markdown(
    "Multimodal emotion classification combining **Mel-Spectrogram CNNs** and **Music Information Retrieval (MIR)** features. "
    "Upload a song to analyze its emotional profile across 3-second sliding windows."
)

scaler = load_scaler()

with st.sidebar:
    st.header("Configuration")
    if not AVAILABLE_MODELS:
        st.error("No `.pth` model weights found in the repository.")
        st.stop()

    selected_model = st.selectbox("Select Model Architecture", list(AVAILABLE_MODELS.keys()))
    st.markdown("---")
    st.markdown(
        "**About this research**\n\n"
        "Compares unimodal CNN baselines (ResNet-18, MobileNetV2) against multimodal hybrid architectures "
        "fusing visual spectrograms with 40 acoustic MIR features (MFCCs, Chroma, Tempo, Spectral Contrast)."
    )

uploaded_file = st.file_uploader("Upload an audio track (MP3 or WAV)", type=["mp3", "wav"])

if uploaded_file is not None:
    st.audio(uploaded_file)

    if st.button("Analyze Track", type="primary"):
        if scaler is None and AVAILABLE_MODELS[selected_model][0] not in (BaselineResNet, BaselineMobileNet):
            st.error("`scaler.pkl` is missing. Please add it to the `models/` folder.")
        else:
            suffix = os.path.splitext(uploaded_file.name)[1] or ".wav"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(uploaded_file.getbuffer())
                tmp_path = tmp_file.name

            try:
                with st.spinner("Loading model and extracting audio features..."):
                    fig, percentages, error_msg = analyze_audio(tmp_path, selected_model, scaler)

                if error_msg:
                    st.warning(error_msg)
                else:
                    dominant_emotion = max(percentages, key=percentages.get)
                    st.success(f"**Dominant Emotion (Majority Voting):** {dominant_emotion} ({percentages[dominant_emotion]:.1f}%)")

                    cols = st.columns(4)
                    for col, emotion in zip(cols, CLASSES):
                        col.metric(emotion, f"{percentages[emotion]:.1f}%")

                    st.pyplot(fig)
                    plt.close(fig)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)