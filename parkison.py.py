import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import parselmouth
from parselmouth.praat import call
import joblib
import os
import tempfile
from streamlit_mic_recorder import mic_recorder

st.set_page_config(page_title="Parkinson's Voice Detector", layout="wide")
st.title("🎤 Parkinson's Disease Detection from Voice")
st.markdown("Upload an audio file or record your voice to analyse.")

MODEL_DIR = r"C:\Users\91999\Downloads\Parkinson's Model"  # Change to your folder

@st.cache_resource
def load_models():
    models = {}
    model_files = {
        "SVM": r"C:\Users\91999\Downloads\Parkinson's Model\01_SVM_AUC1.0000.pkl",
        "KNN": r"C:\Users\91999\Downloads\Parkinson's Model\02_KNN_AUC1.0000.pkl",
        "Logistic Regression": r"C:\Users\91999\Downloads\Parkinson's Model\03_Logistic_Regression_AUC1.0000.pkl",
        "Naive Bayes": r"C:\Users\91999\Downloads\Parkinson's Model\04_Naive_Bayes_AUC1.0000.pkl",
        "MLP": r"C:\Users\91999\Downloads\Parkinson's Model\05_MLP_AUC1.0000.pkl"
    }
    for display_name, filename in model_files.items():
        path = os.path.join(MODEL_DIR, filename)
        if os.path.exists(path):
            models[display_name] = joblib.load(path)
        else:
            st.error(f"Model file not found: {path}")
            st.stop()

    scaler = joblib.load(os.path.join(MODEL_DIR, r"C:\Users\91999\Downloads\Parkinson's Model\scaler.pkl"))
    le = joblib.load(os.path.join(MODEL_DIR, r"C:\Users\91999\Downloads\Parkinson's Model\label_encoder.pkl"))
    return models, scaler, le

models, scaler, le = load_models()

# ---------- Feature extraction (24 features) ----------
def extract_features_from_audio(y, sr):
    sound = parselmouth.Sound(y, sampling_frequency=sr)

    pitch = sound.to_pitch()
    pitch_values = pitch.selected_array['frequency']
    pitch_mean = np.nanmean(pitch_values[pitch_values > 0]) if any(pitch_values > 0) else 0

    harmonicity = call(sound, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
    hnr = call(harmonicity, "Get mean", 0, 0)

    point_process = call(sound, "To PointProcess (periodic, cc)", 75, 500)
    jitter = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shimmer = call([sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)

    # Librosa: now using 17 MFCCs
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=17)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)

    features = np.hstack([
        np.mean(mfcc, axis=1),
        np.mean(centroid),
        np.mean(bandwidth),
        np.mean(zcr),
        pitch_mean,
        hnr,
        jitter,
        shimmer
    ])  # total 24

    voice_indicators = {
        "Jitter": jitter,
        "Shimmer": shimmer,
        "HNR": hnr,
        "Pitch": pitch_mean
    }
    return features, voice_indicators

def predict(features):
    features_scaled = scaler.transform([features])
    probs = {}
    for name, model in models.items():
        prob = model.predict_proba(features_scaled)[0][1]
        probs[name] = prob
    avg_prob = np.mean(list(probs.values()))
    pred_class = 1 if avg_prob >= 0.5 else 0
    return probs, avg_prob, pred_class

# ---------- UI ----------
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📥 Input")
    option = st.radio("Choose input method:", ("Upload audio file", "Record from microphone"))

    audio_bytes = None
    if option == "Upload audio file":
        uploaded_file = st.file_uploader("Choose an audio file", type=["wav", "mp3", "m4a"])
        if uploaded_file:
            audio_bytes = uploaded_file.read()
    else:
        st.markdown("Click the microphone to start recording (max 5 seconds)")
        recording = mic_recorder(start_prompt="🔴 Record", stop_prompt="⏹️ Stop", format="wav")
        if recording:
            audio_bytes = recording["bytes"]

    if audio_bytes:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        y, sr = librosa.load(tmp_path, sr=None)
        os.unlink(tmp_path)

        features, voice_indicators = extract_features_from_audio(y, sr)
        probs, avg_prob, pred_class = predict(features)

        st.session_state['probs'] = probs
        st.session_state['avg_prob'] = avg_prob
        st.session_state['pred_class'] = pred_class
        st.session_state['voice_indicators'] = voice_indicators
        st.session_state['mfcc'] = features[:17]   # store first 17 MFCCs for radar
        st.success("Analysis complete!")

with col2:
    st.subheader("📊 Prediction")
    if 'pred_class' in st.session_state:
        pred_class = st.session_state['pred_class']
        avg_prob = st.session_state['avg_prob']

        st.metric("Confidence (average)", f"{avg_prob*100:.1f}%")
        st.progress(avg_prob)

        if pred_class == 0:
            st.success("### ✅ No Parkinson's Detected")
        else:
            st.error("### ⚠️ Parkinson's Detected")

        st.markdown("**Probability Distribution**")
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.barh(["Healthy", "Parkinson's"], [1-avg_prob, avg_prob], color=['green', 'red'])
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(['0%', '50%', '100%'])
        st.pyplot(fig)
        plt.close()

if 'probs' in st.session_state:
    st.markdown("---")
    st.subheader("🤖 Model Probabilities & Confidence Scores")

    probs = st.session_state['probs']
    df_probs = pd.DataFrame({
        'Model': list(probs.keys()),
        'Probability': list(probs.values())
    }).sort_values('Probability', ascending=False)

    fig, ax = plt.subplots(figsize=(6, 3))
    bars = ax.barh(df_probs['Model'], df_probs['Probability'], color='steelblue')
    ax.set_xlim(0, 1)
    ax.set_xlabel('Probability of Parkinson\'s')
    ax.set_ylabel('Model')
    ax.set_title('Per-Model Confidence')
    for bar, prob in zip(bars, df_probs['Probability']):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                f'{prob*100:.1f}%', va='center')
    st.pyplot(fig)
    plt.close()

    st.markdown("**Confidence Scores (progress)**")
    cols = st.columns(2)
    for i, (_, row) in enumerate(df_probs.iterrows()):
        with cols[i % 2]:
            st.markdown(f"**{row['Model']}**")
            st.progress(row['Probability'], text=f"{row['Probability']*100:.1f}%")

if 'mfcc' in st.session_state:
    st.markdown("---")
    col5, col6 = st.columns(2)

    with col5:
        st.subheader("📡 MFCC Radar Chart (first 8)")
        mfcc_vals = st.session_state['mfcc'][:8]   # first 8 of 17 MFCCs
        categories = [f"MFCC {i+1}" for i in range(8)]

        fig = plt.figure(figsize=(4, 4))
        ax = fig.add_subplot(111, projection='polar')
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        values = mfcc_vals.tolist() + mfcc_vals[:1]
        values=list(values)
        values+=values[:1]
        angles=list(angles)
        angles += angles[:1]
        ax.plot(angles, values, 'o-', linewidth=2)
        ax.fill(angles, values, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(min(mfcc_vals)-10, max(mfcc_vals)+10)
        st.pyplot(fig)
        plt.close()

    with col6:
        st.subheader("🗣️ Voice Feature Indicators")
        v = st.session_state['voice_indicators']
        st.markdown(f"""
        - **Jitter:** `{v['Jitter']:.4f}`  
        - **Shimmer:** `{v['Shimmer']:.4f}`  
        - **HNR:** `{v['HNR']:.2f} dB`  
        - **Pitch:** `{v['Pitch']:.2f} Hz`
        """)

        st.subheader("🔍 Feature Importance")
        importance_data = {
            "MFCC": 28,
            "HNR": 21,
            "Shimmer": 14,
            "Pitch": 7,
            "Jitter": 7,
            "Spectral Centroid": 7,
            "Spectral Bandwidth": 7,
            "Zero Crossing": 7
        }
        df_imp = pd.DataFrame(importance_data.items(), columns=["Feature", "Importance"])
        fig, ax = plt.subplots(figsize=(4, 2.5))
        sns.barplot(data=df_imp, y='Feature', x='Importance', palette='rocket', ax=ax)
        ax.set_xlabel('Relative Importance')
        st.pyplot(fig)
        plt.close()