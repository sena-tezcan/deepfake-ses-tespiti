"""Notebook ile ayni pipeline: ozellik cikar -> SMOTE -> Random Forest -> kaydet."""
import os

import joblib
import librosa
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

REAL_PATH = os.path.join("KAGGLE", "AUDIO", "REAL")
FAKE_PATH = os.path.join("KAGGLE", "AUDIO", "FAKE")


def ses_ozellik_cikar(dosya_yolu):
    ses, sr = librosa.load(dosya_yolu, sr=22050, duration=5)

    mfcc = librosa.feature.mfcc(y=ses, sr=sr, n_mfcc=13)
    chroma = librosa.feature.chroma_stft(y=ses, sr=sr)
    spectral_contrast = librosa.feature.spectral_contrast(y=ses, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(ses)

    return np.hstack([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(chroma, axis=1),
        np.mean(spectral_contrast, axis=1),
        np.mean(zcr),
    ])


def veri_yukle():
    x, y = [], []

    for dosya in os.listdir(REAL_PATH):
        if dosya.endswith(".wav"):
            x.append(ses_ozellik_cikar(os.path.join(REAL_PATH, dosya)))
            y.append(0)

    for dosya in os.listdir(FAKE_PATH):
        if dosya.endswith(".wav"):
            x.append(ses_ozellik_cikar(os.path.join(FAKE_PATH, dosya)))
            y.append(1)

    return np.array(x), np.array(y)


def main():
    print("Ses dosyalari isleniyor...")
    x, y = veri_yukle()
    print(f"Toplam {len(y)} dosya, ozellik boyutu: {x.shape}")

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    smote = SMOTE(random_state=42, k_neighbors=3)
    x_balanced, y_balanced = smote.fit_resample(x_scaled, y)
    print(f"SMOTE sonrasi: {len(y_balanced)} ornek")

    x_train, x_test, y_train, y_test = train_test_split(
        x_balanced, y_balanced, test_size=0.2, random_state=42, stratify=y_balanced
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(x_train, y_train)

    accuracy = model.score(x_test, y_test)
    print(f"Test dogrulugu: %{accuracy * 100:.2f}")

    joblib.dump(model, "model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("model.pkl ve scaler.pkl kaydedildi.")


if __name__ == "__main__":
    main()
