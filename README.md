# Deepfake Ses Tespiti ve Görsel Analiz Sistemi

**Hazırlayan:** Sena Tezcan  
**Öğrenci No:** 232923017  
**Ders:** Yapay Zeka

## Canlı Demo

> Streamlit Cloud deploy sonrası link buraya eklenecek.

## Proje Özeti

Yapay zeka ile üretilmiş deepfake ses kayıtlarını tespit eden makine öğrenmesi sistemi.

- **Özellik çıkarma:** MFCC, Chroma, Spectral Contrast, ZCR (46 boyut)
- **Dengeleme:** SMOTE
- **Model:** Random Forest
- **Görselleştirme:** PCA, confusion matrix, feature importance

## Kullanım

### Yerelde çalıştırma

```bash
pip install -r requirements.txt
python train_and_save.py
streamlit run app.py
```

Tarayıcıda `http://localhost:8501` adresi açılır.

### Web arayüzü

1. Hazır demo butonlarıyla gerçek/sahte örnekleri deneyin
2. Veya kendi `.wav` / `.mp3` dosyanızı yükleyin
3. Risk skoru ve karar ekranda gösterilir

## Veri Seti

[Kaggle - Deep Voice Deepfake Voice Recognition](https://www.kaggle.com/datasets/birdy654/deep-voice-deepfake-voice-recognition)

Ses dosyaları boyut nedeniyle repoda yoktur. Eğitim için Kaggle'dan indirin ve `KAGGLE/AUDIO/REAL` ile `KAGGLE/AUDIO/FAKE` klasörlerine yerleştirin.

## Dosya Yapısı

```
├── app.py                  # Streamlit web arayüzü
├── train_and_save.py       # Model eğitimi ve kayıt
├── model.pkl               # Eğitilmiş model
├── scaler.pkl              # Ölçeklendirici
├── deepfake_tespit.ipynb   # Jupyter notebook
├── requirements.txt
├── DEMONSTRATION/          # Demo ses dosyaları
├── pca_grafik.png
├── confusion_matrix.png
└── feature_importance.png
```

## Sonuçlar

![PCA Grafiği](pca_grafik.png)

![Confusion Matrix](confusion_matrix.png)

![Feature Importance](feature_importance.png)

## Risk Skoru

| Risk | Karar |
|------|-------|
| %0 – %40 | Gerçek Ses |
| %40 – %70 | Şüpheli |
| %70 – %100 | Deepfake |
