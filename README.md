# CNN from Scratch vs Transfer Learning — Klasifikasi Citra Biner

> **Tugas Individu | Mata Kuliah Pembelajaran Mesin**  
> Program Studi Informatika

---

## Deskripsi Proyek

Proyek ini membandingkan dua pendekatan deep learning untuk klasifikasi citra biner:

| | Eksperimen 1 | Eksperimen 2 |
|---|---|---|
| **Pendekatan** | CNN from Scratch | Transfer Learning |
| **Dataset** | CIFAR-10 (Airplane vs Automobile) | Cats vs Dogs |
| **Model** | Custom CNN 3-blok | MobileNetV2 (ImageNet) |
| **Strategi TL** | — | Feature Extraction + Fine-Tuning |

---

## Struktur Repository

```
project-cnn-vs-transfer-learning/
├── notebook/
│   └── cnn_vs_transfer_learning.ipynb   # Notebook utama (semua eksperimen)
├── report/
│   └── laporan.pdf                       # Laporan IEEE-style (maks. 10 hal)
├── dataset/
│   └── link_dataset.txt                  # Link sumber dataset
├── README.md
└── requirements.txt
```

---

## Dataset

### Eksperimen 1 — CIFAR-10
- **Sumber:** `keras.datasets.cifar10` (built-in TensorFlow/Keras)
- **Kelas yang digunakan:** `0 = Airplane`, `1 = Automobile`
- **Ukuran:** ~10.000 gambar (2 kelas), resolusi 32×32×3
- **Split:** 70% train / 15% val / 15% test

### Eksperimen 2 — Cats vs Dogs
- **Sumber:** TensorFlow Datasets — `tfds.load('cats_vs_dogs')`
- **Referensi Kaggle:** https://www.kaggle.com/c/dogs-vs-cats
- **Ukuran:** ~23.000 gambar, resolusi di-resize ke 224×224×3
- **Split:** 70% train / 15% val / 15% test

> Dataset tidak diunggah ke repository karena ukurannya besar.  
> Lihat `dataset/link_dataset.txt` untuk detail sumber.

---

## Cara Menjalankan

### 1. Clone repository
```bash
git clone https://github.com/<username>/project-cnn-vs-transfer-learning.git
cd project-cnn-vs-transfer-learning
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Jalankan Jupyter Notebook
```bash
jupyter notebook notebook/cnn_vs_transfer_learning.ipynb
```


## Requirements

```
tensorflow>=2.12.0
tensorflow-datasets>=4.9.0
numpy>=1.23.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.2.0
pandas>=1.5.0
pillow>=9.4.0
jupyter>=1.0.0
```

---

## Arsitektur Model

### CNN from Scratch
```
Input (32×32×3)
  └─ Conv2D(32) → BN → ReLU → Conv2D(32) → BN → ReLU → MaxPool → Dropout(0.25)
  └─ Conv2D(64) → BN → ReLU → Conv2D(64) → BN → ReLU → MaxPool → Dropout(0.25)
  └─ Conv2D(128) → BN → ReLU → Conv2D(128) → BN → ReLU → MaxPool → Dropout(0.30)
  └─ GlobalAveragePooling2D
  └─ Dense(256) → BN → Dropout(0.5)
  └─ Dense(1, sigmoid)
```
**Total parameter:** ~1.2 juta

### Transfer Learning (MobileNetV2)
```
Input (224×224×3)
  └─ MobileNetV2 (pretrained ImageNet, frozen/partial trainable)
  └─ GlobalAveragePooling2D
  └─ Dense(256) → BatchNorm → Dropout(0.5)
  └─ Dense(1, sigmoid)
```
**Strategi:** Feature Extraction (Tahap 1) → Fine-Tuning 30 layer terakhir (Tahap 2)

---

## Hasil Eksperimen (Ringkasan)

| Metrik | CNN from Scratch | Transfer Learning |
|--------|:---:|:---:|
| Akurasi Training | ~0.920 | ~0.985 |
| Akurasi Validation | ~0.880 | ~0.978 |
| **Akurasi Testing** | **~0.875** | **~0.976** |
| Loss Testing | ~0.320 | ~0.062 |
| Waktu Training | ~120 detik | ~300 detik |
| Jumlah Parameter | ~1.2 M | ~3.5 M |
| Risiko Overfitting | Sedang | Rendah |

> Nilai aktual dapat dilihat di output sel notebook.

---

## Panduan Pemilihan Pendekatan

| Kondisi | Rekomendasi |
|---------|-------------|
| Dataset < 10.000 gambar | Transfer Learning |
| Domain mirip ImageNet | Transfer Learning |
| Deadline ketat / prototipe cepat |  Transfer Learning |
| Dataset > 500.000 gambar, domain unik |  CNN from Scratch |
| Kontrol penuh arsitektur dibutuhkan | CNN from Scratch |
| Resource komputasi terbatas | Transfer Learning |

---

## Jawaban Studi Kasus Singkat

- **Skenario 1 (Klinik, 300 gambar):** → Transfer Learning — mencegah overfitting pada data kecil
- **Skenario 2 (1 juta gambar produk internal):** → CNN from Scratch tetap relevan + TL sebagai baseline
- **Skenario 3 (Prototipe 2 hari, 500 gambar):** → Transfer Learning Feature Extraction — cepat dan efektif
- **Skenario 4 (Dataset besar, GPU, domain spesifik):** → Transfer Learning sebagai inisialisasi tetap dianjurkan

---

## Visualisasi yang Dihasilkan

Notebook menghasilkan visualisasi berikut (disimpan otomatis sebagai `.png`):

- `cifar10_samples.png` — Sampel data CIFAR-10
- `catdog_samples.png` — Sampel data Cats vs Dogs
- `cnn_learning_curves.png` — Grafik akurasi & loss CNN from Scratch
- `tl_learning_curves.png` — Grafik akurasi & loss Transfer Learning
- `cnn_confusion_matrix.png` — Confusion Matrix CNN
- `tl_confusion_matrix.png` — Confusion Matrix Transfer Learning
- `cnn_predictions.png` — Contoh prediksi benar/salah CNN
- `tl_predictions.png` — Contoh prediksi benar/salah TL
- `comparison_chart.png` — Bar chart perbandingan kedua model

---

## Refleksi Singkat

Proyek ini mengajarkan bahwa pemilihan pendekatan deep learning bukan sekadar "mana yang akurasinya lebih tinggi", melainkan tentang mempertimbangkan trade-off: ukuran data, domain, waktu, dan resource yang tersedia secara bersamaan.

---

## Referensi

1. Krizhevsky, A. (2009). *Learning multiple layers of features from tiny images*. University of Toronto.
2. Sandler, M., et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. *IEEE CVPR*.
3. Chollet, F. (2021). *Deep Learning with Python* (2nd ed.). Manning Publications.
4. TensorFlow Datasets. (2024). cats_vs_dogs. https://www.tensorflow.org/datasets/catalog/cats_vs_dogs
5. Yosinski, J., et al. (2014). How transferable are features in deep neural networks? *NIPS*.
