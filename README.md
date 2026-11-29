# 🐋 Klasifikasi Suara Mamalia Laut Menggunakan K-Nearest Neighbors

## 📌 Deskripsi Proyek

Proyek ini bertujuan untuk melakukan analisis dan klasifikasi suara mamalia laut berdasarkan karakteristik sinyal audio menggunakan pendekatan **Digital Signal Processing (DSP)** dan algoritma Machine Learning.

Spesies yang dianalisis dalam proyek ini meliputi:

1. Atlantic Spotted Dolphin
2. Killer Whale (Orca)
3. Sperm Whale

Data audio diproses untuk mendapatkan berbagai karakteristik frekuensi dan energi suara. Fitur-fitur tersebut kemudian digunakan sebagai input untuk membangun model klasifikasi menggunakan algoritma **K-Nearest Neighbors (KNN)**.

Proyek ini juga melakukan visualisasi sinyal audio untuk membantu memahami perbedaan karakteristik suara dari setiap spesies.

## 🎯 Tujuan Proyek

- Menganalisis karakteristik sinyal suara mamalia laut.
- Memvisualisasikan sinyal audio melalui waveform, FFT, dan spectrogram.
- Mengekstraksi fitur-fitur penting dari sinyal audio.
- Membandingkan karakteristik suara dari tiga spesies mamalia laut.
- Membangun model klasifikasi menggunakan algoritma KNN.
- Mengevaluasi performa model berdasarkan accuracy, precision, recall, F1-score, dan confusion matrix.

## 📂 Dataset

Dataset terdiri dari tiga kategori spesies dengan masing-masing 10 file audio berformat `.wav`.

| Spesies | Jumlah Audio |
|---|---:|
| Atlantic Spotted Dolphin | 10 |
| Killer Whale | 10 |
| Sperm Whale | 10 |
| **Total** | **30** |

Struktur dataset:

```text
Dataset/
├── atlantic_spotted_dolphin/
│   ├── dolphin_1.wav
│   ├── dolphin_2.wav
│   └── ...
│
├── killer_whale/
│   ├── killerwhale_1.wav
│   ├── killerwhale_2.wav
│   └── ...
│
└── sperm_whale/
    ├── spermwhale_1.wav
    ├── spermwhale_2.wav
    └── ...
```

## 🛠️ Teknologi dan Library

Proyek ini menggunakan Python dengan beberapa library berikut:

| Library | Fungsi |
|---|---|
| NumPy | Operasi numerik dan pengolahan array |
| Pandas | Pengolahan dan penyimpanan data fitur |
| Librosa | Analisis dan ekstraksi fitur audio |
| Matplotlib | Visualisasi sinyal audio |
| IPython | Pemutaran audio |
| Scikit-learn | Normalisasi, klasifikasi, dan evaluasi model |

## ⚙️ Metodologi

Proses pengerjaan proyek dibagi menjadi beberapa tahapan.

### 1. Audio Loading

File audio dibaca menggunakan library Librosa dengan mempertahankan sample rate asli (`sr=None`).

```python
y, sr = librosa.load(file_path, sr=None)
```

### 2. Visualisasi Sinyal Audio

Setiap file audio dianalisis menggunakan tiga jenis visualisasi:

- **Waveform:** Menampilkan perubahan amplitudo sinyal terhadap waktu.
- **Fast Fourier Transform (FFT):** Menampilkan representasi sinyal dalam domain frekuensi.
- **Spectrogram:** Menampilkan distribusi energi frekuensi terhadap waktu.

Visualisasi ini digunakan untuk mengamati karakteristik sinyal suara masing-masing spesies.

### 3. Feature Extraction

Pada tahap ini dilakukan ekstraksi tujuh fitur audio:

| Fitur | Deskripsi |
|---|---|
| Dominant Frequency | Frekuensi dengan magnitudo tertinggi |
| Mean Frequency | Rata-rata frekuensi berbobot magnitudo |
| Energy | Total energi sinyal audio |
| Spectral Centroid | Titik pusat massa spektrum frekuensi |
| Spectral Bandwidth | Ukuran penyebaran spektrum frekuensi |
| Zero Crossing Rate (ZCR) | Tingkat perubahan tanda sinyal |
| MFCC Mean | Rata-rata koefisien MFCC |

Seluruh fitur disimpan dalam DataFrame menggunakan Pandas.

### 4. Data Checking

Dilakukan pemeriksaan data duplikat berdasarkan tujuh fitur hasil ekstraksi.

**Hasil:** Tidak ditemukan data duplikat berdasarkan kombinasi fitur yang diperiksa pada 30 sampel audio.

### 5. Data Preparation

Data dibagi menjadi data training dan testing menggunakan `train_test_split`.

Konfigurasi:

- Training data: 70%
- Testing data: 30%
- Random state: 42
- Stratified splitting: Aktif

Selanjutnya dilakukan normalisasi menggunakan `StandardScaler` agar setiap fitur memiliki skala yang sebanding.

### 6. Model Classification

Algoritma yang digunakan adalah **K-Nearest Neighbors (KNN)**.

Konfigurasi model:

| Parameter | Nilai |
|---|---|
| Algorithm | KNN |
| Number of Neighbors | 3 |
| Weights | Distance |
| Distance Metric | Euclidean |

Model dilatih menggunakan tujuh fitur audio yang telah dinormalisasi.

## 📊 Hasil Analisis Karakteristik Suara

Berdasarkan hasil ekstraksi fitur, diperoleh rata-rata karakteristik suara untuk setiap spesies sebagai berikut.

| Parameter | Atlantic Spotted Dolphin | Killer Whale | Sperm Whale |
|---|---:|---:|---:|
| Dominant Frequency (Hz) | 38.86 | 2329.05 | 159.60 |
| Mean Frequency (Hz) | 7462.68 | 3954.46 | 6039.16 |
| Energy | 828.53 | 59.42 | 2000.20 |
| Spectral Centroid | 6812.81 | 4193.71 | 5810.87 |
| Spectral Bandwidth | 6021.10 | 3388.02 | 6590.39 |
| ZCR | 0.1221 | 0.1670 | 0.0782 |
| MFCC Mean | -3.59 | -12.55 | -4.86 |

### Interpretasi Hasil

**1. Atlantic Spotted Dolphin**

- Memiliki rata-rata mean frequency sebesar 7462.68 Hz, tertinggi di antara ketiga spesies.
- Memiliki spectral centroid sebesar 6812.81.
- Nilai ZCR sebesar 0.1221 menunjukkan karakteristik perubahan tanda sinyal yang berbeda dari spesies lainnya.

Hasil ini menunjukkan bahwa sampel suara Atlantic Spotted Dolphin memiliki karakteristik spektrum dengan rata-rata frekuensi yang relatif tinggi.

**2. Killer Whale (Orca)**

- Memiliki rata-rata dominant frequency sebesar 2329.05 Hz, tertinggi di antara ketiga spesies.
- Memiliki energy sebesar 59.42, paling rendah dibandingkan spesies lainnya.
- Memiliki ZCR sebesar 0.1670, tertinggi di antara ketiga spesies.
- Memiliki MFCC mean sebesar -12.55.

Karakteristik ini menunjukkan bahwa suara Killer Whale pada dataset memiliki pola distribusi frekuensi dan energi yang berbeda dari dua spesies lainnya.

**3. Sperm Whale**

- Memiliki rata-rata energy sebesar 2000.20, tertinggi di antara ketiga spesies.
- Memiliki spectral bandwidth sebesar 6590.39, tertinggi di antara ketiga spesies.
- Memiliki ZCR sebesar 0.0782, paling rendah di antara ketiga spesies.

Hasil ini menunjukkan bahwa sampel suara Sperm Whale memiliki energi sinyal yang relatif tinggi dan penyebaran spektrum yang lebih luas.

### Kesimpulan Analisis Fitur

Berdasarkan hasil ekstraksi, ketiga spesies memiliki karakteristik audio yang berbeda.

Perbedaan tersebut dapat diamati melalui dominant frequency, mean frequency, energy, spectral centroid, spectral bandwidth, ZCR, dan MFCC mean.

Fitur-fitur tersebut kemudian dimanfaatkan sebagai dasar proses klasifikasi menggunakan KNN.

## 🤖 Hasil Klasifikasi Menggunakan KNN

Setelah model dilatih menggunakan data training, dilakukan pengujian terhadap 9 sampel data testing.

<details>
<summary>Evaluation Results</summary>

**Accuracy: 88.89%**

Confusion Matrix:

```text
[[2 0 1]
 [0 3 0]
 [0 0 3]]
```

Urutan label:

```text
0 = atlantic_spotted_dolphin
1 = killer_whale
2 = sperm_whale
```

Classification Report:

| Species | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Atlantic Spotted Dolphin | 1.00 | 0.67 | 0.80 | 3 |
| Killer Whale | 1.00 | 1.00 | 1.00 | 3 |
| Sperm Whale | 0.75 | 1.00 | 0.86 | 3 |
| **Macro Average** | **0.92** | **0.89** | **0.89** | **9** |
| **Weighted Average** | **0.92** | **0.89** | **0.89** | **9** |

</details>

### Interpretasi Hasil Evaluasi

**Accuracy = 88.89%**

Model berhasil mengklasifikasikan 8 dari 9 data testing dengan benar.

Berdasarkan classification report:

- **Atlantic Spotted Dolphin:** Precision 100%, tetapi recall 67%. Terdapat satu sampel yang salah diklasifikasikan sebagai Sperm Whale.
- **Killer Whale:** Memperoleh precision, recall, dan F1-score sebesar 100%. Seluruh sampel pengujian berhasil diklasifikasikan dengan benar.
- **Sperm Whale:** Memiliki recall 100%, tetapi precision 75%. Hal ini disebabkan terdapat satu sampel dari Atlantic Spotted Dolphin yang diprediksi sebagai Sperm Whale.

### Analisis Confusion Matrix

Berdasarkan confusion matrix:

1. Atlantic Spotted Dolphin: 2 sampel berhasil diklasifikasikan dengan benar dan 1 sampel salah klasifikasi.
2. Killer Whale: Seluruh 3 sampel berhasil diklasifikasikan dengan benar.
3. Sperm Whale: Seluruh 3 sampel berhasil diklasifikasikan dengan benar.

Kesalahan klasifikasi terjadi antara Atlantic Spotted Dolphin dan Sperm Whale.

Hal ini menunjukkan bahwa terdapat kemungkinan kemiripan karakteristik fitur audio pada beberapa sampel dari kedua spesies tersebut.

## 📈 Kesimpulan Proyek

Berdasarkan seluruh proses analisis dan klasifikasi yang telah dilakukan, dapat disimpulkan bahwa:

1. Sinyal audio dari Atlantic Spotted Dolphin, Killer Whale, dan Sperm Whale memiliki karakteristik yang berbeda berdasarkan fitur-fitur digital signal processing.
2. Ekstraksi tujuh fitur audio berhasil menghasilkan dataset numerik yang dapat digunakan sebagai input model Machine Learning.
3. Algoritma K-Nearest Neighbors dengan konfigurasi 3 neighbors, distance weighting, dan Euclidean distance berhasil mencapai akurasi sebesar **88.89%**.
4. Killer Whale memperoleh hasil klasifikasi terbaik pada data testing dengan precision, recall, dan F1-score sebesar 100%.
5. Kesalahan klasifikasi terjadi pada satu sampel Atlantic Spotted Dolphin yang diprediksi sebagai Sperm Whale.

Secara keseluruhan, pendekatan Digital Signal Processing yang dikombinasikan dengan algoritma KNN dapat digunakan untuk melakukan klasifikasi suara mamalia laut berdasarkan karakteristik sinyal audio.

## ⚠️ Keterbatasan dan Pengembangan

Meskipun memperoleh akurasi 88.89%, terdapat beberapa keterbatasan yang perlu diperhatikan:

- Dataset hanya terdiri dari 30 sampel audio.
- Data testing hanya berjumlah 9 sampel sehingga hasil evaluasi belum cukup untuk menunjukkan kemampuan generalisasi model secara luas.
- Model masih berpotensi mengalami kesalahan klasifikasi pada spesies dengan karakteristik fitur yang berdekatan.
- Evaluasi masih menggunakan satu pembagian training dan testing.

Pengembangan selanjutnya dapat dilakukan dengan:

- Menambah jumlah dan variasi dataset audio.
- Menggunakan K-Fold Cross Validation.
- Melakukan hyperparameter tuning terhadap nilai K.
- Membandingkan performa KNN dengan algoritma lain seperti SVM, Random Forest, atau Decision Tree.
- Melakukan analisis kontribusi masing-masing fitur terhadap hasil klasifikasi.

## 🚀 Cara Menjalankan Program

### 1. Clone Repository

```bash
git clone https://github.com/username/nama-repository.git
```

### 2. Masuk ke Folder Project

```bash
cd nama-repository
```

### 3. Install Dependencies

```bash
pip install numpy pandas librosa matplotlib scikit-learn ipython jupyter
```

### 4. Siapkan Dataset

Pastikan dataset audio sudah disusun berdasarkan folder spesies seperti struktur dataset di atas.

Sesuaikan variabel `dataset_path` pada notebook dengan lokasi dataset di komputer masing-masing.

### 5. Jalankan Notebook

```bash
jupyter notebook MainProgram.ipynb
```

Jalankan seluruh cell notebook secara berurutan untuk melakukan analisis audio, ekstraksi fitur, dan klasifikasi menggunakan KNN.

## 📁 Struktur Repository

```text
Repository/
│
├── Dataset/
│   ├── atlantic_spotted_dolphin/
│   ├── killer_whale/
│   └── sperm_whale/
│
├── MainProgram.ipynb
│
└── README.md
```

## 👨‍💻 Author

**Nama:** [Nama Kamu]

**Project:** Analisis dan Klasifikasi Suara Mamalia Laut Menggunakan Digital Signal Processing dan K-Nearest Neighbors (KNN).

**Programming Language:** Python

---

⭐ Jika proyek ini bermanfaat, jangan lupa memberikan star pada repository ini!
