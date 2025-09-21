# 📊 Analisis LASSO Regression
### **Mengatasi Multikolinearitas dan Feature Selection dalam Python dan R**

![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)
![R](https://img.shields.io/badge/R-4.0+-purple.svg)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)
![RStudio](https://img.shields.io/badge/RStudio-RMarkdown-purple.svg)
![Scikit--Learn](https://img.shields.io/badge/scikit--learn-Regression-red.svg)
![Affiliation](https://img.shields.io/badge/Affiliation-UNTIRTA-orange.svg)

Repositori ini menyajikan alur kerja komprehensif untuk mendemonstrasikan **LASSO Regression (Least Absolute Shrinkage and Selection Operator)** dalam mengatasi masalah **multikolinearitas** dan melakukan **feature selection otomatis**. Proyek ini menampilkan implementasi paralel dalam **Python** dan **R**, dilengkapi dengan perbandingan mendalam terhadap **Ridge Regression** dan **Ordinary Least Squares (OLS)**.

---

## ✨ Fitur Utama

- **Analisis Dwi-Bahasa**: Menampilkan implementasi yang sama (regularisasi L1) dalam dua ekosistem pemrograman terkemuka.
- **Diagnosis Multikolinearitas**: Menganalisis adanya korelasi antar prediktor secara mendalam menggunakan **Variance Inflation Factor (VIF)**.
- **Koefisien Tidak Stabil**: Menunjukkan bagaimana multikolinearitas memengaruhi model OLS, menghasilkan koefisien yang tidak stabil dan tidak masuk akal.
- **Implementasi LASSO & Ridge**: Menerapkan LASSO (penalti L1) dan Ridge (penalti L2) untuk menyusutkan koefisien dan menghasilkan model yang lebih stabil.
- **Feature Selection Otomatis**: Mendemonstrasikan keunggulan LASSO dalam membuat beberapa koefisien menjadi tepat nol, secara otomatis memilih fitur yang paling relevan.
- **Perbandingan Komprehensif**: Menyajikan tabel perbandingan yang jelas antara OLS, Ridge, dan LASSO berdasarkan performa, stabilitas koefisien, dan kemampuan *feature selection*.

---

## 📂 Struktur Proyek

- `LASSO_Regression_Python.ipynb`: Notebook Python untuk analisis LASSO Regression.
- `LASSO_Regression_R.Rmd`: Dokumen R Markdown untuk analisis LASSO Regression.
- `data_simulasi_LASSO.xlsx`: File data simulasi yang digunakan untuk proyek ini.

---

## 🔧 Tumpukan Teknologi (Tech Stack)

- **Bahasa**: `Python 3.7+`, `R 4.0+`
- **Pustaka Python**: `pandas`, `numpy`, `scikit-learn`, `statsmodels`, `tabulate`.
- **Pustaka R**: `readxl`, `car`, `glmnet`, `knitr`.
- **Lingkungan**: `Jupyter Notebook / Lab`, `RStudio`.

---

## 🚀 Cara Memulai

### Prasyarat

- Instalasi Python dan R.
- Pustaka yang diperlukan (akan diinstal secara otomatis oleh skrip).
- Jupyter Notebook/Lab atau RStudio.

### Instalasi & Penggunaan

1. **Unduh Repositori**: *Clone* atau unduh proyek ini ke komputer Anda.
2. **Jalankan Notebook/R Markdown**:
    - Untuk proyek **Python**, jalankan Jupyter Lab/Notebook dan buka file `LASSO_Regression_Python.ipynb`.
    - Untuk proyek **R**, buka RStudio dan buka file `LASSO_Regression_R.Rmd` lalu klik "Knit" atau jalankan *chunk* kode.
3. **Pustaka Otomatis**: Semua skrip telah dirancang untuk secara otomatis menginstal pustaka yang diperlukan jika belum terpasang.

---

## 📊 Ringkasan Hasil Utama

| Kriteria | OLS | Ridge | LASSO |
|---|---|---|---|
| **Peralihan Multikolinearitas** | Buruk | Baik | Baik |
| **Feature Selection** | Tidak | Tidak | **Ya** |
| **Koefisien** | Tidak Stabil | Stabil | Stabil & Parsimonious |
| **Performance (R²)** | Bervariasi | Tinggi & Stabil | Tinggi & Stabil |

---

## ⚖️ Lisensi & Ketentuan Penggunaan

- **Hak Cipta**: © 2025 Ferdian Bangkit Wijaya - Seluruh Hak Dilindungi.
- **Penggunaan Akademik**: Diizinkan secara bebas untuk keperluan penelitian dan pendidikan non-komersial dengan atribusi.
- **Penggunaan Komersial**: Memerlukan izin tertulis dari pengembang.

---

## 👨‍💻 Author

- **Ferdian Bangkit Wijaya**
- Universitas Sultan Ageng Tirtayasa (UNTIRTA)
- Banten, Indonesia 🇮🇩

---

> Proyek ini berfungsi sebagai panduan praktis untuk pra-pemrosesan data, menunjukkan bagaimana pendekatan yang terstruktur dan penggunaan bahasa pemrograman yang fleksibel dapat menghasilkan dataset yang bersih dan siap untuk pemodelan machine learning.
