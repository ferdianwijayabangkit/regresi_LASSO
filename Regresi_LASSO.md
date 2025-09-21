Analisis LASSO Regression untuk Mengatasi Multikolinearitas dan Feature
Selection
================
Ferdian Bangkit Wijaya
21 September 2025

- [Latar Belakang](#latar-belakang)
  - [1. Memuat Data](#1-memuat-data)
  - [2. Diagnosis Multikolinearitas](#2-diagnosis-multikolinearitas)
  - [3. Analisis OLS (Model Baseline)](#3-analisis-ols-model-baseline)
  - [4. Analisis LASSO Regression](#4-analisis-lasso-regression)
    - [4.1. Persiapan Data:
      Standardisasi](#41-persiapan-data-standardisasi)
    - [4.2. Mencari Alpha (λ) Optimal dengan
      Cross-Validation](#42-mencari-alpha-λ-optimal-dengan-cross-validation)
    - [4.3. Melatih Model LASSO Final](#43-melatih-model-lasso-final)
  - [5. Analisis Ridge Regression (untuk
    Perbandingan)](#5-analisis-ridge-regression-untuk-perbandingan)
    - [5.1. Ridge Regression
      Implementation](#51-ridge-regression-implementation)
  - [6. Perbandingan Komprehensif: OLS vs Ridge vs
    LASSO](#6-perbandingan-komprehensif-ols-vs-ridge-vs-lasso)
  - [7. Kesimpulan dan Rekomendasi](#7-kesimpulan-dan-rekomendasi)
    - [7.1. Kesimpulan Utama](#71-kesimpulan-utama)
    - [7.2. Kapan Menggunakan Setiap
      Metode](#72-kapan-menggunakan-setiap-metode)
    - [7.3. Rekomendasi Praktis](#73-rekomendasi-praktis)

# Latar Belakang

Laporan ini mendemonstrasikan alur kerja untuk mengatasi masalah
**multikolinearitas** dalam model regresi linier menggunakan **LASSO
Regression (Least Absolute Shrinkage and Selection Operator)**. Berbeda
dengan Ridge Regression yang telah dibahas sebelumnya, LASSO tidak hanya
mengatasi multikolinearitas tetapi juga melakukan **automatic feature
selection** dengan membuat beberapa koefisien menjadi tepat nol.

**Perbedaan Utama LASSO vs Ridge:** - **LASSO**: Menggunakan penalti L1
(\|β\|) yang dapat membuat koefisien = 0 → **Feature Selection** -
**Ridge**: Menggunakan penalti L2 (β²) yang hanya menyusutkan koefisien
mendekati 0 → **Shrinkage Only**

Studi kasus ini akan melalui langkah-langkah berikut: 1. Memuat data
simulasi mahasiswa untuk analisis LASSO. 2. Mendiagnosis adanya
multikolinearitas parah menggunakan *Variance Inflation Factor* (VIF).
3. Menjalankan model OLS (Ordinary Least Squares) sebagai *baseline*. 4.
Menerapkan LASSO Regression untuk feature selection dan shrinkage. 5.
Menerapkan Ridge Regression untuk perbandingan dengan metode sebelumnya.
6. Membandingkan hasil dari ketiga model: OLS, Ridge, dan LASSO.

## 1. Memuat Data

Data yang digunakan adalah data simulasi yang berisi Indeks Prestasi
Kumulatif (IPK) mahasiswa beserta beberapa variabel prediktor. Data ini
dimuat dari file Excel yang dirancang khusus untuk mendemonstrasikan
kemampuan feature selection LASSO.

``` r
# Path ke file Excel untuk analisis LASSO
file_path <- "C:/Users/user/OneDrive - untirta.ac.id/UNTIRTA/Bahan Ajar/Supervised Learning/Github Supervised Learning/data_simulasi_LASSO.xlsx"

# Membaca data dari file Excel ke dalam dataframe
tryCatch({
  data_mhs <- read_excel(file_path)
  print("--- Data LASSO Berhasil Dimuat dari Excel ---")
  kable(head(data_mhs), caption = "Pratinjau 6 Baris Pertama Data Mahasiswa")
  
  # Informasi tambahan tentang data
  cat("\nDimensi data:", dim(data_mhs), "\n")
  cat("Kolom:", names(data_mhs), "\n")
}, error = function(e) {
  stop("GAGAL MEMBACA FILE. Pastikan path dan nama file sudah benar. Error: ", e$message)
})
```

    ## [1] "--- Data LASSO Berhasil Dimuat dari Excel ---"
    ## 
    ## Dimensi data: 30 4 
    ## Kolom: IPK jam_belajar kehadiran_persen skor_tryout

## 2. Diagnosis Multikolinearitas

Sebelum membangun model, kita perlu membuktikan adanya
multikolinearitas. Kita akan menggunakan VIF sebagai alat diagnosis,
sama seperti pada analisis Ridge Regression sebelumnya. Nilai VIF di
atas 10 umumnya dianggap sebagai indikasi multikolinearitas yang serius.

**Mengapa diagnosis penting untuk LASSO:** - LASSO akan secara otomatis
melakukan feature selection - Variabel dengan multikolinearitas tinggi
mungkin akan di-eliminate - Kita perlu memahami struktur korelasi
sebelum menerapkan LASSO

``` r
# Membuat model OLS pada data asli untuk menghitung VIF
model_ols_raw <- lm(IPK ~ jam_belajar + kehadiran_persen + skor_tryout, data = data_mhs)
vif_values <- vif(model_ols_raw)

print("--- Hasil Uji VIF untuk Multikolinearitas ---")
```

    ## [1] "--- Hasil Uji VIF untuk Multikolinearitas ---"

``` r
print(vif_values)
```

    ##      jam_belajar kehadiran_persen      skor_tryout 
    ##       439.585150         1.025953       439.276530

``` r
# Analisis hasil VIF
if (any(vif_values > 10)) {
  print("🚨 MULTIKOLINEARITAS TERDETEKSI!")
  print("KESIMPULAN: Ada multikolinearitas parah. LASSO akan berguna untuk feature selection.")
  high_vif_vars <- names(vif_values[vif_values > 10])
  print(paste("Variabel dengan VIF > 10:", paste(high_vif_vars, collapse = ", ")))
} else {
  print("✅ Tidak ada multikolinearitas yang serius (semua VIF < 10)")
}
```

    ## [1] "🚨 MULTIKOLINEARITAS TERDETEKSI!"
    ## [1] "KESIMPULAN: Ada multikolinearitas parah. LASSO akan berguna untuk feature selection."
    ## [1] "Variabel dengan VIF > 10: jam_belajar, skor_tryout"

``` r
# Matriks korelasi untuk memahami hubungan antar variabel
cat("\n--- Matriks Korelasi Antar Prediktor ---\n")
```

    ## 
    ## --- Matriks Korelasi Antar Prediktor ---

``` r
cor_matrix <- cor(data_mhs[, c("jam_belajar", "kehadiran_persen", "skor_tryout")])
kable(cor_matrix, caption = "Matriks Korelasi Antar Variabel Prediktor", digits = 3)
```

|                  | jam_belajar | kehadiran_persen | skor_tryout |
|:-----------------|------------:|-----------------:|------------:|
| jam_belajar      |       1.000 |           -0.153 |       0.999 |
| kehadiran_persen |      -0.153 |            1.000 |      -0.151 |
| skor_tryout      |       0.999 |           -0.151 |       1.000 |

Matriks Korelasi Antar Variabel Prediktor

## 3. Analisis OLS (Model Baseline)

Selanjutnya, kita akan memeriksa hasil model OLS standar pada data asli.
Ini akan menjadi model dasar (*baseline*) kita untuk perbandingan dengan
LASSO dan Ridge Regression.

**Yang perlu diperhatikan dari hasil OLS dengan multikolinearitas:** -
Koefisien yang tidak masuk akal (misalnya bertanda negatif padahal
secara logika harusnya positif) - *Standard error* yang sangat besar -
*P-value* yang tinggi (tidak signifikan) meskipun variabel secara logika
penting

``` r
print("--- Hasil Model OLS pada Data Asli ---")
```

    ## [1] "--- Hasil Model OLS pada Data Asli ---"

``` r
summary_ols <- summary(model_ols_raw)
print(summary_ols)
```

    ## 
    ## Call:
    ## lm(formula = IPK ~ jam_belajar + kehadiran_persen + skor_tryout, 
    ##     data = data_mhs)
    ## 
    ## Residuals:
    ##       Min        1Q    Median        3Q       Max 
    ## -0.245627 -0.037711 -0.002934  0.058949  0.176960 
    ## 
    ## Coefficients:
    ##                   Estimate Std. Error t value Pr(>|t|)    
    ## (Intercept)       1.779642   0.198864   8.949 2.03e-09 ***
    ## jam_belajar       0.154053   0.077982   1.976 0.058915 .  
    ## kehadiran_persen  0.008387   0.001893   4.431 0.000151 ***
    ## skor_tryout      -0.021153   0.019532  -1.083 0.288751    
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
    ## 
    ## Residual standard error: 0.08754 on 26 degrees of freedom
    ## Multiple R-squared:  0.9302, Adjusted R-squared:  0.9222 
    ## F-statistic: 115.5 on 3 and 26 DF,  p-value: 3.765e-15

``` r
# Analisis koefisien
coefficients <- coef(model_ols_raw)
cat("\n📊 RINGKASAN KOEFISIEN:\n")
```

    ## 
    ## 📊 RINGKASAN KOEFISIEN:

``` r
for (i in 1:length(coefficients)) {
  coef_name <- names(coefficients)[i]
  coef_value <- coefficients[i]
  cat(sprintf("   %s: %.4f\n", coef_name, coef_value))
}
```

    ##    (Intercept): 1.7796
    ##    jam_belajar: 0.1541
    ##    kehadiran_persen: 0.0084
    ##    skor_tryout: -0.0212

``` r
# Identifikasi masalah
cat("\n🚨 MASALAH YANG TERIDENTIFIKASI:\n")
```

    ## 
    ## 🚨 MASALAH YANG TERIDENTIFIKASI:

``` r
if (coefficients["skor_tryout"] < 0) {
  cat("   • Koefisien 'skor_tryout' negatif (tidak logis)\n")
  cat("     Secara logika, skor tryout tinggi seharusnya meningkatkan IPK\n")
}
```

    ##    • Koefisien 'skor_tryout' negatif (tidak logis)
    ##      Secara logika, skor tryout tinggi seharusnya meningkatkan IPK

``` r
# Simpan untuk perbandingan nanti
ols_r_squared <- summary_ols$r.squared
cat(sprintf("\nR-squared OLS: %.4f\n", ols_r_squared))
```

    ## 
    ## R-squared OLS: 0.9302

## 4. Analisis LASSO Regression

LASSO (Least Absolute Shrinkage and Selection Operator) adalah teknik
regularisasi yang menambahkan penalti L1 pada fungsi cost. **Keunggulan
utama LASSO** adalah kemampuannya melakukan **automatic feature
selection** dengan membuat beberapa koefisien menjadi tepat nol.

**Perbedaan Key antara LASSO dan Ridge:** - **LASSO (L1 penalty)**:
`Σ|βᵢ|` → Menghasilkan sparse solution (beberapa β = 0) - **Ridge (L2
penalty)**: `Σβᵢ²` → Menyusutkan semua β mendekati 0, tapi tidak tepat 0

### 4.1. Persiapan Data: Standardisasi

Standardisasi adalah langkah **wajib** dalam LASSO karena penalti L1
sangat sensitif terhadap skala variabel.

``` r
# Langkah 4.1: Pisahkan matriks prediktor (X) dan vektor respons (y)
x_matrix_raw <- model.matrix(IPK ~ ., data = data_mhs)[, -1]
y_vector <- data_mhs$IPK

# Langkah 4.2: Lakukan Standarisasi pada Prediktor (Langkah Wajib!)
x_matrix_scaled <- scale(x_matrix_raw)

cat("📊 STATISTIK DESKRIPTIF SETELAH STANDARDISASI:\n")
```

    ## 📊 STATISTIK DESKRIPTIF SETELAH STANDARDISASI:

``` r
kable(round(apply(x_matrix_scaled, 2, function(x) c(mean = mean(x), sd = sd(x))), 4), 
      caption = "Mean dan Standard Deviation Setelah Standardisasi")
```

|      | jam_belajar | kehadiran_persen | skor_tryout |
|:-----|------------:|-----------------:|------------:|
| mean |           0 |                0 |           0 |
| sd   |           1 |                1 |           1 |

Mean dan Standard Deviation Setelah Standardisasi

``` r
cat("\n✅ KONFIRMASI STANDARDISASI:\n")
```

    ## 
    ## ✅ KONFIRMASI STANDARDISASI:

``` r
cat("   • Mean semua variabel ≈ 0:", all(abs(colMeans(x_matrix_scaled)) < 1e-10), "\n")
```

    ##    • Mean semua variabel ≈ 0: TRUE

``` r
cat("   • Std semua variabel ≈ 1:", all(abs(apply(x_matrix_scaled, 2, sd) - 1) < 1e-10), "\n")
```

    ##    • Std semua variabel ≈ 1: TRUE

``` r
cat("   • Data siap untuk LASSO Regression!\n")
```

    ##    • Data siap untuk LASSO Regression!

### 4.2. Mencari Alpha (λ) Optimal dengan Cross-Validation

Parameter α (alpha) mengontrol kekuatan penalti dalam LASSO
Regression: - **α = 0**: Sama dengan OLS biasa (tidak ada penalti) - **α
sangat kecil**: Penalti minimal, mendekati OLS  
- **α sedang**: Beberapa variabel ter-eliminate (feature selection) -
**α sangat besar**: Penalti maksimal, hampir semua koefisien = 0

**Perbedaan dengan Ridge:** - LASSO dapat menghasilkan **exact zero
coefficients** → Automatic feature selection - Ridge hanya **shrinks
towards zero** → Semua variabel tetap ada

``` r
# Langkah 4.2: Temukan lambda terbaik untuk LASSO menggunakan cross-validation
set.seed(123)
cv_fit_lasso <- cv.glmnet(x_matrix_scaled, y_vector, alpha = 1) # alpha = 1 untuk LASSO
best_lambda_lasso <- cv_fit_lasso$lambda.min

cat("🔍 MENCARI ALPHA OPTIMAL UNTUK LASSO\n")
```

    ## 🔍 MENCARI ALPHA OPTIMAL UNTUK LASSO

``` r
cat("   • Range alpha ditest:", round(range(cv_fit_lasso$lambda), 8), "\n")
```

    ##    • Range alpha ditest: 0.00130894 0.2886375

``` r
cat("   • Alpha optimal:", round(best_lambda_lasso, 8), "\n")
```

    ##    • Alpha optimal: 0.00143656

``` r
# Plot cross-validation jika memungkinkan
plot(cv_fit_lasso, main = "LASSO Cross-Validation untuk Pemilihan Lambda")
```

![](Regresi_LASSO_files/figure-gfm/find-lambda-lasso-1.png)<!-- -->

### 4.3. Melatih Model LASSO Final

``` r
# Langkah 4.3: Latih model LASSO final dengan lambda terbaik
model_lasso <- glmnet(x_matrix_scaled, y_vector, alpha = 1, lambda = best_lambda_lasso)
lasso_coeffs <- as.vector(coef(model_lasso))
lasso_coeff_names <- rownames(coef(model_lasso))

# Hitung R-squared untuk LASSO
lasso_predictions <- predict(model_lasso, newx = x_matrix_scaled)
lasso_r_squared <- 1 - sum((y_vector - lasso_predictions)^2) / sum((y_vector - mean(y_vector))^2)

cat("✅ HASIL FINAL LASSO REGRESSION:\n")
```

    ## ✅ HASIL FINAL LASSO REGRESSION:

``` r
cat("   • Alpha optimal:", round(best_lambda_lasso, 8), "\n")
```

    ##    • Alpha optimal: 0.00143656

``` r
cat("   • R-squared score:", round(lasso_r_squared, 4), "\n")
```

    ##    • R-squared score: 0.927

``` r
cat("\n📊 KOEFISIEN MODEL LASSO FINAL:\n")
```

    ## 
    ## 📊 KOEFISIEN MODEL LASSO FINAL:

``` r
for (i in 1:length(lasso_coeffs)) {
  coef_name <- lasso_coeff_names[i]
  coef_value <- lasso_coeffs[i]
  status <- ifelse(abs(coef_value) > 1e-10, "✅ DIPILIH", "❌ DIELIMINASI")
  cat(sprintf("   • %s: %.6f (%s)\n", coef_name, coef_value, status))
}
```

    ##    • (Intercept): 3.310946 (✅ DIPILIH)
    ##    • jam_belajar: 0.302884 (✅ DIPILIH)
    ##    • kehadiran_persen: 0.070442 (✅ DIPILIH)
    ##    • skor_tryout: 0.000000 (❌ DIELIMINASI)

``` r
# Analisis Feature Selection
selected_features <- lasso_coeff_names[abs(lasso_coeffs) > 1e-10 & lasso_coeff_names != "(Intercept)"]
eliminated_features <- lasso_coeff_names[abs(lasso_coeffs) <= 1e-10 & lasso_coeff_names != "(Intercept)"]

cat("\n📊 RINGKASAN FEATURE SELECTION:\n")
```

    ## 
    ## 📊 RINGKASAN FEATURE SELECTION:

``` r
cat("   • Total variabel awal:", length(lasso_coeff_names) - 1, "\n")
```

    ##    • Total variabel awal: 3

``` r
cat("   • Variabel terpilih:", length(selected_features), "\n")
```

    ##    • Variabel terpilih: 2

``` r
cat("   • Variabel dieliminasi:", length(eliminated_features), "\n")
```

    ##    • Variabel dieliminasi: 1

``` r
if (length(selected_features) > 0) {
  cat("   • Variabel terpilih:", paste(selected_features, collapse = ", "), "\n")
}
```

    ##    • Variabel terpilih: jam_belajar, kehadiran_persen

``` r
if (length(eliminated_features) > 0) {
  cat("   • Variabel dieliminasi:", paste(eliminated_features, collapse = ", "), "\n")
}
```

    ##    • Variabel dieliminasi: skor_tryout

## 5. Analisis Ridge Regression (untuk Perbandingan)

Untuk memberikan perbandingan yang komprehensif dengan metode
sebelumnya, kita juga akan menerapkan **Ridge Regression** pada data
yang sama. Ini akan membantu kita memahami perbedaan antara penalti L1
(LASSO) dan L2 (Ridge).

### 5.1. Ridge Regression Implementation

``` r
# Implementasi Ridge untuk perbandingan (menggunakan metode dari analisis sebelumnya)
set.seed(123)
cv_fit_ridge <- cv.glmnet(x_matrix_scaled, y_vector, alpha = 0) # alpha = 0 untuk Ridge
best_lambda_ridge <- cv_fit_ridge$lambda.min

# Latih model Ridge
model_ridge <- glmnet(x_matrix_scaled, y_vector, alpha = 0, lambda = best_lambda_ridge)
ridge_coeffs <- as.vector(coef(model_ridge))

# Hitung R-squared untuk Ridge
ridge_predictions <- predict(model_ridge, newx = x_matrix_scaled)
ridge_r_squared <- 1 - sum((y_vector - ridge_predictions)^2) / sum((y_vector - mean(y_vector))^2)

cat("🔍 HASIL RIDGE REGRESSION:\n")
```

    ## 🔍 HASIL RIDGE REGRESSION:

``` r
cat("   • Alpha optimal:", round(best_lambda_ridge, 8), "\n")
```

    ##    • Alpha optimal: 0.02886375

``` r
cat("   • R-squared score:", round(ridge_r_squared, 4), "\n")
```

    ##    • R-squared score: 0.9216

``` r
cat("\n📊 ANALISIS KOEFISIEN RIDGE:\n")
```

    ## 
    ## 📊 ANALISIS KOEFISIEN RIDGE:

``` r
for (i in 1:length(ridge_coeffs)) {
  coef_name <- lasso_coeff_names[i]  # Same names as LASSO
  coef_value <- ridge_coeffs[i]
  cat(sprintf("   • %s: %.6f\n", coef_name, coef_value))
}
```

    ##    • (Intercept): 3.310946
    ##    • jam_belajar: 0.151192
    ##    • kehadiran_persen: 0.063567
    ##    • skor_tryout: 0.138178

## 6. Perbandingan Komprehensif: OLS vs Ridge vs LASSO

Langkah terakhir adalah membandingkan koefisien dan performance dari
ketiga model untuk memahami kelebihan masing-masing metode.

``` r
# Langkah 6a: Latih OLS pada data yang SUDAH DISTANDARISASI untuk perbandingan yang adil
model_ols_scaled <- lm(y_vector ~ x_matrix_scaled)
ols_scaled_coeffs <- coef(model_ols_scaled)

# Hitung R-squared untuk OLS scaled
ols_scaled_r_squared <- summary(model_ols_scaled)$r.squared

# Langkah 6b: Buat tabel perbandingan yang komprehensif
perbandingan_final <- data.frame(
  Variabel = lasso_coeff_names,
  OLS_Scaled = ols_scaled_coeffs,
  Ridge = ridge_coeffs,
  LASSO = lasso_coeffs,
  LASSO_Status = ifelse(abs(lasso_coeffs) > 1e-10, "✅", "❌")
)
rownames(perbandingan_final) <- NULL

kable(perbandingan_final, caption = "Perbandingan Koefisien: OLS vs Ridge vs LASSO", digits = 6)
```

| Variabel         | OLS_Scaled |    Ridge |    LASSO | LASSO_Status |
|:-----------------|-----------:|---------:|---------:|:-------------|
| (Intercept)      |   3.310946 | 3.310946 | 3.310946 | ✅           |
| jam_belajar      |   0.673280 | 0.151192 | 0.302884 | ✅           |
| kehadiran_persen |   0.072955 | 0.063567 | 0.070442 | ✅           |
| skor_tryout      |  -0.368972 | 0.138178 | 0.000000 | ❌           |

Perbandingan Koefisien: OLS vs Ridge vs LASSO

``` r
# Performance comparison
cat("\n📊 PERBANDINGAN PERFORMANCE:\n")
```

    ## 
    ## 📊 PERBANDINGAN PERFORMANCE:

``` r
performance_comparison <- data.frame(
  Model = c("OLS", "Ridge", "LASSO"),
  R_Squared = c(ols_r_squared, ridge_r_squared, lasso_r_squared),
  Alpha = c("N/A", round(best_lambda_ridge, 6), round(best_lambda_lasso, 6)),
  Features_Used = c(length(lasso_coeff_names) - 1, length(lasso_coeff_names) - 1, length(selected_features))
)

kable(performance_comparison, caption = "Perbandingan Performance Model", digits = 6)
```

| Model | R_Squared | Alpha    | Features_Used |
|:------|----------:|:---------|--------------:|
| OLS   |  0.930217 | N/A      |             3 |
| Ridge |  0.921572 | 0.028864 |             3 |
| LASSO |  0.927018 | 0.001437 |             2 |

Perbandingan Performance Model

``` r
# Key insights
cat("\n🎯 KEY INSIGHTS:\n")
```

    ## 
    ## 🎯 KEY INSIGHTS:

``` r
best_model <- performance_comparison$Model[which.max(performance_comparison$R_Squared)]
cat("   • Best R² performance:", best_model, "\n")
```

    ##    • Best R² performance: OLS

``` r
cat("   • Feature selection: Only LASSO provides automatic selection\n")
```

    ##    • Feature selection: Only LASSO provides automatic selection

``` r
cat("   • Ridge: Shrinks all coefficients, keeps all variables\n")
```

    ##    • Ridge: Shrinks all coefficients, keeps all variables

``` r
cat("   • LASSO: Can eliminate variables completely\n")
```

    ##    • LASSO: Can eliminate variables completely

``` r
if (length(eliminated_features) > 0) {
  cat("   • LASSO eliminated", length(eliminated_features), "out of", length(lasso_coeff_names) - 1, "variables\n")
} else {
  cat("   • LASSO kept all variables in this case\n")
}
```

    ##    • LASSO eliminated 1 out of 3 variables

## 7. Kesimpulan dan Rekomendasi

### 7.1. Kesimpulan Utama

**✅ Multikolinearitas Berhasil Diidentifikasi dan Diatasi:** - VIF
analysis menunjukkan multikolinearitas parah pada beberapa variabel -
OLS menghasilkan koefisien yang tidak stabil dan sulit diinterpretasi -
Kedua metode regularisasi (Ridge dan LASSO) berhasil mengatasi masalah
ini

**✅ LASSO Menunjukkan Keunggulan dalam Feature Selection:** - LASSO
secara otomatis melakukan feature selection dengan mengeliminasi
variabel yang tidak relevan - Ridge mempertahankan semua variabel dengan
menyusutkan koefisien - Feature selection LASSO menghasilkan model yang
lebih sederhana dan mudah diinterpretasi

**✅ Perbandingan Performance Menunjukkan Efektivitas Regularisasi:** -
Metode regularisasi menunjukkan performance yang kompetitif atau lebih
baik dari OLS - Trade-off antara bias dan variance berhasil
dioptimalkan - Model yang dihasilkan lebih robust dan reliable untuk
prediksi

### 7.2. Kapan Menggunakan Setiap Metode

| **Kondisi** | **Metode yang Direkomendasikan** | **Alasan** |
|----|----|----|
| **Multikolinearitas Rendah** | OLS | Sederhana, interpretable, unbiased |
| **Multikolinearitas Tinggi + Ingin Mempertahankan Semua Variabel** | Ridge | Mengatasi multikolinearitas tanpa menghilangkan variabel |
| **Multikolinearitas Tinggi + Banyak Variabel Tidak Relevan** | LASSO | Feature selection otomatis + mengatasi multikolinearitas |
| **High-dimensional Data (p \> n)** | LASSO atau Elastic Net | Mencegah overfitting + feature selection |
| **Prediksi adalah Prioritas Utama** | Ridge atau LASSO | Bias-variance tradeoff yang optimal |
| **Interpretasi adalah Prioritas Utama** | LASSO | Model sparse yang mudah diinterpretasi |

### 7.3. Rekomendasi Praktis

**✅ Use LASSO when:** - You need automatic feature selection - Model
interpretability is crucial - You suspect some variables are
irrelevant - You want a sparse (simple) model

**✅ Use Ridge when:** - All variables are theoretically important - You
want to keep all predictors - Multicollinearity is present - Prediction
accuracy is the priority

**✅ Use OLS when:** - No multicollinearity (VIF \< 5) - Small number of
predictors - You need unbiased estimates - Simple interpretation is
needed

------------------------------------------------------------------------

**📝 Catatan Akhir:**

Analisis ini mendemonstrasikan implementasi lengkap LASSO Regression
dalam R dan perbandingannya dengan Ridge Regression dan OLS. **LASSO
memberikan keunggulan tambahan berupa automatic feature selection**,
membuatnya sangat berguna untuk high-dimensional data dan situasi di
mana interpretabilitas model menjadi prioritas.

LASSO berhasil mengidentifikasi variabel-variabel yang paling
berkontribusi terhadap model sambil mengatasi masalah multikolinearitas,
memberikan solusi yang lebih parsimonious dan mudah diinterpretasi
dibandingkan dengan Ridge Regression.
