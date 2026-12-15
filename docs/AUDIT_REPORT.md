# LAPORAN AUDIT DATASET & REVIEW REFERENSI KATING
## Tugas 2 Data Mining — Program Studi S1 Statistika Universitas Diponegoro
**Dosen Pengampu**: Alan Prahutama, Ph.D.  
**Kelompok**: Kelompok 8 (Genap), Kelas A  
**Anggota**: Dzaky Saswitra et al.  
**Dataset**: Cervical Cancer Risk Factors (`risk_factors_cervical_cancer.csv`)  
**Target Klasifikasi Utama**: `Biopsy` (Biner: 0 = Negatif, 1 = Positif Kanker Serviks)  
**Metode Klasifikasi Wajib**: Naïve-Bayes, Decision Tree, Support Vector Machine (SVM)  
**Dokumen Referensi**: `KELAS_A_KELOMPOK_2_TUGAS_2_DATA_MINING.ipynb`  

---

## 1. PENDAHULUAN & TUJUAN AUDIT

Laporan ini disusun sebagai tahap pra-eksekusi (fase audit awal) sebelum implementasi pemodelan machine learning untuk Tugas 2 Data Mining. Sesuai prinsip ketat integritas data dan metodologi yang ditekankan oleh Alan Prahutama, Ph.D., pemodelan tidak boleh dilakukan secara membabi buta tanpa memahami struktur data mentah, mekanisme hilangnya data (*missingness*), keberadaan multikolinearitas, risiko kebocoran data (*data leakage*), serta evaluasi kritis terhadap kelemahan kode referensi terdahulu.

---

## 2. AUDIT DATASET CERVICAL CANCER RISK FACTORS

### 2.1 Profil Umum Dataset
- **Sumber Data**: Repositori UCI Machine Learning (`risk_factors_cervical_cancer.csv`).
- **Dimensi Data Mentah**: 858 baris observasi dan 36 kolom atribut.
- **Tipe Karakter Khusus**: Nilai kosong (*missing value*) pada data mentah dienkode menggunakan karakter string tanda tanya (`'?'`), sehingga seluruh kolom awalnya terbaca sebagai tipe objek/string oleh library pemrosesan data standar.
- **Distribusi Kelas Target (`Biopsy`)**:
  - Kelas 0 (Negatif / Tidak Mengidap Kanker Serviks): **803 pasien (93,59%)**
  - Kelas 1 (Positif / Terdiagnosis Kanker Serviks via Biopsi): **55 pasien (6,41%)**
  - Rasio Ketimpangan Kelas (*Imbalance Ratio*): **14,60 : 1** (kondisi *severe class imbalance*).

### 2.2 Taksonomi Mekanisme Missing Value (MCAR, MAR, MNAR)
Berdasarkan investigasi statistik dan konteks klinis ginekologi:
1. **Structural MAR (Missing at Random) — Variabel Waktu Sejak Diagnosis**:
   - Kolom `STDs: Time since first diagnosis` dan `STDs: Time since last diagnosis` memiliki missing value sebanyak **787 baris (91,72%)**.
   - Analisis tabulasi silang membuktikan bahwa seluruh 787 baris tersebut bernilai missing karena pasien tercatat memiliki `STDs: Number of diagnosis == 0` (tidak pernah terdiagnosis IMS). Pasien yang tidak pernah terinfeksi IMS secara struktural tidak memiliki data "waktu sejak diagnosis".
2. **Block Missingness (MAR / Instrument Non-Response)**:
   - Seluruh 14 fitur riwayat IMS (`STDs`, `STDs (number)`, `STDs:condylomatosis`, ..., `STDs:HPV`) memiliki pola missing identik pada **105 pasien yang sama persis (12,24%)**. Pasien dalam blok ini rata-rata berusia lebih muda ($\mu = 23,9$ tahun vs $\mu = 27,2$ tahun).
   - Fitur `Hormonal Contraceptives` dan `Hormonal Contraceptives (years)` missing serentak pada **108 pasien (12,59%)**.
   - Fitur `IUD` dan `IUD (years)` missing serentak pada **117 pasien (13,64%)**.
   - Fitur `Smokes`, `Smokes (years)`, dan `Smokes (packs/year)` missing serentak pada **13 pasien (1,52%)**.
3. **Behavioral MCAR / MNAR**:
   - Variabel demografi dan riwayat seksual dasar: `First sexual intercourse` (7 missing, 0,82%), `Number of sexual partners` (26 missing, 3,03%), dan `Num of pregnancies` (56 missing, 6,53%). Proporsi missing sangat rendah ($< 7\%$), mencerminkan kelupaan pengisian (*recall failure*) atau keengganan menjawab pertanyaan riwayat seksual sensitif.

---

## 3. JUSTIFIKASI EKSPLISIT ELIMINASI FITUR (17 FITUR DIELIMINASI)

Dari total 36 kolom atribut, 1 kolom merupakan target utama (`Biopsy`), **17 fitur dieliminasi secara terjustifikasi**, dan **18 fitur dipertahankan** sebagai matriks prediktor risiko ($X$).

Berikut adalah rincian justifikasi eliminasi fitur yang dikelompokkan ke dalam 5 kriteria ilmiah:

| No | Nama Fitur | Kategori Alasan | Nilai / Metrik Empiris | Justifikasi Matematis & Metodologis |
|:--:|:-----------|:----------------|:-----------------------|:------------------------------------|
| 1 | `STDs: Time since first diagnosis` | Missing Ekstrem ($>90\%$) | Missing: 787 / 858 (91,72%) | Mengimputasi $>91\%$ data kosong akan menciptakan artefak sintetis dan mendistorsi kovarian data secara parah. |
| 2 | `STDs: Time since last diagnosis` | Missing Ekstrem ($>90\%$) | Missing: 787 / 858 (91,72%) | Berkolinieritas $95,77\%$ ($r=0,931$) dengan waktu pertama dan mengalami missing value struktural ekstrem. |
| 3 | `STDs:cervical condylomatosis` | Varians Nol ($\sigma^2=0$) | Varians: 0,0000 (100% bernilai 0) | *Information Gain* = 0; menyebabkan pembagian dengan nol pada standardisasi Gaussian NB ($0/\sigma$). |
| 4 | `STDs:AIDS` | Varians Nol ($\sigma^2=0$) | Varians: 0,0000 (100% bernilai 0) | Tidak memiliki daya pembeda klinis/statistik (*zero variance*); membengkakkan dimensi tanpa nilai informatif. |
| 5 | `STDs:pelvic inflammatory disease` | Kuasi-Konstan | Positif: 1 pasien (0,13%) | Dalam pembagian train-test 80:20, kasus tunggal ini akan memiliki varians 0 pada salah satu subset, menyebabkan ketidakstabilan model. |
| 6 | `STDs:genital herpes` | Kuasi-Konstan | Positif: 1 pasien (0,13%) | Kasus terisolasi langka yang memicu singularitas kovarian dan rawan overfitting pada Decision Tree. |
| 7 | `STDs:molluscum contagiosum` | Kuasi-Konstan | Positif: 1 pasien (0,13%) | Kejadian positif hanya 1 dari 858 pasien; informasinya telah tercakup dalam indikator agregat `STDs`. |
| 8 | `STDs:Hepatitis B` | Kuasi-Konstan | Positif: 1 pasien (0,13%) | Kejadian positif hanya 1 dari 858 pasien; tidak representatif untuk generalisasi statistik. |
| 9 | `STDs:HPV` | Kuasi-Konstan | Positif: 2 pasien (0,27%) | Sangat jarang ($0,27\%$), menimbulkan *zero cell* pada tabel kontingensi Naïve Bayes. |
| 10 | `STDs:vaginal condylomatosis` | Kuasi-Konstan | Positif: 4 pasien (0,53%) | Variasi mendekati nol ($<0,6\%$), memicu instabilitas pembagian cabang Decision Tree. |
| 11 | `Hinselmann` | Target Proxy Leakage | Korelasi dengan Biopsy: $r = 0,5474$ | Merupakan prosedur pemeriksaan kolposkopi klinis lanjutan. Menjadikannya prediktor adalah kebocoran hasil diagnosis downstream. |
| 12 | `Schiller` | Target Proxy Leakage | Korelasi dengan Biopsy: $r = 0,7332$ | Tes pewarnaan Lugol iodine dilakukan di ruang biopsi ($87,3\%$ pasien Biopsy positif memiliki Schiller positif). Menyebabkan akurasi semu *post-examination*. |
| 13 | `Citology` | Target Proxy Leakage | Korelasi dengan Biopsy: $r = 0,3275$ | Tes Pap smear eksfoliatif merupakan target diagnostik independen dalam benchmark multi-target UCI, bukan faktor risiko baseline. |
| 14 | `STDs (number)` | Multikolinearitas Sempurna | $VIF = \infty$, $\sum STD_k$ | Merupakan penjumlahan eksak dari sub-indikator IMS individual. Mengakibatkan matriks singular dan multikolinearitas tak terhingga. |
| 15 | `STDs:vulvo-perineal condylomatosis` | Redundansi Struktural | Konkordansi: 99,87% ($r = 0,988$) | Sebanyak 752 dari 753 data valid identik sempurna dengan `STDs:condylomatosis`. |
| 16 | `Dx:HPV` | Redundansi Diagnosis | Konkordansi: 99,53% ($r = 0,8865$) | Sebanyak 854 dari 858 data identik dengan `Dx:Cancer` akibat penyelarasan kode medis ICD. |
| 17 | `STDs: Number of diagnosis` | Multikolinearitas Tinggi | Korelasi: $r = 0,9067$, $VIF > 8,4$ | Berkolinieritas tinggi dengan variabel utama `STDs`. Cukup diwakili oleh status biner `STDs`. |

---

## 4. INVENTARIS 18 FITUR BERSIH YANG DIPERTAHANKAN
Setelah eliminasi 17 fitur di atas, matriks prediktor risiko bersih $X$ terdiri dari 18 fitur berikut:
1. `Age` (Usia pasien, kontinu)
2. `Number of sexual partners` (Jumlah pasangan seksual, diskrit)
3. `First sexual intercourse` (Usia pertama kali berhubungan seksual, diskrit)
4. `Num of pregnancies` (Jumlah kehamilan/paritas, diskrit)
5. `Smokes` (Indikator riwayat merokok, biner 0/1)
6. `Smokes (years)` (Durasi merokok dalam tahun, kontinu)
7. `Smokes (packs/year)` (Intensitas merokok bungkus/tahun, kontinu)
8. `Hormonal Contraceptives` (Indikator pemakaian kontrasepsi hormonal, biner 0/1)
9. `Hormonal Contraceptives (years)` (Durasi kontrasepsi hormonal dalam tahun, kontinu)
10. `IUD` (Indikator pemakaian spiral/IUD, biner 0/1)
11. `IUD (years)` (Durasi pemakaian IUD dalam tahun, kontinu)
12. `STDs` (Indikator pernah terinfeksi penyakit menular seksual, biner 0/1)
13. `STDs:condylomatosis` (Indikator kutil kelamin/kondiloma, biner 0/1)
14. `STDs:syphilis` (Indikator infeksi sifilis, biner 0/1)
15. `STDs:HIV` (Indikator status HIV, biner 0/1)
16. `Dx:Cancer` (Riwayat diagnosis kanker serviks terdahulu, biner 0/1)
17. `Dx:CIN` (Riwayat neoplasia intraepitel serviks / pra-kanker, biner 0/1)
18. `Dx` (Riwayat diagnosis medis umum lainnya, biner 0/1)

**Uji Multikolinearitas Post-Pruning**:
Seluruh 18 fitur ini memiliki nilai Variance Inflation Factor ($VIF$) di bawah ambang batas kritis:
- Fitur non-IMS: $VIF < 4,2$
- Seluruh fitur: $VIF < 7,03$ (jauh di bawah batas toleransi $VIF = 10$).

---

## 5. AUDIT KRITIS REFERENSI KATING (`KELAS_A_KELOMPOK_2_TUGAS_2_DATA_MINING.ipynb`)

Audit sel demi sel terhadap notebook referensi kating mengungkap sejumlah kekuatan dan kelemahan fatal metodologis yang wajib dihindari:

### 5.1 Kelemahan Fatal Metodologis (Data Leakage & Bias)
1. **Kebocoran Data Standardisasi Global**:
   - Pada Sel 65 dan 67, kating menerapkan `StandardScaler().fit_transform()` pada seluruh dataset $X$ sebelum melakukan `train_test_split` (Sel 73). Hal ini menyebabkan nilai mean ($\mu$) dan deviasi standar ($\sigma$) dari data uji merembes ke data latih, melanggar prinsip dasar *data leakage prevention*.
2. **Kebocoran Outlier & Asimetri Ukuran Data Uji**:
   - Kating menjalankan deteksi outlier menggunakan `IsolationForest` pada seluruh data mentah dan menghapus 226 baris sebelum pemisahan train-test.
   - Dampak fatalnya: Naïve Bayes dievaluasi pada data uji bersih ($N=859$), sedangkan Decision Tree dan SVM dievaluasi pada data uji yang belum dibersihkan ($N=904$). Hal ini membuat komparasi performa antar-model menjadi tidak valid secara statistik (*invalid benchmark*).
3. **Kebocoran Validasi Silang pada Resampling (CV Leakage)**:
   - Resampling kelas minoritas (`fit_resample`) dijalankan sebelum `GridSearchCV(cv=5)` (Sel 104). Sampel sintetis pada data latih masuk ke dalam lipatan validasi internal (*validation folds*), menghasilkan estimasi akurasi CV yang terlampau optimis (*artificially inflated*).
4. **Kelalaian Metrik Wajib PR-AUC**:
   - Notebook kating sama sekali tidak menghitung **PR-AUC (Precision-Recall AUC / Average Precision Score)** (0 kali kemunculan dalam notebook). Pada dataset dengan ketimpangan ekstrem seperti Cervical Cancer (hanya 6,41% positif), ROC-AUC dapat memperdaya karena dipengaruhi oleh jumlah True Negative yang besar, sedangkan PR-AUC adalah metrik wajib untuk mengukur ketepatan penemuan kasus positif langka.
5. **Ketidaksesuaian Dataset**:
   - Notebook referensi kating menggunakan dataset Bank Marketing (`bank.csv`), bukan Cervical Cancer. Langkah rekayasa fiturnya (seperti penghapusan kolom `duration` atau pembuatan fitur `total_contacts`) tidak dapat diaplikasikan pada kasus kanker serviks.

### 5.2 Aspek Positif Kating yang Diadopsi
1. Struktur penyusunan notebook modular dengan heading Markdown yang rapi dan terstruktur.
2. Visualisasi grafis struktur pohon keputusan (*Decision Tree graph*) pada variasi kedalaman (depth 3 dan depth 5).
3. Analisis Feature Importance untuk menginterpretasikan faktor risiko paling dominan.
4. Tabel komparasi performa gabungan yang menyajikan perbandingan metrik seluruh model dalam satu tampilan terpadu.

---

## 6. STANDAR PROTOKOL PIPELINE BEBAS BOCOR (KELOMPOK 8 KELAS A)

Berdasarkan hasil audit di atas dan instruksi Alan Prahutama, Ph.D., notebook penyelesaian Tugas 2 Kelompok 8 Kelas A dirancang dengan protokol:

```
[1. Load & Drop 17 Unusable Features]
                │
                ▼
[2. Train-Test Split Terstratifikasi 80:20 (X_train, X_test, y_train, y_test)]
                │
                ▼
[3. Imputasi Statistika: Fit SimpleImputer pada X_train, Transform X_test]
                │
                ▼
[4. Deteksi Outlier (IQR vs Z vs Mod-Z) & Winsorizing batas pada X_train saja]
                │
                ▼
[5. Standarisasi Fitur Kontinu: Fit StandardScaler pada X_train saja]
                │
                ▼
[6. Penyeimbangan Kelas: Resampling diisolasi HANYA pada Data Latih (X_train)]
                │
                ▼
[7. Pemodelan & Tuning: Naïve-Bayes, Decision Tree, Support Vector Machine (SVM)]
                │
                ▼
[8. Evaluasi Lengkap 7 Metrik: Confusion Matrix, Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC]
                │
                ▼
[9. Visualisasi & Komparasi Performa Lengkap]
```

Laporan audit ini menjadi landasan resmi sebelum eksekusi kode notebook dilakukan.
