# Analisis-Sentimen-Ulasan-Aplikasi-SIGNAL-Menggunakan-Logistic-Regression-CNN-dan-IndoBERT

Mini project UAS Machine Learning

- **Kelompok:** 8 (U2)
- **Dosen pengampu:** Dr. Muhammad Chaidir, S.Kom., M.Kom.
- **Anggota:**
  - Najwa Quratul Aini (230705126)
  - Muslimah (230705125)
  - Dinda Fadilla Sihombing (230705094)

## Tujuan

Membandingkan kinerja tiga algoritma pada klasifikasi sentimen biner (negatif/positif) ulasan aplikasi SIGNAL (Samsat Digital Nasional) di Google Play:

1. Logistic Regression + TF-IDF (baseline, dan versi yang di-tuning)
2. CNN (Conv1D) dengan embedding
3. IndoBERT (`indobenchmark/indobert-base-p1`, fine-tuning)

Metrik utama: F1-macro. Metrik lain: accuracy, precision, recall, ROC-AUC, waktu training dan inferensi, serta uji McNemar.

## Dataset

- **Sumber:** ulasan pengguna aplikasi SIGNAL di Google Play Store, diambil dengan scraping.
- **Jumlah data:** 8.000 ulasan mentah, 7.282 setelah pembersihan (duplikat dan teks berlabel bertentangan dibuang).
- **Kolom:** `content` (teks ulasan), `sentiment` (0 = negatif, 1 = positif).
- **Pelabelan:** otomatis dari rating bintang (1-3 = negatif, 4-5 = positif). Label tidak diperiksa manual, sehingga bisa ada ketidaksesuaian antara teks dan label.

## Struktur repositori

```
.
├── ML_KLP_8_UAS_LR_CNN_IndoBERT_FINAL_v2.ipynb   # notebook utama (output tersimpan)
├── requirements.txt                              # versi library
├── label_signal.csv                              # dataset
└── README.md
```

## Cara menjalankan

Disarankan di Google Colab dengan GPU (Runtime > Change runtime type > GPU).

1. Unggah `label_signal.csv` ke Colab (folder `/content`) atau letakkan di folder yang sama dengan notebook.
2. Buka notebook, lalu **Runtime > Run all**. Sel dijalankan berurutan dari atas ke bawah.
3. Seed tetap (`42`) dipakai untuk split dan pelatihan. Hasil dapat sedikit berbeda antar-run, terutama pada IndoBERT, karena perbedaan GPU dan versi library.

Untuk menjalankan di lingkungan lokal:

```bash
pip install -r requirements.txt
jupyter notebook
```

Catatan: PyTorch sebaiknya dipasang sesuai perangkat (CPU/CUDA) mengikuti panduan di pytorch.org. Pada `requirements.txt` penanda build seperti `+cu130` tidak dipakai.

## Alur eksperimen

1. Pemuatan dan pembersihan data, EDA
2. Split stratified 80:20 (`random_state=42`), lalu validation dari data training
3. Preprocessing ringan (isi teks kosong, normalisasi spasi)
4. Tuning hanya pada data training/validation (GridSearchCV 5-fold untuk LR; dua konfigurasi untuk CNN; dua learning rate untuk IndoBERT)
5. Pengujian model final satu kali pada test set yang sama
6. Evaluasi: confusion matrix, ROC gabungan, tabel perbandingan, analisis kesalahan, uji McNemar

## Hasil ringkas (test set, 1.457 data)

| Model | Accuracy | F1-macro | ROC-AUC | Waktu training (detik) |
|---|---|---|---|---|
| LR (baseline default) | 0,9300 | 0,9221 | 0,9741 | 0,15 |
| LR (tuned) | 0,9327 | 0,9265 | 0,9781 | 0,27 |
| CNN | 0,9231 | 0,9158 | 0,9727 | 20,24 |
| IndoBERT | 0,9410 | 0,9353 | 0,9836 | 158,24 |

IndoBERT unggul secara nominal. Uji McNemar (exact, koreksi Bonferroni) menunjukkan perbedaan signifikan hanya antara IndoBERT dan CNN; perbedaan IndoBERT dengan LR (tuned) tidak signifikan. Waktu training LR (tuned) belum termasuk waktu tuning GridSearchCV.

## Keterbatasan

- Setiap model dilatih satu kali dengan satu seed.
- Ruang tuning CNN dan IndoBERT kecil; epoch IndoBERT dibatasi maksimal 3.
- Label berasal dari rating, bukan penilaian manual.
- Hanya dua kelas (tanpa netral).

## Referensi utama

Daftar lengkap ada di sel terakhir notebook dan di Daftar Pustaka laporan.
