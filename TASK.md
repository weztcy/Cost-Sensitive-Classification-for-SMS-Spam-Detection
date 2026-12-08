# Cost-Sensitive Classification for SMS Spam Detection

## 1. Tujuan dan definisi selesai

Deteksi SMS spam dan pilih ambang yang mempertimbangkan spam yang lolos serta pesan sah yang ikut terblokir. Gunakan kelas `spam` sebagai kelas positif.

Kerjakan proyek dari direktori ini. Mulai dengan memeriksa data lokal, jalankan pelatihan dan evaluasi, muat ulang model untuk inferensi, lalu selesaikan visualisasi dan laporan. Simpan metrik dan contoh prediksi dari eksekusi yang benar-benar dijalankan. Jika model utama kalah dari baseline, laporkan perbandingan akhir apa adanya. Gunakan temuan dari validasi untuk membantu menjelaskan selisih.

## 2. Penyiapan lingkungan

1. Periksa versi Python, RAM, ruang disk, dan perangkat komputasi yang tersedia. Gunakan lingkungan virtual dengan versi Python yang kompatibel dengan dependensi proyek. Catat versi Python dan perangkat yang benar-benar dipakai.
2. Buat `requirements.txt` berisi dependensi yang dipakai beserta versinya. Gunakan `datasets` untuk membaca data lokal, pustaka pemodelan yang diperlukan untuk metode di bawah, dan pustaka plotting yang dapat berjalan tanpa antarmuka grafis.
3. Buat `run.py` sebagai titik masuk utama dengan subperintah `prepare`, `train`, `evaluate`, `visualize`, dan `predict`. Pisahkan implementasi ke modul jika membantu keterbacaan. Resolusikan lokasi data dan output dari direktori proyek ini. Sediakan opsi global `--output-dir` agar smoke run dan eksperimen terpisah dapat memakai lokasi keluaran sendiri.
4. Untuk smoke run, gunakan sejumlah kecil baris dari split train dan split tuning. Periksa bahwa pemuatan data, pelatihan singkat, penyimpanan model, pemuatan ulang, serta prediksi berjalan. Simpan hasil terpisah memakai `--output-dir outputs/smoke` dan dokumentasikan cara menentukan subset smoke run.

Contoh urutan perintah dari root proyek setelah kode dan dependensi tersedia.

```text
python -m pip install -r requirements.txt
python run.py --help
python run.py prepare --seed 42
python run.py train --seed 42
python run.py evaluate
python run.py visualize
python run.py predict --input examples/inference.jsonl --output outputs/predictions/examples.jsonl
```

Mulai dengan seed `42` dan simpan seed yang dijalankan di konfigurasi. Jika perlu membatasi komputasi, lakukan pilot sebelum pelatihan penuh. Tetapkan ukuran subset secara deterministik di dalam split masing-masing dan simpan ID yang digunakan. Pertahankan aturan pengelompokan dan prosedur evaluasi di bagian berikut. Jelaskan cakupan hasil dan ukuran aktual jika memakai subset.

## 3. Kontrak dataset

SMS Spam Collection menyediakan satu split resmi `train` berisi 5.574 pesan. Gunakan `sms` sebagai input dan `label` sebagai target. Data awal berisi 4.827 `ham` dan 747 `spam`.

- Muat dataset lokal memakai `datasets.load_from_disk("dataset")`. Cocokkan split, kolom, tipe, dan ukuran awal dengan `dataset/manifest.json` serta metadata split. Catat nama sumber, konfigurasi, dan revisi.
- Kerjakan normalisasi, pembagian data, dan pembuatan fitur di kode proyek. Simpan seluruh turunan di luar `dataset/` agar salinan sumber tetap dapat dimuat ulang.
- Tetapkan ID stabil. Gunakan ID bawaan bila tersedia. Sertakan nama split asal dan indeks baris asal dalam tabel pembagian agar setiap contoh dapat ditelusuri.

## 4. Audit dan pembagian data

### Pemeriksaan

1. Hitung label, panjang pesan, teks kosong, serta proporsi pesan yang mengandung digit, URL, atau pola nomor telepon.
2. Bentuk kunci pesan dengan Unicode NFKC, casefold, dan perapian spasi. Hitung ulang 415 baris tambahan yang mengulang teks ternormalisasi, beserta kelompok dengan label konflik. Bila tersedia waktu, ukur jumlah kelompok template mirip secara terpisah dan jelaskan dampaknya pada estimasi generalisasi.
3. Samarkan nomor, alamat, token kontak, dan tautan pada contoh yang muncul di laporan atau aplikasi. Gunakan pesan buatan untuk contoh inferensi yang dikirim ke aplikasi.

### Split, duplikasi, dan kebocoran

1. Kelompokkan semua baris berdasarkan kunci pesan. Gunakan pembagian stratifikasi berkelompok mendekati 70% train, 15% validasi, dan 15% test. Kelompok berlabel konflik, bila ditemukan, dikeluarkan dan dihitung sebelum pembagian.
2. Untuk pembobotan yang wajar, gunakan satu perwakilan deterministik per kelompok identik atau pertahankan semua baris dalam kelompok yang sama dan laporkan dampaknya pada ukuran serta metrik. Catat prosedur yang dipakai sebelum pelatihan.
3. Periksa persilangan kunci antar split, jumlah kelas positif dan negatif per split, serta deviasi proporsi aktual dari target. Tetapkan test sebagai evaluasi akhir dan simpan ID baris asal.

### Artefak tahap prepare

- Simpan `outputs/data_audit.json` dengan skema, ukuran awal dan akhir, data kosong atau invalid, jumlah duplikasi dan overlap, aturan penyaringan, serta statistik yang diperlukan oleh visualisasi.
- Simpan `outputs/splits/assignments.jsonl` dengan `source_split`, `row_index`, `example_id`, dan `role` untuk setiap baris. Untuk baris yang dikeluarkan, cantumkan `reason`. Simpan seed dan identitas daftar pembagian agar train dan evaluate memuat daftar yang sama.
- Periksa bahwa data yang dipakai pada train, tuning, dan evaluasi akhir memiliki pembagian sesuai aturan di atas. Periksa kelas, label, atau kelompok yang diperlukan masih terwakili setelah penyaringan. Tetapkan keputusan sebelum memeriksa skor evaluasi akhir.

## 5. Preprocessing, baseline, dan pelatihan

### Preprocessing

1. Pertahankan ciri yang mungkin informatif seperti tanda baca, pola angka, dan kombinasi huruf. Jika mengganti pola nomor atau URL dengan token khusus, lakukan konsisten pada train dan inferensi, kemudian evaluasi keputusan dengan validasi.
2. Bandingkan TF-IDF kata `(1, 2)` dengan tambahan karakter `(3, 5)` untuk variasi ejaan. Fit setiap vectorizer dari train dan simpan pipeline dengan pemetaan kelas.

### Eksperimen dan pemilihan model

1. Latih Multinomial Naive Bayes dengan TF-IDF kata sebagai baseline. Latih regresi logistik dengan dan tanpa bobot kelas, lalu uji fitur gabungan kata dan karakter pada model yang paling menjanjikan.
2. Pilih kandidat berdasarkan average precision (AP) pada validasi dengan skor kontinu untuk kelas spam. Bandingkan ambang bawaan model dan ambang yang menyapu rentang skor validasi. Hitung F2 spam pada setiap ambang.
3. Pilih ambang dengan F2 validasi tertinggi. Untuk skor seri, pilih ambang dengan false positive lebih sedikit. Simpan nilai ambang, aturan perbandingan, metrik pemilihan, dan kelas yang terkait dengan kolom skor. Terapkan aturan ambang yang sama ketika model dimuat ulang.

- Latih baseline dan kandidat pada data train yang ditetapkan. Fit transformasi yang mempelajari statistik, kosakata, bobot, atau parameter di train. Pakai validasi untuk pemilihan kandidat, hyperparameter, ambang, checkpoint, dan aturan decoding. Kunci konfigurasi sebelum tahap evaluasi akhir.
- Catat setiap eksperimen di `outputs/training/experiments.csv`, termasuk nama model, parameter, jumlah contoh, seed, durasi, metrik validasi, dan status. Catat peringatan seperti kegagalan konvergensi atau checkpoint yang berhenti lebih awal. Simpan keputusan dan alasan pemilihan di `outputs/training/selection.json`.
- Simpan baseline yang dapat dijalankan ulang dan model terpilih di `outputs/models/`. Sertakan preprocessing, tokenizer atau kosakata, daftar label, ambang, serta pengaturan decoding jika dipakai. Jika baseline tidak memerlukan bobot, simpan konfigurasi dan aturan yang cukup untuk menjalankannya kembali. Simpan konfigurasi efektif di `outputs/effective_config.json`, termasuk revisi data dan referensi pembagian.
- Jika suatu tahap gagal, simpan catatan penyebab dan konfigurasi. Lanjutkan dengan konfigurasi yang layak atau checkpoint lengkap. Gunakan satu pasangan model dan pembagian yang jelas ketika menghasilkan prediksi, metrik, dan grafik akhir.

## 6. Evaluasi akhir dan pemeriksaan kesalahan

1. Laporkan AP dan prevalensi spam pada test. Pada ambang tetap, laporkan precision, recall, F1, F2, confusion matrix, serta false-positive rate `FP / (FP + TN)`. Nyatakan FP sebagai pesan ham yang salah ditandai dan FN sebagai spam yang lolos.
2. Bandingkan baseline dan model terpilih pada baris test yang sama. Sajikan hasil model pada ambang bawaan dan ambang dari validasi untuk menunjukkan perubahan FP dan FN. Pakai skor kontinu untuk AP dan kurva precision–recall.
3. Tinjau contoh FP dan FN, termasuk SMS pendek, variasi ejaan, dan pesan yang memuat angka atau tautan. Samarkan rincian kontak sebelum contoh dimasukkan ke laporan.

- Jalankan baseline dan model terpilih pada ID evaluasi akhir yang sama setelah keputusan dikunci. Beri nama split yang benar pada semua tabel dan grafik. Laporkan jumlah contoh yang mendasari setiap metrik atau kelompok.
- Simpan angka akhir di `outputs/metrics/final.json`. Simpan satu baris per contoh per model di `outputs/predictions/evaluation.jsonl`, dengan ID, model, split, target, keluaran, dan skor yang diperlukan untuk menghitung ulang metrik. Catat aturan pembulatan, satuan, dan kelompok tanpa dukungan.
- Pilih contoh pemeriksaan dengan aturan yang dicatat. Sertakan contoh berhasil dan gagal sejauh tersedia, kaitkan temuan dengan hipotesis yang dapat diperiksa, dan bedakan pengamatan kualitatif dari hasil metrik agregat.

## 7. Inferensi dari model tersimpan

- Masukan minimal adalah `{"sms":"Your library books are due tomorrow."}`. Kembalikan `label`, `spam_score`, dan `threshold`. Jelaskan skala skor di laporan dan sebutkan jika probabilitas belum dikalibrasi.
- Uji pesan ham, pesan spam buatan, variasi kapitalisasi, dan input kosong. Uji keputusan untuk skor yang sama dengan ambang sesuai aturan yang disimpan.

- Buat `examples/inference.jsonl` dengan contoh buatan baru yang sesuai skema. Jalankan `predict` dalam proses baru dan periksa format serta jumlah keluaran sesuai input valid.
- Berikan pesan yang mencantumkan nomor baris dan penyebab jika input kosong atau skemanya salah. Gunakan artefak tersimpan untuk menjalankan preprocessing, pemetaan label, ambang, dan decoding yang sama dengan evaluasi.

## 8. Visualisasi PNG wajib

| Berkas | Isi |
|---|---|
| `01_sms_class_balance.png` | Jumlah ham dan spam per split setelah penanganan duplikasi. |
| `02_validation_thresholds.png` | Precision, recall, dan F2 pada berbagai ambang validasi, dengan garis ambang terpilih. |
| `03_test_precision_recall.png` | Kurva precision–recall baseline dan model pada test serta garis prevalensi spam. |
| `04_test_confusion_matrices.png` | Confusion matrix model pada ambang bawaan dan ambang dari validasi dengan urutan kelas sama. |

Hasilkan gambar dengan `python run.py visualize` dari audit, prediksi, dan metrik yang tersimpan. Simpan setiap gambar sebagai PNG di `outputs/figures/`. Beri judul, satuan, label sumbu, legenda, dan nama split sesuai kebutuhan. Pastikan gambar dapat dibuka, angka cocok dengan artefak sumber, dan panel, label, serta legenda terbaca utuh pada ukuran ekspor. Masukkan gambar yang paling informatif ke laporan dan tautkan PNG lainnya memakai path relatif.

## 9. Aplikasi Streamlit wajib

1. Buat aplikasi Streamlit sebagai bagian wajib dari proyek agar pengguna dapat mencoba inferensi dengan input sendiri dan melihat hasilnya secara interaktif.
2. Pakai model, preprocessing, dan ambang atau decoding yang disimpan oleh pipeline. Sediakan validasi input, pesan kesalahan yang terbaca, dan hasil yang sesuai kontrak inferensi. Gunakan `.streamlit/config.toml` dengan tema berikut.

   ```toml
   [theme]
   base = "dark"
   ```

3. Jalankan aplikasi dengan perintah yang didokumentasikan, misalnya `python -m streamlit run app.py`. Buka setiap halaman di browser pada ukuran desktop, coba input valid dan invalid, serta periksa navigasi dan tampilan tema gelap.
4. Inventarisasi semua halaman yang dapat diakses. Pada setiap halaman, tampilkan hasil representatif, tunggu grafik dan konten dinamis selesai dirender, buka bagian yang diperlukan, lalu gulir untuk memuat konten yang muncul saat digulir. Atur teks, tabel, dan grafik agar semua konten penting dapat terlihat tanpa gulir horizontal atau panel internal yang menyembunyikan hasil.
5. Ambil satu screenshot PNG *full-page* untuk setiap halaman, dari bagian teratas sampai terbawah. Simpan sebagai `outputs/screenshots/<nama-halaman>.png`. Buka kembali setiap gambar dan cek bagian atas, tengah, dan bawah untuk memastikan konten lengkap, terbaca, serta bebas dari bagian terpotong, tumpang tindih, atau pemuatan yang belum selesai. Ulangi tangkapan jika ada masalah. Tautkan seluruh screenshot dan sebutkan cara menjalankan aplikasi di laporan.

## 10. Isi final_report.md

Buat `final_report.md` di root proyek setelah menjalankan eksperimen. Sertakan bagian berikut.

1. **Ringkasan hasil** — tujuan, model terpilih, metrik utama aktual, dan temuan terpenting.
2. **Data dan pembagian** — sumber, revisi, skema, tabel ukuran sebelum dan sesudah penyaringan, strategi split, dan hasil audit risiko kebocoran.
3. **Metode** — preprocessing, baseline, kandidat, pengaturan pelatihan, perangkat, seed, prosedur pemilihan, dan alasan keputusan.
4. **Hasil evaluasi** — tabel baseline dan model terpilih, ukuran setiap split, metrik utama dan pendukung, serta selisih performa. Pisahkan hasil validasi dari hasil evaluasi akhir. Jika evaluasi tidak dapat menghitung metrik tertentu, jelaskan sebabnya.
5. **Visualisasi dan pemeriksaan kesalahan** — gambar PNG, interpretasi yang terhubung dengan grafik, contoh prediksi dan referensi, serta pola kesalahan dan keterbatasan.
6. **Reproduksi dan penggunaan** — perintah lengkap yang benar-benar dipakai, contoh inferensi, tautan artefak utama. Sertakan perintah menjalankan aplikasi Streamlit dan tautan ke seluruh screenshot.

## 11. Pemeriksaan sebelum selesai

- [ ] `prepare`, `train`, `evaluate`, `visualize`, dan `predict` telah dijalankan dari root proyek dengan konfigurasi yang dicatat.
- [ ] Pembagian data, ukuran aktual, dan semua penyaringan dapat ditelusuri melalui artefak. Evaluasi membandingkan model pada ID yang sama dengan keputusan yang dikunci dari validasi.
- [ ] Baseline dan model terpilih menghasilkan prediksi evaluasi. Metrik dapat dihitung ulang dari prediksi dan konfigurasi evaluator.
- [ ] Model yang dimuat ulang dapat memproses contoh baru dalam proses terpisah. Pemeriksaan spesifik proyek di bagian inferensi telah dijalankan.
- [ ] Semua visualisasi wajib berupa PNG yang sudah dibuka dan diperiksa. `final_report.md` memuat angka aktual dan tautan lokalnya dapat dibuka.
- [ ] Aplikasi Streamlit tersedia, dapat dijalankan, dan memakai tema gelap, semua halaman telah diuji, dan setiap halaman memiliki screenshot PNG *full-page* yang utuh.
