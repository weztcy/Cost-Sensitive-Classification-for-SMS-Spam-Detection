# Laporan Akhir: Cost-Sensitive Classification for SMS Spam Detection

## 1. Ringkasan Hasil

Proyek ini membangun sistem klasifikasi pesan SMS untuk mendeteksi `spam` (kelas positif = `1`) terhadap `ham` (kelas negatif = `0`) dengan pemilihan ambang keputusan yang sensitif biaya (memprioritaskan penangkapan spam via metrik **F2** sambil menjaga agar pesan sah tidak banyak terblokir).

- **Model terpilih:** `logreg_word_char_balanced_c3` (Regresi Logistik dengan `C=3.0`, `class_weight="balanced"`, fitur gabungan TF-IDF kata `(1, 2)` + karakter `char_wb (3, 5)` pada teks mentah yang mempertahankan tanda baca dan angka).
- **Ambang keputusan terkunci:** `0.361268` (dipilih di validasi berdasarkan F2 tertinggi dengan tie-breaker *false positive* paling sedikit; aturan keputusan: `spam_score >= 0.361268` → `spam`, selainnya `ham`).
- **Performa utama pada split `test` (`n = 774`, prevalensi `spam` = `0.124031`):**
  - **Average Precision (AP):** `0.991992` (unggul `+0.067973` dibanding baseline `baseline_nb_word` yang memperoleh AP `0.924019`).
  - **F2 pada ambang terpilih (`0.361268`):** `0.981211` (Precision `0.989474`, Recall `0.979167`, F1 `0.984293`, FPR `0.001475`, `FP = 1`, `FN = 2`).
  - **Perbandingan terhadap ambang bawaan (`0.50`):** Penyetelan ambang menurunkan jumlah spam lolos (**FN**) dari `4` menjadi `2` dengan tambahan hanya `1` pesan ham terblokir (**FP**: `0 -> 1`), menaikkan F2 sebesar `+0.014824` (`0.966387 -> 0.981211`).
- **Temuan terpenting:**
  1. Fitur gabungan kata `(1, 2)` + karakter `(3, 5)` memberi lonjakan AP validasi paling besar dibanding fitur kata saja (`0.990654` vs `0.974503` pada Regresi Logistik berbobot seimbang).
  2. Mengganti pola URL, nomor telepon, dan angka dengan token khusus (`__URL__`, `__PHONE__`, `__NUM__`) justru sedikit menurunkan AP validasi (`0.982401` vs `0.989986` pada `C=1.0`), sehingga representasi mentah dipertahankan.
  3. Penyetelan ambang validasi sangat krusial terutama ketika skor model belum terkalibrasi atau data latih terbatas (pada *smoke run* 200 baris latih, ambang `0.50` menghasilkan `F2 = 0.0` di test, sedangkan ambang validasi `0.130412` memulihkan `F2 = 0.925926`).

---

## 2. Data dan Pembagian

### Kontrak Sumber Data

- **Sumber:** `ucirvine/sms_spam` (dimuat lokal melalui `datasets.load_from_disk("dataset")`).
- **Konfigurasi & Revisi:** `dataset_info.json` `config_name="plain_text"` (`manifest.json` `config=null`), revisi `cae486f927c250fe1d4a5b55f11357964ed1646c`, fingerprint `_fingerprint="0b3dd7fb55c07b4b"`.
- **Skema & Ukuran Awal:** Satu split resmi `train` berisi `5.574` baris dengan kolom `sms` (`Value('string')`) dan `label` (`ClassLabel(names=['ham', 'spam'])`), terdiri atas `4.827` `ham` (`86.60%`) dan `747` `spam` (`13.40%`). Seluruh kontrak cocok dengan [dataset/manifest.json](dataset/manifest.json) dan [dataset/train/dataset_info.json](dataset/train/dataset_info.json).

### Audit Kualitas, Duplikasi, dan Template Mirip

Ringkasan audit lengkap tersimpan di [outputs/data_audit.json](outputs/data_audit.json).

| Tahap Penyaringan | Total Baris | Ham | Spam | Prevalensi Spam | Keterangan |
|---|---:|---:|---:|---:|---|
| Data awal (`train` resmi) | 5.574 | 4.827 | 747 | 0.134015 | Memenuhi kontrak manifest |
| Pesan kosong (mentah / ternormalisasi) | 0 | 0 | 0 | — | Tidak ada baris kosong yang dibuang |
| Kelompok berlabel konflik (`ham` & `spam`) | 0 kelompok | 0 | 0 | — | Diperiksa dan dikeluarkan sebelum split |
| Baris duplikat ternormalisasi (`excluded`) | 415 | 310 | 105 | 0.253012 | `290` kelompok multi-baris |
| **Dataset bersih (1 perwakilan per kelompok)** | **5.159** | **4.517** | **642** | **0.124443** | Dipakai untuk pembagian `train`/`validation`/`test` |

Temuan penting dari audit teks awal (`5.574` baris):
- **Normalisasi kunci pesan:** Unicode `NFKC` + `casefold()` + perapian spasi menemukan tepat `5.159` kunci unik (`415` baris tambahan mengulang teks ternormalisasi). Karena duplikat memiliki proporsi spam jauh lebih tinggi (`105/415 = 25.30%`), mempertahankan satu perwakilan deterministik (`row_index` terkecil) per kelompok identik mencegah pembobotan ganda pada kosakata TF-IDF maupun metrik evaluasi.
- **Panjang pesan:** Pesan `spam` jauh lebih panjang secara median (`149.0` karakter / `25.0` kata) dibanding `ham` (`52.0` karakter / `11.0` kata), sementara `ham` memiliki rentang lebih lebar (`2`–`910` karakter).
- **Indikator permukaan (`raw_stats`):** Proporsi pesan `spam` vs `ham` yang mengandung digit (`94.78%` vs `15.66%`), pola nomor telepon/shortcode (`80.32%` vs `0.08%`), URL (`18.61%` vs `0.29%`), simbol mata uang (`34.40%` vs `0.39%`), dan tanda seru (`49.00%` vs `11.64%`).
- **Audit keluarga template mirip (*near-template*):** Ketika URL, email, nomor telepon, dan angka diganti placeholder (`<url>`, `<email>`, `<phone>`, `<num>`), `5.159` pesan unik mengerucut menjadi `5.137` kunci template: terdapat **`17` keluarga template spam** (`22` varian angka/URL tambahan) dan `0` keluarga template ham. Sebanyak `9` dari `17` keluarga kampanye spam tersebut muncul melintasi batas split (`train`/`validation`/`test`) setelah pengelompokan kunci eksak. **Dampak generalisasi:** meskipun kebocoran teks identik nol, keberadaan varian angka dari kampanye spam yang sama antar-split dapat membuat skor AP/recall pada pola kampanye yang sudah dikenal sedikit lebih optimistis dibanding performa terhadap kampanye spam dengan redaksi baru di masa depan.

### Strategi Pembagian dan Audit Kebocoran

Semua `5.159` perwakilan unik dibagi dengan stratifikasi (`seed=42`) mendekati `70%` / `15%` / `15%`, dan seluruh `5.574` baris asal tercatat beserta `source_split`, `row_index`, `example_id`, `role`, dan `reason` di [outputs/splits/assignments.jsonl](outputs/splits/assignments.jsonl) (SHA-256: `2b293ea49b51f15f2148f95c90d7ae3f9ad3cf275bcd064688d39050da3e7887`).

| Split | Target Rasio | Rasio Aktual | Deviasi | Total | Ham | Spam | Prevalensi Spam |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 0.700000 | 0.699942 | -0.000058 | 3.611 | 3.162 | 449 | 0.124342 |
| `validation` | 0.150000 | 0.150029 | +0.000029 | 774 | 677 | 97 | 0.125323 |
| `test` | 0.150000 | 0.150029 | +0.000029 | 774 | 678 | 96 | 0.124031 |

Pemeriksaan kebocoran memastikan **0** persilangan kunci ternormalisasi antara `train–validation`, `train–test`, maupun `validation–test`.

---

## 3. Metode

### Lingkungan Eksekusi dan Konfigurasi

- **Python & Lingkungan Virtual:** Python `3.15.2` (`.venv` berbasis `C:\Python315\python.exe`, `Windows-11-10.0.26300-SP0`).
- **Perangkat Keras:** CPU (`AMD64`, `16` logical cores, RAM fisik total `15.86 GB`, ruang disk bebas > `579 GiB`).
- **Pustaka Utama:** `datasets==4.8.5`, `scikit-learn==1.9.1`, `numpy==2.5.4`, `pandas==3.1.1`, `scipy==1.18.1`, `joblib==1.6.0`, `matplotlib==3.11.2`, `streamlit==1.67.0`.
- **Seed & Konfigurasi Efektif:** `seed = 42` dicatat di [outputs/effective_config.json](outputs/effective_config.json).

### Preprocessing dan Kandidat Model

Seluruh transformasi (`PatternTokenTransformer`, `TfidfVectorizer`, `FeatureUnion`) di-*fit* hanya pada split `train` (`n = 3.611`) di dalam `sklearn.pipeline.Pipeline` sehingga identik antara pelatihan, evaluasi, dan inferensi:
- **Tokenisasi kata:** `TfidfVectorizer(ngram_range=(1, 2), lowercase=True, token_pattern=r"(?u)\b\w+\b|[!?£$€%]+", sublinear_tf=True, min_df=1)` untuk mempertahankan tanda baca informatif (`!`, `?`, `£`, `$`, `%`), angka tunggal, dan kombinasi huruf-angka.
- **N-gram karakter:** `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, sublinear_tf=True, min_df=2)` untuk menangkap variasi ejaan, akhiran nomor, dan pola kata spam yang disamarkan.
- **Eksperimen yang dibandingkan:**
  1. `baseline_nb_word`: `MultinomialNB(alpha=1.0)` + TF-IDF kata `(1, 2)` pada teks mentah.
  2. `logreg_word_unweighted` & `logreg_word_balanced`: Regresi Logistik (`C=1.0`, `max_iter=1000`, `solver="lbfgs"`) tanpa dan dengan `class_weight="balanced"`.
  3. `logreg_word_char_unweighted` & `logreg_word_char_balanced`: Gabungan kata `(1, 2)` + karakter `(3, 5)` pada `C=1.0` dan `C=3.0`.
  4. `logreg_word_char_balanced_tokenized`: Ablasi penggantian URL/email/telepon/angka menjadi token `__URL__`, `__EMAIL__`, `__PHONE__`, `__NUM__` pada train & inferensi.

### Prosedur Pemilihan Model dan Ambang

1. **Pemilihan kandidat:** Kandidat dipilih berdasarkan **Average Precision (AP)** tertinggi pada split `validation` (`n = 774`) menggunakan skor kontinu `predict_proba[:, 1]` untuk kelas `spam`.
2. **Pemilihan ambang:** Untuk setiap model, ambang disapu melintasi grid `0.01..0.99` serta seluruh nilai skor unik validasi (`772` titik ambang pada kandidat terpilih). Ambang dengan **F2 validasi tertinggi** dipilih, dengan tie-breaker **false positive (`FP`) paling sedikit**. Aturan keputusan yang disimpan dan dipakai ulang saat inferensi adalah `spam_score >= threshold` → `spam`.
3. **Catatan *Smoke Run* (`outputs/smoke`):** Sebelum pelatihan penuh, verifikasi cepat dijalankan ke `--output-dir outputs/smoke` dengan `--smoke`, yang mengambil subset stratifikasi deterministik per split (`200` train, `80` validation, `80` test menggunakan `seed=42`; daftar ID lengkap tersimpan di `outputs/smoke/effective_config.json`).

---

## 4. Hasil Evaluasi

### Hasil Validasi (`validation`, `n = 774`, 97 spam / 677 ham)

Seluruh 8 eksperimen konvergen tanpa peringatan (`status = ok`); rincian tersimpan di [outputs/training/experiments.csv](outputs/training/experiments.csv) dan [outputs/training/selection.json](outputs/training/selection.json).

| Model | Fitur | Preprocessing | Durasi (s) | Val AP | Val F2 (0.50) | Ambang Terpilih | Val F2 (Tuned) | Val FP | Val FN |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_nb_word` *(baseline)* | word | raw | 0.2907 | 0.938399 | 0.529954 | 0.071442 | 0.878661 | 6 | 13 |
| `logreg_word_unweighted` | word | raw | 0.3523 | 0.973160 | 0.687361 | 0.167694 | 0.942460 | 21 | 2 |
| `logreg_word_balanced` | word | raw | 0.3579 | 0.974503 | 0.930470 | 0.486928 | 0.947047 | 10 | 4 |
| `logreg_word_char_unweighted` | word_char | raw | 1.1063 | 0.989470 | 0.854701 | 0.118944 | 0.952381 | 20 | 1 |
| `logreg_word_char_balanced` | word_char | raw | 1.0591 | 0.989986 | 0.944559 | 0.381257 | 0.955285 | 10 | 3 |
| `logreg_word_char_unweighted_c3` | word_char | raw | 1.0777 | 0.990614 | 0.907173 | 0.169340 | 0.957230 | 9 | 3 |
| **`logreg_word_char_balanced_c3`** *(terpilih)* | **word_char** | **raw** | **1.0641** | **0.990654** | **0.950413** | **0.361268** | **0.959184** | **8** | **3** |
| `logreg_word_char_balanced_tokenized` | word_char | tokenized | 1.1076 | 0.982401 | 0.954357 | 0.412259 | 0.958763 | 4 | 4 |

**Alasan keputusan validasi:** `logreg_word_char_balanced_c3` meraih Val AP tertinggi (`0.990654`) sekaligus Val F2 tertinggi setelah penyetelan ambang (`0.959184` pada `threshold = 0.361268`). Dibanding versi `tokenized`, fitur mentah mempertahankan informasi bentuk angka panjang dan domain spesifik yang meningkatkan peringkat AP (`0.990654` vs `0.982401`).

### Hasil Evaluasi Akhir (`test`, `n = 774`, 96 spam / 678 ham, prevalensi `0.124031`)

Evaluasi dijalankan pada himpunan ID `test` yang sama persis untuk baseline dan model terpilih, dengan metrik tercatat di [outputs/metrics/final.json](outputs/metrics/final.json) dan prediksi per baris di [outputs/predictions/evaluation.jsonl](outputs/predictions/evaluation.jsonl). Pembulatan metrik dilakukan hingga 6 desimal di JSON (4 desimal pada ringkasan tabel laporan).

| Model | Konfigurasi Ambang | Test AP | Precision | Recall | F1 | F2 | FPR | TN | FP (Ham Terblokir) | FN (Spam Lolos) | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_nb_word` | Bawaan (`0.5000`) | 0.9240 | 1.0000 | 0.4479 | 0.6187 | 0.5035 | 0.0000 | 678 | 0 | 53 | 43 |
| `baseline_nb_word` | Validasi (`0.0714`) | 0.9240 | 0.8454 | 0.8542 | 0.8497 | 0.8524 | 0.0221 | 663 | 15 | 14 | 82 |
| `logreg_word_char_balanced_c3` | Bawaan (`0.5000`) | 0.9920 | 1.0000 | 0.9583 | 0.9787 | 0.9664 | 0.0000 | 678 | 0 | 4 | 92 |
| **`logreg_word_char_balanced_c3`** | **Validasi (`0.3613`)** | **0.9920** | **0.9895** | **0.9792** | **0.9843** | **0.9812** | **0.0015** | **677** | **1** | **2** | **94** |

- **Selisih performa:** Model terpilih mengungguli baseline sebesar `+0.067973` pada Test AP (`0.991992` vs `0.924019`) dan `+0.477698` pada Test F2 terhadap baseline ambang bawaan (`0.981211` vs `0.503513`).
- **Dampak penyetelan ambang pada model terpilih:** Menurunkan ambang dari `0.5000` ke `0.361268` menangkap 2 pesan spam tambahan (`FN: 4 -> 2`, Recall naik `0.958333 -> 0.979167`) dan menaikkan F2 sebesar `+0.014824`, sementara hanya menambah 1 kesalahan blokir ham (`FP: 0 -> 1`, FPR `0.001475`).
- **Catatan skala skor:** `spam_score` merupakan keluaran kontinu `predict_proba` pada `[0, 1]` dari Regresi Logistik dengan `class_weight="balanced"`; skor tersebut **belum dikalibrasi secara terpisah** (karena pembobotan kelas menggeser probabilitas mentah ke atas), sehingga interpretasi paling tepat adalah skor pemeringkatan relatif terhadap ambang terpilih `0.361268`.

---

## 5. Visualisasi dan Pemeriksaan Kesalahan

### Grafik Wajib

Seluruh grafik dihasilkan ulang dari artefak tersimpan via `python run.py visualize` ke direktori [outputs/figures](outputs/figures):

![Keseimbangan Kelas per Split Setelah Deduplikasi](outputs/figures/01_sms_class_balance.png)

![Kurva Ambang Validasi](outputs/figures/02_validation_thresholds.png)

![Kurva Precision-Recall Test](outputs/figures/03_test_precision_recall.png)

![Confusion Matrix Test: Ambang Bawaan vs Validasi](outputs/figures/04_test_confusion_matrices.png)

- **Interpretasi terhubung grafik:**
  - [01_sms_class_balance.png](outputs/figures/01_sms_class_balance.png) mengonfirmasi rasio kelas `spam` stabil di sekitar `12.4%–12.5%` pada ketiga split pasca-deduplikasi (`3.611` train, `774` validation, `774` test).
  - [02_validation_thresholds.png](outputs/figures/02_validation_thresholds.png) memperlihatkan bahwa F2 validasi mencapai puncak datar pada kisaran ambang `0.30–0.37`; ambang `0.361268` memaksimalkan F2 (`0.959`) dengan mempertahankan recall `0.969` dan precision `0.922`.
  - [03_test_precision_recall.png](outputs/figures/03_test_precision_recall.png) menunjukkan kurva PR model terpilih mendominasi kurva baseline `baseline_nb_word` di seluruh rentang recall tinggi (`recall > 0.72`), jauh di atas garis prevalensi `0.1240`.
  - [04_test_confusion_matrices.png](outputs/figures/04_test_confusion_matrices.png) memvisualisasikan pergeseran langsung di `test`: dari `(TN=678, FP=0, FN=4, TP=92)` pada ambang `0.50` menjadi `(TN=677, FP=1, FN=2, TP=94)` pada ambang `0.3613`.

### Pemeriksaan Kesalahan dan Contoh Prediksi (Detail Kontak Disamarkan)

Aturan pemilihan contoh kesalahan: seluruh **FP** diurutkan berdasarkan `spam_score` menurun dan seluruh **FN** berdasarkan `spam_score` menaik, dengan detail telepon/URL/alamat disamarkan memakai `mask_pii()`.

| Kategori | ID Contoh | Target | Prediksi (0.3613) | `spam_score` | Pola | Teks SMS (Disamarkan) |
|---|---|---|---|---:|---|---|
| **FP** (Ambang 0.3613) | `train-02289` | `ham` | `spam` | `0.497874` | `short_sms` | `"Dont you have message offer"` |
| **FN** (Ambang 0.3613 & 0.50) | `train-03360` | `spam` | `ham` | `0.050747` | `has_digit`, `has_phone` | `"Sorry I missed your call let's talk when you have the time. I'm on [PHONE]"` |
| **FN** (Ambang 0.3613 & 0.50) | `train-02430` | `spam` | `ham` | `0.289311` | `has_digit`, `has_url` | `"Guess who am I?This is the first time I created a web page [URL] read all I wrote. I'm waiting for your opinions. I want to be your friend 1/1"` |
| **Tertangkap oleh tuning** (FN di 0.50 → TP di 0.3613) | `train-03530` | `spam` | `spam` | `0.398310` | `has_digit` | `"Xmas & New Years Eve tickets are now on sale from the club, during the day from 10am till 8pm, and on Thurs, Fri & Sat night this week. They're selling fast!"` |
| **Tertangkap oleh tuning** (FN di 0.50 → TP di 0.3613) | `train-00684` | `spam` | `spam` | `0.423256` | `has_digit`, `has_phone` | `"Hi I'm sue. I am 20 years old and work as a lapdancer. I love sex. Text me live - I'm i my bedroom now. text SUE to [PHONE]. By TextOperator [ADDR] 150ppmsg 18+"` |
| **TP representatif** | `train-05280` | `spam` | `spam` | `0.998898` | `has_digit`, `has_phone`, `has_currency` | `"URGENT! Your Mobile number has been awarded with a £2000 prize GUARANTEED. Call [PHONE] from land line. Claim 3030. Valid 12hrs only 150ppm"` |
| **TN representatif** | `train-05026` | `ham` | `ham` | `0.001173` | `short_sms`, `has_digit` | `"I was gonna ask you lol but i think its at 7"` |

**Pengamatan kualitatif dan keterbatasan:**
- Kedua **FN** yang masih lolos pada ambang `0.3613` adalah pesan *social-engineering* / *conversational pretext* (`"Sorry I missed your call..."` dan `"Guess who am I?..."`) yang sengaja meniru gaya obrolan pribadi tanpa kosakata promosi (`FREE`, `WIN`, `PRIZE`, mata uang). Karena TF-IDF linear tidak memodelkan niat pragmatis jangka panjang maupun reputasi pengirim, kasus semacam ini sulit dibedakan dari ham hanya lewat isi teks pendek.
- Satu **FP** (`"Dont you have message offer"`, panjang 27 karakter) muncul karena kombinasi pesan sangat pendek dan kata `"offer"` yang sering muncul pada spam komersial.
- Meskipun performa agregat sangat tinggi (AP `0.9920`), seperti tercatat pada audit data, terdapat `9` keluarga template spam yang varian angkanya muncul di lebih dari satu split, sehingga performa pada kampanye spam dengan gaya bahasa yang benar-benar baru di dunia nyata dapat sedikit lebih rendah dibanding metrik pada split test historis ini.

---

## 6. Reproduksi dan Penggunaan

### Perintah yang Dijalankan (dari Root Proyek)

**1. Instalasi & Verifikasi CLI:**
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py --help
```

**2. Smoke Run Terpisah (`outputs/smoke`):**
```powershell
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke prepare --seed 42
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke train --seed 42 --smoke
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke evaluate
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke visualize
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke predict --input examples/inference.jsonl --output outputs/smoke/predictions/examples.jsonl
```

**3. Pipeline Penuh (`outputs/`):**
```powershell
.\.venv\Scripts\python.exe run.py prepare --seed 42
.\.venv\Scripts\python.exe run.py train --seed 42
.\.venv\Scripts\python.exe run.py evaluate
.\.venv\Scripts\python.exe run.py visualize
.\.venv\Scripts\python.exe run.py predict --input examples/inference.jsonl --output outputs/predictions/examples.jsonl
```

**4. Pengujian Kontrak Inferensi, Batas Ambang, & Konsistensi Metrik:**
```powershell
.\.venv\Scripts\python.exe -m unittest -v tests/test_pipeline.py
```

### Contoh Hasil Inferensi (`examples/inference.jsonl` → `outputs/predictions/examples.jsonl`)

Model yang dimuat ulang di proses baru menghasilkan keluaran untuk 8 contoh sintetis (`threshold = 0.361268`):
- `{"sms": "Your library books are due tomorrow."}` → `label: "ham"`, `spam_score: 0.08581039`
- `{"sms": "CONGRATULATIONS! You have won a $500 gift voucher. Claim now at http://example.invalid/claim or call 0800-000-0000."}` → `label: "spam"`, `spam_score: 0.99079658`
- Varian huruf kecil penuh dari pesan hadiah di atas → `label: "spam"`, `spam_score: 0.99079658` (konsisten karena `lowercase=True`).
- Pengujian `tests/test_pipeline.py` turut memverifikasi aturan batas persis (`spam_score == threshold` → `spam`, `spam_score < threshold` → `ham`) serta pesan error bernomor baris untuk berkas kosong, field `sms` kosong, dan skema JSON tidak valid.

### Aplikasi Streamlit Bertema Gelap

Aplikasi web interaktif tersedia di [app.py](app.py) dengan tema gelap di [.streamlit/config.toml](.streamlit/config.toml) (`base = "dark"`).

**Perintah menjalankan aplikasi:**
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**Inventaris Halaman & Tangkapan Layar *Full-Page*:**
1. **Inferensi SMS** (`/`) — Uji prediksi pesan tunggal (termasuk preset valid & uji input kosong), unggah batch JSONL, dan tabel contoh prediksi: [outputs/screenshots/inferensi-sms.png](outputs/screenshots/inferensi-sms.png)
2. **Evaluasi & Ambang** (`/evaluasi-ambang`) — Ringkasan metrik, tabel seluruh eksperimen validasi, perbandingan baseline vs model terpilih pada `test`, dan grafik evaluasi: [outputs/screenshots/evaluasi-ambang.png](outputs/screenshots/evaluasi-ambang.png)
3. **Audit Data & Kesalahan** (`/audit-data-kesalahan`) — Audit duplikasi & template mirip, indikator permukaan, grafik keseimbangan kelas, dan tabel FP/FN tersamarkan: [outputs/screenshots/audit-data-kesalahan.png](outputs/screenshots/audit-data-kesalahan.png)

### Tautan Artefak Utama

- Entrypoint & modul: [run.py](run.py), [src/sms_spam/data.py](src/sms_spam/data.py), [src/sms_spam/features.py](src/sms_spam/features.py), [src/sms_spam/train.py](src/sms_spam/train.py), [src/sms_spam/evaluate.py](src/sms_spam/evaluate.py), [src/sms_spam/visualize.py](src/sms_spam/visualize.py), [src/sms_spam/predict.py](src/sms_spam/predict.py)
- Artefak data & konfigurasi: [outputs/data_audit.json](outputs/data_audit.json), [outputs/splits/assignments.jsonl](outputs/splits/assignments.jsonl), [outputs/splits/split_meta.json](outputs/splits/split_meta.json), [outputs/effective_config.json](outputs/effective_config.json)
- Artefak pelatihan & model: [outputs/training/experiments.csv](outputs/training/experiments.csv), [outputs/training/selection.json](outputs/training/selection.json), [outputs/models/baseline.joblib](outputs/models/baseline.joblib), [outputs/models/selected_model.joblib](outputs/models/selected_model.joblib), [outputs/models/selected_model_meta.json](outputs/models/selected_model_meta.json)
- Artefak evaluasi & inferensi: [outputs/metrics/final.json](outputs/metrics/final.json), [outputs/predictions/evaluation.jsonl](outputs/predictions/evaluation.jsonl), [examples/inference.jsonl](examples/inference.jsonl), [outputs/predictions/examples.jsonl](outputs/predictions/examples.jsonl)
- Dependensi & pengujian: [requirements.txt](requirements.txt), [tests/test_pipeline.py](tests/test_pipeline.py)
