# SpamGuard ID — Bi-LSTM Spam Detector (3 Kategori)

Model dan aplikasi web dikembangkan oleh **Noval Aditya**.

Aplikasi web deteksi pesan SMS dan WhatsApp berbahasa Indonesia berbasis **Bidirectional LSTM (Bi-LSTM)** yang mengklasifikasikan pesan ke dalam 3 kategori:

1. **Aman / Normal** — Pesan personal, pekerjaan, kampus, kurir asli, atau notifikasi transaksi/OTP resmi.
2. **Penipuan / Scam** — Judi online (termasuk *leetspeak* seperti `sl0t`/`g4c0r`), pinjol ilegal (`p1nj0l`), phishing lampiran `.APK`, pemalsuan tarif bank, hingga tawaran kerja paruh waktu fiktif.
3. **Promo** — Penawaran diskon resmi marketplace, layanan pesan-antar makanan, operator seluler, dan ritel.

---

## Ringkasan Teknis & Performa Model

- **Arsitektur**: `Embedding(96, mask_zero) -> Bi-LSTM(64x2 + Masked Mean Pooling) -> Dense(64, ReLU) -> Softmax(3)`
- **Total Parameter**: `496.515` parameter (`1,82 MB` artefak portabel di `artifacts/model/`)
- **Runtime Produksi**: Pure Vectorized NumPy Bi-LSTM (tanpa ketergantungan TensorFlow >1 GB), sangat ringan untuk Vercel Free Tier (`< 2 ms/pesan`).
- **Dataset**: `1.546` pesan unik (korpus SMS Bahasa Indonesia CC BY-SA 4.0 oleh Rahmi & Wibisono + 404 suplemen pesan WhatsApp/SMS modern Indonesia).
- **Evaluasi Held-Out Test Set (231 pesan unseen)**:
  - Overall Accuracy: **93,51%** (`Classic`: 92,98%, `Modern`: 95,00%)
  - Macro F1-Score: **93,18%**
  - Recall Penipuan / Scam: **100,00%**

---

## Struktur Proyek

```text
.
├── api/
│   └── index.py                  # FastAPI entrypoint (Vercel Serverless + local server)
├── artifacts/
│   └── model/
│       ├── bilstm_spam_3class.npz # Bobot Bi-LSTM terkompresi (1,76 MB)
│       ├── tokenizer.json         # Kamus kosakata (63,9 KB)
│       └── model_config.json      # Metadata & metrik model
├── public/
│   ├── index.html                # Antarmuka web minimalis modern
│   ├── styles.css                # Desain flat solid (tanpa gradasi/ungu)
│   ├── app.js                    # Logika frontend, preset uji, riwayat lokal
│   └── icons/                    # Ikon SVG eksternal (Lucide Static)
├── src/
│   ├── preprocessing.py          # Pembersihan teks, leetspeak, ekstraksi sinyal
│   ├── tokenizer.py              # Tokenizer kata mandiri
│   ├── bilstm_engine.py          # Mesin Bi-LSTM & BPTT berbasis NumPy
│   └── predictor.py              # Layanan inferensi SpamDetectorService
├── requirements.txt              # Dependensi ramping untuk Vercel (fastapi, uvicorn, numpy)
├── vercel.json                   # Konfigurasi routing & header Vercel
├── .vercelignore                 # Mengecualikan file training dari bundle Vercel
└── .gitignore                    # Mengecualikan .venv & cache dari GitHub
```


---

## Lisensi & Atribusi Dataset
Dataset dasar SMS Spam Bahasa Indonesia menggunakan lisensi **Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0)**:
> Rahmi, F. and Wibisono, Y. (2016). *Aplikasi SMS Spam Filtering pada Android menggunakan Naive Bayes*.
