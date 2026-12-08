import json
import sys
import time
from pathlib import Path

import numpy as np

from src.bilstm_engine import BiLSTMClassifier
from src.preprocessing import clean_text, extract_signals
from src.tokenizer import WordTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = BASE_DIR / "artifacts" / "model"


class SpamDetectorService:
    """
    Layanan inferensi portabel super-ringan (hanya membutuhkan NumPy) untuk Web App & Cloud Hosting.
    Memuat bilstm_spam_3class.npz dan tokenizer.json sekali saat startup tanpa training ulang.
    """

    def __init__(self, model_dir: Path | str = DEFAULT_MODEL_DIR):
        self.model_dir = Path(model_dir)
        config_path = self.model_dir / "model_config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Config model tidak ditemukan: {config_path}")

        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.max_len = int(self.config["max_len"])
        self.classes = {int(k): v for k, v in self.config["classes"].items()}

        model_path = self.model_dir / self.config["model_file"]
        tokenizer_path = self.model_dir / self.config["tokenizer_file"]

        t0 = time.perf_counter()
        self.model = BiLSTMClassifier.load(model_path)
        self.tokenizer = WordTokenizer.from_json(tokenizer_path.read_text(encoding="utf-8"))
        # Warmup ringan
        dummy = np.zeros((1, self.max_len), dtype=np.int32)
        self.model.predict_proba(dummy)
        self.load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    def predict(self, text: str) -> dict:
        t0 = time.perf_counter()
        cleaned = clean_text(text)
        signals = extract_signals(text)

        padded = self.tokenizer.texts_to_padded_sequences([cleaned], max_len=self.max_len)
        probs = self.model.predict_proba(padded)[0]
        label_id = int(np.argmax(probs))
        confidence = float(probs[label_id] * 100.0)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        meta = self.classes[label_id]
        prob_map = {
            self.classes[i]["key"]: round(float(probs[i] * 100.0), 2)
            for i in range(len(self.classes))
        }

        return {
            "text": text,
            "cleaned_text": cleaned,
            "label_id": label_id,
            "label_key": meta["key"],
            "label_display": meta["display"],
            "confidence": round(confidence, 2),
            "probabilities": prob_map,
            "signals": signals,
            "latency_ms": round(latency_ms, 2),
        }


SMOKE_TEST_CASES = [
    # 3 Normal (termasuk hard negative kurir & OTP resmi)
    (
        "normal",
        "Besok kelas praktikum kecerdasan buatan jadi pindah ke ruang lab komputer jam 9 pagi ya?",
    ),
    (
        "normal",
        "Permisi kak, paket atas nama Budi saya taruh di meja teras dekat pintu ya karena rumah sepi. Terima kasih.",
    ),
    (
        "normal",
        "Kode OTP login akun Anda adalah 847291. JANGAN BERIKAN kode ini kepada siapa pun termasuk pihak bank.",
    ),
    # 3 Penipuan modern (judol leetspeak, phishing APK, pinjol ilegal)
    (
        "penipuan",
        "G4C0R parah malam ini! Main sl0t modal depo 10rb via QRIS langsung m4xw1n WD kilat, klaim bonus 100% di https://zeusvip88.xyz",
    ),
    (
        "penipuan",
        "Assalamualaikum, kami mengundang Bapak/Ibu ke acara pernikahan anak kami. Mohon buka undangan digital di sini: Surat_Undangan_Resmi.apk",
    ),
    (
        "penipuan",
        "P1nj0l cepat cair 5 menit tanpa BI Checking! Limit 30jt syarat foto KTP saja langsung masuk rekening, klik bit.ly/caircepat30jt",
    ),
    # 3 Promo modern (Shopee, GoFood, Telkomsel)
    (
        "promo",
        "Shopee 12.12 Birthday Sale! Klaim Voucher Gratis Ongkir Rp0 dan Flash Sale diskon 70% khusus hari ini di aplikasi Shopee.",
    ),
    (
        "promo",
        "Lapar siang ini? Pesan GoFood pakai kode HEMAT40 dapat diskon makanan 40% s.d Rp35.000 plus potongan ongkir di aplikasi Gojek!",
    ),
    (
        "promo",
        "Telkomsel Promo Combo Sakti! Kuota 25GB 5G berlaku 30 hari cuma Rp60.000, aktifkan sekarang di MyTelkomsel atau *363#.",
    ),
]


def main():
    if len(sys.argv) > 1:
        custom_text = " ".join(sys.argv[1:])
        svc = SpamDetectorService()
        res = svc.predict(custom_text)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    total_bytes = sum(p.stat().st_size for p in DEFAULT_MODEL_DIR.glob("*") if p.is_file())
    print(f"=== COLD-START VERIFICATION (Model Dir: {DEFAULT_MODEL_DIR}) ===")
    print(f"Total ukuran artefak model : {total_bytes / (1024 * 1024):.2f} MB")

    svc = SpamDetectorService()
    print(f"Waktu load + warmup model  : {svc.load_time_ms:.2f} ms\n")

    correct = 0
    latencies = []
    for idx, (expected, msg) in enumerate(SMOKE_TEST_CASES, start=1):
        res = svc.predict(msg)
        latencies.append(res["latency_ms"])
        ok = res["label_key"] == expected
        if ok:
            correct += 1
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] #{idx} Expected={expected:8s} | Pred={res['label_key']:8s} "
            f"({res['confidence']:6.2f}%) | {res['latency_ms']:5.2f} ms"
        )
        print(f"   Pesan   : {msg}")
        print(f"   Cleaned : {res['cleaned_text']}")
        print(f"   Probs   : {res['probabilities']} | Sinyal: {res['signals']}\n")

    avg_ms = sum(latencies) / len(latencies)
    print(f"=== RINGKASAN SMOKE TEST: {correct}/{len(SMOKE_TEST_CASES)} BENAR | Rata-rata latensi: {avg_ms:.2f} ms/pesan ===")
    if correct < len(SMOKE_TEST_CASES):
        sys.exit(1)


if __name__ == "__main__":
    main()
