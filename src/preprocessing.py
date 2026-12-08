import re

# Regex pola sinyal spam/promo/scam
APK_PATTERN = re.compile(r"\b[\w.-]+\.apk\b", flags=re.IGNORECASE)
URL_PATTERN = re.compile(
    r"(?:https?://\S+|www\.\S+|"
    r"\b(?:bit\.ly|s\.id|tsel\.me|wa\.me|t\.me|tinyurl\.com|cutt\.ly|goo\.gl)/\S+|"
    r"\b[a-z0-9][a-z0-9.-]*\.(?:xyz|vip|site|online|top|link|click|co\.id|com|id|net|org)(?:/\S*)?)",
    flags=re.IGNORECASE,
)
USSD_PATTERN = re.compile(r"\*\d[\d\*]*#")
MONEY_PATTERN = re.compile(
    r"(?:\brp\.?\s*\d[\d.,]*\s*(?:rb|ribu|jt|juta|k|m)?\b|\b\d+(?:[.,]\d+)?\s*(?:rb|ribu|jt|juta)\b)",
    flags=re.IGNORECASE,
)
PERCENT_PATTERN = re.compile(r"\b\d+(?:[.,]\d+)?\s*%")
PHONE_PATTERN = re.compile(r"(?:(?:\+?62|08)\d{7,13}|\b\d{5,}\b)")

# Token campuran huruf+angka yang BUKAN leetspeak (satuan data/waktu/jaringan)
SAFE_ALNUM_PATTERN = re.compile(
    r"^(?:\d+(?:gb|mb|kb|tb|hr|hari|mnt|menit|jam|bln|thn|x|d|l|k|wib|wita|wit)|[2345]g|s\d+|a\d+|t\d+|ld\d+|jp\d+|in\d+|nama1)$",
    flags=re.IGNORECASE,
)

LEET_TRANS = str.maketrans({
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "8": "b",
})

# Kamus normalisasi singkatan SMS / WhatsApp Indonesia ringan
SLANG_MAP = {
    "yg": "yang",
    "utk": "untuk",
    "dgn": "dengan",
    "dg": "dengan",
    "dr": "dari",
    "tdk": "tidak",
    "gak": "tidak",
    "ga": "tidak",
    "gk": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "sdh": "sudah",
    "udh": "sudah",
    "blm": "belum",
    "krn": "karena",
    "tp": "tapi",
    "bs": "bisa",
    "dpt": "dapat",
    "dptkan": "dapatkan",
    "hub": "hubungi",
    "rek": "rekening",
    "tf": "transfer",
    "wd": "withdraw",
    "depo": "deposit",
    "skrg": "sekarang",
    "hrg": "harga",
    "hrga": "harga",
    "plg": "pelanggan",
    "yth": "yang terhormat",
    "krm": "kirim",
    "ktk": "ketik",
    "sblm": "sebelum",
    "dlm": "dalam",
    "bpk": "bapak",
    "tlp": "telepon",
    "telf": "telepon",
    "nmr": "nomor",
    "no": "nomor",
    "sd": "sampai",
    "sjk": "sejak",
    "vchr": "voucher",
    "disc": "diskon",
    "min": "minimal",
    "max": "maksimal",
    "hny": "hanya",
    "tkn": "tekan",
    "kpd": "kepada",
    "msh": "masih",
    "jd": "jadi",
    "jg": "juga",
    "aja": "saja",
    "km": "kamu",
    "sy": "saya",
    "aku": "saya",
}


def _has_leetspeak(text: str) -> bool:
    # Hapus dulu URL, APK, nominal uang, USSD, dan nomor telepon agar 'rp60.000' atau domain tidak dianggap leetspeak
    stripped = APK_PATTERN.sub(" ", text.lower())
    stripped = URL_PATTERN.sub(" ", stripped)
    stripped = USSD_PATTERN.sub(" ", stripped)
    stripped = MONEY_PATTERN.sub(" ", stripped)
    stripped = PERCENT_PATTERN.sub(" ", stripped)
    stripped = PHONE_PATTERN.sub(" ", stripped)

    for tok in re.findall(r"\b[a-z0-9]+\b", stripped):
        if len(tok) >= 4 and any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok):
            if not SAFE_ALNUM_PATTERN.match(tok) and not re.match(r"^(?:rp|no|rt|rw)\d+$", tok):
                if any(c in "0134578" for c in tok):
                    return True
    return False


def _normalize_leetspeak_token(tok: str) -> str:
    if len(tok) >= 4 and any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok):
        if not SAFE_ALNUM_PATTERN.match(tok):
            return tok.translate(LEET_TRANS)
    return tok


def extract_signals(text: str) -> list[str]:
    """
    Mengekstrak indikator visual/heuristik dari pesan asli untuk transparansi di Web UI.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    signals = []
    if APK_PATTERN.search(text):
        signals.append("File .APK mencurigakan")
    if URL_PATTERN.search(text):
        signals.append("Tautan / URL")
    if USSD_PATTERN.search(text):
        signals.append("Kode USSD (*...#)")
    if MONEY_PATTERN.search(text):
        signals.append("Nominal Uang (Rp/rb/jt)")
    if PERCENT_PATTERN.search(text):
        signals.append("Persentase Diskon/Bonus (%)")
    if PHONE_PATTERN.search(text):
        signals.append("Nomor Telepon / Angka Panjang")
    if _has_leetspeak(text):
        signals.append("Kata Tersamar (Leetspeak)")

    return signals


def clean_text(text: str) -> str:
    """
    Pipeline pembersihan teks terpadu (dipakai bersama oleh train_model.py dan src/predictor.py).
    Mempertahankan sinyal penting sebagai token alfabet murni agar aman dari filter Keras Tokenizer.
    """
    if not isinstance(text, str):
        return ""

    t = text.lower()

    # 1. Ganti pola penting dengan token khusus alfabet murni
    t = APK_PATTERN.sub(" apktoken ", t)
    t = URL_PATTERN.sub(" urltoken ", t)
    t = USSD_PATTERN.sub(" ussdtoken ", t)
    t = MONEY_PATTERN.sub(" moneytoken ", t)
    t = PERCENT_PATTERN.sub(" percenttoken ", t)
    t = PHONE_PATTERN.sub(" phonetoken ", t)

    # 2. Pertahankan istilah jaringan umum agar tidak hilang saat angka dibersihkan
    t = re.sub(r"\b4g\b", " empatg ", t)
    t = re.sub(r"\b5g\b", " limag ", t)

    # 3. Normalisasi kata leetspeak (mis. p1nj0l -> pinjol, sl0t -> slot, g4c0r -> gacor)
    tokens_raw = re.findall(r"[a-z0-9]+", t)
    tokens_deleet = [_normalize_leetspeak_token(tok) for tok in tokens_raw]
    t = " ".join(tokens_deleet)

    # 4. Hapus karakter selain huruf a-z dan spasi
    t = re.sub(r"[^a-z\s]", " ", t)

    # 5. Normalisasi singkatan SMS/WA Indonesia
    words = []
    for w in t.split():
        mapped = SLANG_MAP.get(w, w)
        words.extend(mapped.split())

    return " ".join(words).strip()
