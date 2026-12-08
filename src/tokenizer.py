import json
from collections import Counter

import numpy as np


class WordTokenizer:
    """
    Tokenizer kata mandiri (tanpa ketergantungan TensorFlow/Keras).
    Indeks 0 = <PAD>, indeks 1 = <OOV>, indeks 2..(vocab_size-1) = kosakata teratas dari data latih.
    """

    def __init__(self, vocab_size: int = 8000, max_len: int = 60, oov_token: str = "<OOV>"):
        self.vocab_size = int(vocab_size)
        self.max_len = int(max_len)
        self.oov_token = oov_token
        self.pad_index = 0
        self.oov_index = 1
        self.word_index: dict[str, int] = {oov_token: self.oov_index}
        self.word_counts: dict[str, int] = {}

    def fit_on_texts(self, texts) -> "WordTokenizer":
        counter = Counter()
        for text in texts:
            if not isinstance(text, str):
                continue
            counter.update(text.split())

        self.word_counts = dict(counter)
        # Urutkan berdasarkan frekuensi menurun, lalu alfabet agar 100% deterministik
        sorted_words = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))

        self.word_index = {self.oov_token: self.oov_index}
        next_idx = 2
        for word, _ in sorted_words:
            if word == self.oov_token:
                continue
            self.word_index[word] = next_idx
            next_idx += 1
        return self

    def texts_to_sequences(self, texts) -> list[list[int]]:
        sequences = []
        limit = self.vocab_size
        w2i = self.word_index
        oov = self.oov_index
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                sequences.append([])
                continue
            seq = []
            for w in text.split():
                idx = w2i.get(w, oov)
                if idx >= limit:
                    idx = oov
                seq.append(idx)
            sequences.append(seq)
        return sequences

    def texts_to_padded_sequences(self, texts, max_len: int | None = None) -> np.ndarray:
        ml = int(max_len or self.max_len)
        seqs = self.texts_to_sequences(texts)
        arr = np.zeros((len(seqs), ml), dtype=np.int32)
        for i, seq in enumerate(seqs):
            trunc = seq[:ml]
            if trunc:
                arr[i, : len(trunc)] = trunc
        return arr

    def to_json(self) -> str:
        payload = {
            "vocab_size": self.vocab_size,
            "max_len": self.max_len,
            "oov_token": self.oov_token,
            "pad_index": self.pad_index,
            "oov_index": self.oov_index,
            "num_unique_words": len(self.word_index),
            "word_index": self.word_index,
        }
        return json.dumps(payload, ensure_ascii=False)

    @classmethod
    def from_json(cls, json_str: str) -> "WordTokenizer":
        payload = json.loads(json_str)
        tok = cls(
            vocab_size=payload["vocab_size"],
            max_len=payload["max_len"],
            oov_token=payload.get("oov_token", "<OOV>"),
        )
        tok.word_index = {str(k): int(v) for k, v in payload["word_index"].items()}
        return tok
