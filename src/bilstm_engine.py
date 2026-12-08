"""
Pure Vectorized NumPy Bidirectional LSTM (Bi-LSTM) Deep Learning Engine.

Arsitektur:
    Input (B, T) -> Embedding(vocab_size, embed_dim, mask_zero=True)
                 -> Embedding Dropout
                 -> Bidirectional(LSTM(units=H)) dengan Exact Zero-Padding Masking
                 -> Concat([h_fwd_last, h_bwd_last, masked_mean_fwd, masked_mean_bwd]) -> (B, 4*H)
                 -> Dropout -> Dense(hidden_dim, ReLU) -> Dropout -> Dense(num_classes, Softmax)

Dilatih menggunakan Exact Analytical Backpropagation Through Time (BPTT) + Adam + Gradient Clipping.
"""

from pathlib import Path

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def _glorot_uniform(rng: np.random.Generator, shape: tuple[int, ...], dtype) -> np.ndarray:
    fan_in, fan_out = shape[0], shape[1]
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=shape).astype(dtype)


def _orthogonal_lstm_wh(rng: np.random.Generator, units: int, dtype) -> np.ndarray:
    blocks = []
    for _ in range(4):
        mat = rng.standard_normal((units, units))
        q, r = np.linalg.qr(mat)
        d = np.sign(np.diag(r))
        d[d == 0] = 1.0
        blocks.append((q * d).astype(dtype))
    return np.concatenate(blocks, axis=1)


class BiLSTMClassifier:
    def __init__(
        self,
        vocab_size: int = 8000,
        embed_dim: int = 96,
        lstm_units: int = 64,
        hidden_dim: int = 64,
        num_classes: int = 3,
        dropout_emb: float = 0.15,
        dropout_lstm: float = 0.25,
        dropout_dense: float = 0.30,
        weight_decay: float = 1e-4,
        seed: int = 42,
        dtype=np.float32,
    ):
        self.vocab_size = int(vocab_size)
        self.embed_dim = int(embed_dim)
        self.lstm_units = int(lstm_units)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.dropout_emb = float(dropout_emb)
        self.dropout_lstm = float(dropout_lstm)
        self.dropout_dense = float(dropout_dense)
        self.weight_decay = float(weight_decay)
        self.dtype = dtype
        self.rng = np.random.default_rng(seed)

        D = self.embed_dim
        H = self.lstm_units
        HD = self.hidden_dim
        C = self.num_classes

        # Parameter jaringan
        emb = self.rng.normal(0.0, 0.05, size=(self.vocab_size, D)).astype(dtype)
        emb[0] = 0.0  # <PAD> token tetap vektor nol

        fwd_b = np.zeros((4 * H,), dtype=dtype)
        fwd_b[H : 2 * H] = 1.0  # unit_forget_bias=True
        bwd_b = np.zeros((4 * H,), dtype=dtype)
        bwd_b[H : 2 * H] = 1.0

        self.params: dict[str, np.ndarray] = {
            "emb": emb,
            "fwd_Wx": _glorot_uniform(self.rng, (D, 4 * H), dtype),
            "fwd_Wh": _orthogonal_lstm_wh(self.rng, H, dtype),
            "fwd_b": fwd_b,
            "bwd_Wx": _glorot_uniform(self.rng, (D, 4 * H), dtype),
            "bwd_Wh": _orthogonal_lstm_wh(self.rng, H, dtype),
            "bwd_b": bwd_b,
            "W_d1": _glorot_uniform(self.rng, (4 * H, HD), dtype),
            "b_d1": np.zeros((HD,), dtype=dtype),
            "W_d2": _glorot_uniform(self.rng, (HD, C), dtype),
            "b_d2": np.zeros((C,), dtype=dtype),
        }

        # Bobot yang dikenai regularisasi L2
        self._l2_keys = ("fwd_Wx", "fwd_Wh", "bwd_Wx", "bwd_Wh", "W_d1", "W_d2")

        # State Adam Optimizer
        self._adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_t = 0

    def count_parameters(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def get_weights_copy(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}

    def set_weights(self, weights: dict[str, np.ndarray]) -> None:
        for k in self.params:
            self.params[k] = weights[k].astype(self.dtype, copy=True)

    def _lstm_forward(
        self,
        X_emb: np.ndarray,
        mask: np.ndarray,
        W_x: np.ndarray,
        W_h: np.ndarray,
        b: np.ndarray,
    ):
        """
        Forward pass satu arah LSTM dengan exact zero-padding masking.
        X_emb: (B, T, D), mask: (B, T) bernilai 1.0 (valid) atau 0.0 (pad).
        """
        B, T, _ = X_emb.shape
        H = self.lstm_units
        dtype = self.dtype

        # Proyeksikan seluruh langkah waktu sekaligus via 1 panggilan BLAS
        X_proj = X_emb @ W_x + b  # (B, T, 4*H)

        H_seq = np.zeros((B, T, H), dtype=dtype)
        h_prev_all = np.zeros((B, T, H), dtype=dtype)
        c_prev_all = np.zeros((B, T, H), dtype=dtype)
        i_all = np.zeros((B, T, H), dtype=dtype)
        f_all = np.zeros((B, T, H), dtype=dtype)
        g_all = np.zeros((B, T, H), dtype=dtype)
        o_all = np.zeros((B, T, H), dtype=dtype)
        tanh_c_all = np.zeros((B, T, H), dtype=dtype)

        h = np.zeros((B, H), dtype=dtype)
        c = np.zeros((B, H), dtype=dtype)

        for t in range(T):
            m = mask[:, t : t + 1]
            h_prev_all[:, t, :] = h
            c_prev_all[:, t, :] = c

            z = X_proj[:, t, :] + h @ W_h
            i = _sigmoid(z[:, 0:H])
            f = _sigmoid(z[:, H : 2 * H])
            g = np.tanh(z[:, 2 * H : 3 * H])
            o = _sigmoid(z[:, 3 * H : 4 * H])

            c_tilde = f * c + i * g
            tanh_c = np.tanh(c_tilde)
            h_tilde = o * tanh_c

            c = m * c_tilde + (1.0 - m) * c
            h = m * h_tilde + (1.0 - m) * h

            i_all[:, t, :] = i
            f_all[:, t, :] = f
            g_all[:, t, :] = g
            o_all[:, t, :] = o
            tanh_c_all[:, t, :] = tanh_c
            H_seq[:, t, :] = h

        cache = (X_emb, mask, W_x, W_h, h_prev_all, c_prev_all, i_all, f_all, g_all, o_all, tanh_c_all)
        return H_seq, cache

    def _lstm_backward(self, dH_seq: np.ndarray, cache):
        """
        Exact analytical Backpropagation Through Time (BPTT) untuk masked LSTM.
        """
        X_emb, mask, W_x, W_h, h_prev_all, c_prev_all, i_all, f_all, g_all, o_all, tanh_c_all = cache
        B, T, D = X_emb.shape
        H = self.lstm_units
        dtype = self.dtype

        dZ = np.zeros((B, T, 4 * H), dtype=dtype)
        dW_h = np.zeros_like(W_h)
        dh_next = np.zeros((B, H), dtype=dtype)
        dc_next = np.zeros((B, H), dtype=dtype)

        for t in range(T - 1, -1, -1):
            m = mask[:, t : t + 1]
            dh = dh_next + dH_seq[:, t, :]
            dc = dc_next

            dh_tilde = dh * m
            dh_prev_pass = dh * (1.0 - m)

            tanh_c = tanh_c_all[:, t, :]
            o = o_all[:, t, :]
            i = i_all[:, t, :]
            f = f_all[:, t, :]
            g = g_all[:, t, :]
            h_prev = h_prev_all[:, t, :]
            c_prev = c_prev_all[:, t, :]

            do = dh_tilde * tanh_c
            dc_tilde = dc * m + dh_tilde * o * (1.0 - tanh_c * tanh_c)
            dc_prev_pass = dc * (1.0 - m)

            df = dc_tilde * c_prev
            dc_prev = dc_prev_pass + dc_tilde * f
            di = dc_tilde * g
            dg = dc_tilde * i

            dzi = di * i * (1.0 - i)
            dzf = df * f * (1.0 - f)
            dzg = dg * (1.0 - g * g)
            dzo = do * o * (1.0 - o)

            dz = np.concatenate([dzi, dzf, dzg, dzo], axis=1)
            dZ[:, t, :] = dz
            dW_h += h_prev.T @ dz
            dh_next = dh_prev_pass + dz @ W_h.T
            dc_next = dc_prev

        # Hitung dW_x, db, dan dX_emb sekaligus di luar loop waktu (1 panggilan BLAS)
        dZ_flat = dZ.reshape(B * T, 4 * H)
        X_flat = X_emb.reshape(B * T, D)
        dW_x = X_flat.T @ dZ_flat
        db = np.sum(dZ_flat, axis=0)
        dX_emb = (dZ_flat @ W_x.T).reshape(B, T, D)
        return dX_emb, dW_x, dW_h, db

    def _apply_dropout(self, x: np.ndarray, rate: float, training: bool):
        if not training or rate <= 0.0:
            return x, None
        keep = 1.0 - rate
        dmask = (self.rng.random(x.shape) < keep).astype(self.dtype) / self.dtype(keep)
        return x * dmask, dmask

    def forward(self, X_ids: np.ndarray, training: bool = False):
        """
        Forward pass lengkap dari token IDs (B, T) hingga probabilitas Softmax (B, C).
        """
        # Pangkas panjang batch hingga token non-pad terjauh agar komputasi jauh lebih cepat
        mask_full = X_ids != 0
        non_zero_cols = np.where(mask_full.any(axis=0))[0]
        T_eff = int(non_zero_cols[-1] + 1) if len(non_zero_cols) > 0 else 1

        X_trim = X_ids[:, :T_eff]
        mask = (X_trim != 0).astype(self.dtype)  # (B, T_eff)

        # 1. Embedding Lookup + Dropout
        X_emb_raw = self.params["emb"][X_trim]  # (B, T_eff, D)
        X_emb, dmask_emb = self._apply_dropout(X_emb_raw, self.dropout_emb, training)

        # 2. Forward & Backward LSTM
        H_fwd, cache_fwd = self._lstm_forward(
            X_emb, mask, self.params["fwd_Wx"], self.params["fwd_Wh"], self.params["fwd_b"]
        )

        X_emb_rev = X_emb[:, ::-1, :]
        mask_rev = mask[:, ::-1]
        H_bwd_rev, cache_bwd = self._lstm_forward(
            X_emb_rev, mask_rev, self.params["bwd_Wx"], self.params["bwd_Wh"], self.params["bwd_b"]
        )
        H_bwd = H_bwd_rev[:, ::-1, :]

        # 3. Gabungkan Final States + Masked Mean Pooling
        h_fwd_last = H_fwd[:, -1, :]
        h_bwd_last = H_bwd[:, 0, :]
        valid_counts = np.maximum(np.sum(mask, axis=1, keepdims=True), self.dtype(1.0))  # (B, 1)
        mean_fwd = np.sum(H_fwd * mask[:, :, None], axis=1) / valid_counts
        mean_bwd = np.sum(H_bwd * mask[:, :, None], axis=1) / valid_counts

        feat_raw = np.concatenate([h_fwd_last, h_bwd_last, mean_fwd, mean_bwd], axis=1)  # (B, 4*H)
        feat, dmask_lstm = self._apply_dropout(feat_raw, self.dropout_lstm, training)

        # 4. Dense Hidden (ReLU) + Dropout + Output (Softmax)
        z1 = feat @ self.params["W_d1"] + self.params["b_d1"]
        a1_raw = np.maximum(z1, self.dtype(0.0))
        a1, dmask_dense = self._apply_dropout(a1_raw, self.dropout_dense, training)

        logits = a1 @ self.params["W_d2"] + self.params["b_d2"]
        probs = _softmax(logits)

        cache = (
            X_trim,
            mask,
            valid_counts,
            dmask_emb,
            cache_fwd,
            cache_bwd,
            dmask_lstm,
            feat,
            z1,
            dmask_dense,
            a1,
            probs,
        )
        return probs, cache

    def compute_loss_and_grads(
        self,
        X_ids: np.ndarray,
        y: np.ndarray,
        sample_weights: np.ndarray | None = None,
        training: bool = True,
    ):
        B = X_ids.shape[0]
        H = self.lstm_units
        probs, cache = self.forward(X_ids, training=training)
        (
            X_trim,
            mask,
            valid_counts,
            dmask_emb,
            cache_fwd,
            cache_bwd,
            dmask_lstm,
            feat,
            z1,
            dmask_dense,
            a1,
            _,
        ) = cache

        if sample_weights is None:
            w = np.ones((B,), dtype=self.dtype)
        else:
            w = sample_weights.astype(self.dtype)
        w_sum = np.sum(w)

        eps = self.dtype(1e-12)
        true_probs = np.clip(probs[np.arange(B), y], eps, self.dtype(1.0))
        ce_loss = -np.sum(w * np.log(true_probs)) / w_sum

        l2_loss = self.dtype(0.0)
        if self.weight_decay > 0.0:
            for k in self._l2_keys:
                l2_loss += self.dtype(0.5 * self.weight_decay) * np.sum(self.params[k] * self.params[k])
        total_loss = float(ce_loss + l2_loss)

        # Backward pass: Softmax + Cross-Entropy
        dlogits = probs.copy()
        dlogits[np.arange(B), y] -= self.dtype(1.0)
        dlogits *= (w / w_sum)[:, None]

        # Dense 2
        dW_d2 = a1.T @ dlogits
        db_d2 = np.sum(dlogits, axis=0)
        da1 = dlogits @ self.params["W_d2"].T
        if dmask_dense is not None:
            da1 = da1 * dmask_dense

        # ReLU + Dense 1
        dz1 = da1 * (z1 > 0).astype(self.dtype)
        dW_d1 = feat.T @ dz1
        db_d1 = np.sum(dz1, axis=0)
        dfeat = dz1 @ self.params["W_d1"].T
        if dmask_lstm is not None:
            dfeat = dfeat * dmask_lstm

        # Pecah gradien fitur gabungan -> dH_fwd & dH_bwd
        d_hf_last = dfeat[:, 0:H]
        d_hb_last = dfeat[:, H : 2 * H]
        d_mf = dfeat[:, 2 * H : 3 * H]
        d_mb = dfeat[:, 3 * H : 4 * H]

        dH_fwd = (d_mf / valid_counts)[:, None, :] * mask[:, :, None]
        dH_fwd[:, -1, :] += d_hf_last

        dH_bwd = (d_mb / valid_counts)[:, None, :] * mask[:, :, None]
        dH_bwd[:, 0, :] += d_hb_last

        # BPTT Forward & Backward LSTM
        dX_emb_fwd, dfwd_Wx, dfwd_Wh, dfwd_b = self._lstm_backward(dH_fwd, cache_fwd)
        dX_emb_bwd_rev, dbwd_Wx, dbwd_Wh, dbwd_b = self._lstm_backward(dH_bwd[:, ::-1, :], cache_bwd)
        dX_emb_bwd = dX_emb_bwd_rev[:, ::-1, :]

        dX_emb = dX_emb_fwd + dX_emb_bwd
        if dmask_emb is not None:
            dX_emb = dX_emb * dmask_emb

        # Scatter-add ke tabel Embedding (paksa gradien indeks 0 <PAD> tetap 0)
        demb = np.zeros_like(self.params["emb"])
        np.add.at(demb, X_trim, dX_emb)
        demb[0] = 0.0

        grads = {
            "emb": demb,
            "fwd_Wx": dfwd_Wx,
            "fwd_Wh": dfwd_Wh,
            "fwd_b": dfwd_b,
            "bwd_Wx": dbwd_Wx,
            "bwd_Wh": dbwd_Wh,
            "bwd_b": dbwd_b,
            "W_d1": dW_d1,
            "b_d1": db_d1,
            "W_d2": dW_d2,
            "b_d2": db_d2,
        }

        if self.weight_decay > 0.0:
            wd = self.dtype(self.weight_decay)
            for k in self._l2_keys:
                grads[k] = grads[k] + wd * self.params[k]

        return total_loss, probs, grads

    def adam_step(
        self,
        grads: dict[str, np.ndarray],
        lr: float = 2.5e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-7,
        clip_norm: float = 1.0,
    ) -> None:
        # Global gradient norm clipping
        if clip_norm is not None and clip_norm > 0.0:
            total_sq = sum(float(np.sum(g * g)) for g in grads.values())
            global_norm = np.sqrt(total_sq)
            if global_norm > clip_norm:
                scale = self.dtype(clip_norm / (global_norm + 1e-12))
                for k in grads:
                    grads[k] = grads[k] * scale

        self._adam_t += 1
        t = self._adam_t
        b1 = self.dtype(beta1)
        b2 = self.dtype(beta2)
        lr_t = self.dtype(lr * np.sqrt(1.0 - beta2**t) / (1.0 - beta1**t))
        eps_t = self.dtype(eps)

        for k, g in grads.items():
            m = self._adam_m[k] = b1 * self._adam_m[k] + (self.dtype(1.0) - b1) * g
            v = self._adam_v[k] = b2 * self._adam_v[k] + (self.dtype(1.0) - b2) * (g * g)
            self.params[k] -= lr_t * m / (np.sqrt(v) + eps_t)

        # Jaga vektor <PAD> tetap nol
        self.params["emb"][0] = 0.0

    def predict_proba(self, X_ids: np.ndarray, batch_size: int = 128) -> np.ndarray:
        N = X_ids.shape[0]
        if N <= batch_size:
            probs, _ = self.forward(X_ids, training=False)
            return probs
        chunks = []
        for start in range(0, N, batch_size):
            p, _ = self.forward(X_ids[start : start + batch_size], training=False)
            chunks.append(p)
        return np.vstack(chunks)

    def evaluate(self, X_ids: np.ndarray, y: np.ndarray, sample_weights: np.ndarray | None = None) -> tuple[float, float]:
        probs = self.predict_proba(X_ids)
        B = len(y)
        w = np.ones((B,), dtype=self.dtype) if sample_weights is None else sample_weights.astype(self.dtype)
        eps = self.dtype(1e-12)
        true_probs = np.clip(probs[np.arange(B), y], eps, self.dtype(1.0))
        loss = float(-np.sum(w * np.log(true_probs)) / np.sum(w))
        preds = np.argmax(probs, axis=1)
        acc = float(np.mean(preds == y))
        return loss, acc

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = np.array(
            [self.vocab_size, self.embed_dim, self.lstm_units, self.hidden_dim, self.num_classes],
            dtype=np.int32,
        )
        np.savez_compressed(path, _meta=meta, **self.params)

    @classmethod
    def load(cls, path: Path | str) -> "BiLSTMClassifier":
        data = np.load(Path(path))
        meta = data["_meta"]
        model = cls(
            vocab_size=int(meta[0]),
            embed_dim=int(meta[1]),
            lstm_units=int(meta[2]),
            hidden_dim=int(meta[3]),
            num_classes=int(meta[4]),
            dropout_emb=0.0,
            dropout_lstm=0.0,
            dropout_dense=0.0,
            weight_decay=0.0,
        )
        for k in model.params:
            model.params[k] = data[k].astype(np.float32)
        return model


def verify_gradients() -> float:
    """
    Verifikasi matematis exact BPTT gradients terhadap central finite-difference dalam float64.
    Mengembalikan max relative error lintas seluruh parameter jaringan.
    """
    model = BiLSTMClassifier(
        vocab_size=12,
        embed_dim=5,
        lstm_units=4,
        hidden_dim=6,
        num_classes=3,
        dropout_emb=0.0,
        dropout_lstm=0.0,
        dropout_dense=0.0,
        weight_decay=1e-3,
        seed=123,
        dtype=np.float64,
    )
    # Batch dengan panjang padding bervariasi (termasuk nol padding di akhir)
    X = np.array(
        [
            [2, 5, 7, 0, 0],
            [3, 4, 6, 8, 9],
            [1, 10, 0, 0, 0],
        ],
        dtype=np.int32,
    )
    y = np.array([0, 1, 2], dtype=np.int32)
    sw = np.array([1.2, 0.8, 1.5], dtype=np.float64)

    loss, _, grads = model.compute_loss_and_grads(X, y, sample_weights=sw, training=False)
    print(f"[GRAD CHECK] Initial loss (float64): {loss:.6f}")

    eps = 1e-5  # Optimal central-difference step untuk float64 (~eps_mach^(1/3))
    max_rel_err = 0.0
    max_abs_err = 0.0
    rng = np.random.default_rng(7)

    for name, param in model.params.items():
        # Uji hingga 12 elemen acak per tensor parameter (hindari indeks emb[0] yang di-zero)
        flat_size = param.size
        indices = rng.choice(flat_size, size=min(12, flat_size), replace=False)
        param_max_err = 0.0
        for flat_idx in indices:
            multi_idx = np.unravel_index(flat_idx, param.shape)
            if name == "emb" and multi_idx[0] == 0:
                continue
            orig_val = param[multi_idx]

            param[multi_idx] = orig_val + eps
            loss_plus, _, _ = model.compute_loss_and_grads(X, y, sample_weights=sw, training=False)

            param[multi_idx] = orig_val - eps
            loss_minus, _, _ = model.compute_loss_and_grads(X, y, sample_weights=sw, training=False)

            param[multi_idx] = orig_val

            num_grad = (loss_plus - loss_minus) / (2.0 * eps)
            ana_grad = grads[name][multi_idx]
            abs_err = abs(num_grad - ana_grad)
            denom = max(1e-6, abs(num_grad) + abs(ana_grad))
            rel_err = abs_err / denom
            param_max_err = max(param_max_err, rel_err)
            max_rel_err = max(max_rel_err, rel_err)
            max_abs_err = max(max_abs_err, abs_err)

        print(f"  - {name:8s} {str(param.shape):12s}: max_rel_err = {param_max_err:.3e}")

    print(f"[GRAD CHECK] Overall max_rel_err = {max_rel_err:.3e} | max_abs_err = {max_abs_err:.3e}")
    assert max_rel_err < 1e-5, f"Gradient check FAILED! max_rel_err={max_rel_err}"
    print("[GRAD CHECK] PASSED (< 1e-5) — BPTT 100% terverifikasi secara matematis!")
    return max_rel_err


if __name__ == "__main__":
    verify_gradients()
