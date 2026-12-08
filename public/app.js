"use strict";

const PRESETS = {
  normal_courier:
    "Permisi kak, paket atas nama Budi saya titipkan di rak sepatu teras dekat pintu ya karena rumah terlihat sepi. Terima kasih.",
  normal_otp:
    "Kode OTP login akun Anda adalah 847291. JANGAN BERIKAN kode ini kepada siapa pun termasuk pihak bank.",
  scam_apk:
    "Assalamualaikum, kami sekeluarga mengundang Bapak/Ibu hadir di acara pernikahan anak kami. Mohon buka undangan digital di sini: Surat_Undangan_Resmi.apk",
  scam_judol:
    "G4C0R malam ini! Daftar sl0t resmi depo 10rb via QRIS langsung bonus 100% pasti m4xw1n WD kilat, klik https://zeusvip88.xyz",
  scam_pinjol:
    "P1nj0l cepat cair 5 menit tanpa BI Checking! Limit hingga Rp30.000.000 syarat foto KTP saja langsung masuk rekening, klik bit.ly/caircepat30jt",
  promo_marketplace:
    "Shopee 12.12 Birthday Sale! Klaim Voucher Gratis Ongkir Rp0 dan Flash Sale diskon 70% khusus hari ini di aplikasi Shopee.",
};

const SPECIAL_TOKENS = new Set([
  "apktoken",
  "urltoken",
  "ussdtoken",
  "moneytoken",
  "percenttoken",
  "phonetoken",
]);

const CATEGORY_ICON_MAP = {
  normal: "shield-check",
  penipuan: "shield-alert",
  promo: "tag",
};

const HISTORY_KEY = "spamguard_id_history_v2";
const THEME_KEY = "spamguard_id_theme";
const MAX_HISTORY = 10;

const els = {
  html: document.documentElement,
  themeToggle: document.getElementById("themeToggle"),
  themeIcon: document.getElementById("themeIcon"),
  messageInput: document.getElementById("messageInput"),
  charCounter: document.getElementById("charCounter"),
  errorBanner: document.getElementById("errorBanner"),
  errorMessage: document.getElementById("errorMessage"),
  pasteBtn: document.getElementById("pasteBtn"),
  clearBtn: document.getElementById("clearBtn"),
  analyzeBtn: document.getElementById("analyzeBtn"),
  analyzeBtnLabel: document.getElementById("analyzeBtnLabel"),
  presetsGrid: document.getElementById("presetsGrid"),
  resultSection: document.getElementById("resultSection"),
  verdictHeader: document.getElementById("verdictHeader"),
  verdictIcon: document.getElementById("verdictIcon"),
  verdictTitle: document.getElementById("verdictTitle"),
  verdictRecommendation: document.getElementById("verdictRecommendation"),
  verdictConfidence: document.getElementById("verdictConfidence"),
  latencyValue: document.getElementById("latencyValue"),
  probNormalVal: document.getElementById("probNormalVal"),
  probNormalBar: document.getElementById("probNormalBar"),
  probPenipuanVal: document.getElementById("probPenipuanVal"),
  probPenipuanBar: document.getElementById("probPenipuanBar"),
  probPromoVal: document.getElementById("probPromoVal"),
  probPromoBar: document.getElementById("probPromoBar"),
  signalCount: document.getElementById("signalCount"),
  signalChips: document.getElementById("signalChips"),
  tokenStat: document.getElementById("tokenStat"),
  cleanedTextView: document.getElementById("cleanedTextView"),
  historySection: document.getElementById("historySection"),
  historyList: document.getElementById("historyList"),
  clearHistoryBtn: document.getElementById("clearHistoryBtn"),
  specArch: document.getElementById("specArch"),
  specParams: document.getElementById("specParams"),
  specMetrics: document.getElementById("specMetrics"),
  specDataset: document.getElementById("specDataset"),
};

function formatPct(num) {
  return Number(num || 0).toFixed(2).replace(".", ",") + "%";
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function showError(msg) {
  els.errorMessage.textContent = msg;
  els.errorBanner.hidden = false;
}

function hideError() {
  els.errorBanner.hidden = true;
}

function updateCharCounter() {
  els.charCounter.textContent = `${els.messageInput.value.length} / 4000`;
}

// ============================================================================
// Theme Persistence
// ============================================================================
function applyTheme(theme) {
  const mode = theme === "dark" ? "dark" : "light";
  els.html.setAttribute("data-theme", mode);
  els.themeIcon.setAttribute("data-icon", mode === "dark" ? "sun" : "moon");
  try {
    localStorage.setItem(THEME_KEY, mode);
  } catch (_) {}
}

function initTheme() {
  let saved = null;
  try {
    saved = localStorage.getItem(THEME_KEY);
  } catch (_) {}
  if (saved === "dark" || saved === "light") {
    applyTheme(saved);
  } else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
    applyTheme("dark");
  } else {
    applyTheme("light");
  }
}

// ============================================================================
// Sync Model Metadata Silently
// ============================================================================
async function syncModelSpecs() {
  try {
    const res = await fetch("/api/model-info");
    if (!res.ok) return;
    const info = await res.json();
    const acc = info.metrics_test?.accuracy;
    const macroF1 = info.metrics_test?.macro_f1;
    const params = info.total_parameters;
    const sizeMb = info.artifact_sizes?.model_mb;
    const totalUnique = info.dataset?.total_clean_unique;

    if (info.architecture) {
      els.specArch.textContent = info.architecture;
    }
    if (params && sizeMb) {
      els.specParams.textContent =
        `${Number(params).toLocaleString("id-ID")} parameter · ${String(sizeMb).replace(".", ",")} MB`;
    }
    if (typeof acc === "number" && typeof macroF1 === "number") {
      els.specMetrics.textContent =
        `Akurasi ${formatPct(acc * 100)} · Macro F1 ${formatPct(macroF1 * 100)} · Recall Penipuan 100%`;
    }
    if (totalUnique && info.license) {
      els.specDataset.textContent =
        `${Number(totalUnique).toLocaleString("id-ID")} pesan bersih unik (${info.license})`;
    }
  } catch (_) {
    // Fallback static copy already present in HTML
  }
}

// ============================================================================
// Render Forensic Result Dossier
// ============================================================================
function pickSignalMeta(label) {
  const low = label.toLowerCase();
  if (low.includes(".apk")) return { icon: "file-warning", risk: true };
  if (low.includes("url") || low.includes("tautan")) return { icon: "link-2", risk: true };
  if (low.includes("leetspeak")) return { icon: "alert-triangle", risk: true };
  return { icon: "activity", risk: false };
}

function setBarScale(el, pct) {
  const ratio = Math.min(1, Math.max(0, Number(pct || 0) / 100));
  el.style.transform = `scaleX(${ratio.toFixed(4)})`;
}

function renderResult(data) {
  els.resultSection.hidden = false;

  const cat = data.label_key || "normal";
  els.verdictHeader.setAttribute("data-category", cat);
  els.verdictIcon.setAttribute("data-icon", CATEGORY_ICON_MAP[cat] || "shield");
  els.verdictTitle.textContent = data.label_display || cat;
  els.verdictRecommendation.textContent = data.recommendation || "";
  els.verdictConfidence.textContent = formatPct(data.confidence);
  els.latencyValue.textContent = `${Number(data.latency_ms || 0).toFixed(2)} ms`;

  const pNorm = Number(data.probabilities?.normal || 0);
  const pScam = Number(data.probabilities?.penipuan || 0);
  const pPromo = Number(data.probabilities?.promo || 0);

  els.probNormalVal.textContent = formatPct(pNorm);
  els.probPenipuanVal.textContent = formatPct(pScam);
  els.probPromoVal.textContent = formatPct(pPromo);

  setBarScale(els.probNormalBar, pNorm);
  setBarScale(els.probPenipuanBar, pScam);
  setBarScale(els.probPromoBar, pPromo);

  const signals = Array.isArray(data.signals) ? data.signals : [];
  els.signalCount.textContent = `${signals.length} sinyal`;
  els.signalChips.innerHTML = "";

  if (signals.length === 0) {
    const cleanText = document.createElement("span");
    cleanText.className = "signal-none";
    cleanText.textContent = "Tidak ditemukan tautan, lampiran .APK, atau pola teks tersamar.";
    els.signalChips.appendChild(cleanText);
  } else {
    for (const sig of signals) {
      const meta = pickSignalMeta(sig);
      const item = document.createElement("span");
      item.className = meta.risk ? "signal-item signal-risk" : "signal-item";
      item.innerHTML =
        `<span class="icon icon-xs" data-icon="${meta.icon}" aria-hidden="true"></span>` +
        `<span>${escapeHtml(sig)}</span>`;
      els.signalChips.appendChild(item);
    }
  }

  const tokenCount = Number(data.token_count || 0);
  const maxLen = Number(data.max_len || 60);
  els.tokenStat.textContent = `${tokenCount} / ${maxLen} token`;

  const cleaned = (data.cleaned_text || "").trim();
  if (!cleaned) {
    els.cleanedTextView.textContent = "(kosong setelah normalisasi)";
  } else {
    els.cleanedTextView.innerHTML = cleaned
      .split(/\s+/)
      .map((tok) => {
        const safe = escapeHtml(tok);
        return SPECIAL_TOKENS.has(tok) ? `<span class="special-token">${safe}</span>` : safe;
      })
      .join(" ");
  }
}

// ============================================================================
// Client-Side History (Hidden until populated)
// ============================================================================
function loadHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch (_) {
    return [];
  }
}

function saveHistoryItem(data) {
  const list = loadHistory().filter((item) => item.text !== data.text);
  list.unshift({
    text: data.text,
    label_key: data.label_key,
    label_display: data.label_display,
    confidence: data.confidence,
    result: data,
    timestamp: Date.now(),
  });
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(list.slice(0, MAX_HISTORY)));
  } catch (_) {}
  renderHistory();
}

function renderHistory() {
  const items = loadHistory();
  if (items.length === 0) {
    els.historySection.hidden = true;
    els.historyList.innerHTML = "";
    return;
  }

  els.historySection.hidden = false;
  els.historyList.innerHTML = "";

  for (const item of items) {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "history-row-btn";
    btn.innerHTML =
      `<span class="history-snippet">${escapeHtml(item.text)}</span>` +
      `<span class="history-meta">` +
      `<span class="status-label-${escapeHtml(item.label_key)}">${escapeHtml(item.label_display)}</span>` +
      `<span class="history-pct mono">${formatPct(item.confidence)}</span>` +
      `</span>`;

    btn.addEventListener("click", () => {
      els.messageInput.value = item.text;
      updateCharCounter();
      hideError();
      if (item.result) {
        renderResult(item.result);
      }
      els.resultSection.scrollIntoView({ behavior: "auto", block: "nearest" });
    });

    li.appendChild(btn);
    els.historyList.appendChild(li);
  }
}

// ============================================================================
// Prediction Action
// ============================================================================
let isSubmitting = false;

async function analyzeCurrentMessage() {
  if (isSubmitting) return;

  const text = els.messageInput.value.trim();
  if (!text) {
    showError("Masukkan atau tempel teks pesan terlebih dahulu sebelum memeriksa.");
    els.messageInput.focus();
    return;
  }

  hideError();
  isSubmitting = true;
  els.analyzeBtn.disabled = true;
  els.analyzeBtnLabel.textContent = "Memeriksa...";

  try {
    const resp = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });

    const body = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const detail =
        typeof body.detail === "string"
          ? body.detail
          : "Gagal memproses pesan. Coba lagi beberapa saat.";
      showError(detail);
      return;
    }

    renderResult(body);
    saveHistoryItem(body);
  } catch (_) {
    showError("Tidak dapat terhubung ke server. Periksa koneksi internet Anda lalu coba lagi.");
  } finally {
    isSubmitting = false;
    els.analyzeBtn.disabled = false;
    els.analyzeBtnLabel.textContent = "Periksa pesan";
  }
}

// ============================================================================
// Event Bindings
// ============================================================================
els.themeToggle.addEventListener("click", () => {
  const current = els.html.getAttribute("data-theme");
  applyTheme(current === "dark" ? "light" : "dark");
});

els.messageInput.addEventListener("input", () => {
  updateCharCounter();
  if (!els.errorBanner.hidden) hideError();
});

els.messageInput.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    analyzeCurrentMessage();
  }
});

els.analyzeBtn.addEventListener("click", analyzeCurrentMessage);

els.clearBtn.addEventListener("click", () => {
  els.messageInput.value = "";
  updateCharCounter();
  hideError();
  els.messageInput.focus();
});

els.pasteBtn.addEventListener("click", async () => {
  try {
    const clipText = await navigator.clipboard.readText();
    if (clipText) {
      els.messageInput.value = clipText.slice(0, 4000);
      updateCharCounter();
      hideError();
      els.messageInput.focus();
    }
  } catch (_) {
    showError("Browser membatasi tempel otomatis. Silakan gunakan Ctrl+V pada kotak pesan.");
  }
});

els.presetsGrid.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-preset]");
  if (!btn) return;
  const key = btn.getAttribute("data-preset");
  if (!key || !PRESETS[key]) return;
  els.messageInput.value = PRESETS[key];
  updateCharCounter();
  hideError();
  analyzeCurrentMessage();
});

els.clearHistoryBtn.addEventListener("click", () => {
  try {
    localStorage.removeItem(HISTORY_KEY);
  } catch (_) {}
  renderHistory();
});

initTheme();
updateCharCounter();
renderHistory();
syncModelSpecs();
