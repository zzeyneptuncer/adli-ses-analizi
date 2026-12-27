"""Ses titreşimi ölçümleri: jitter, shimmer, HNR, spektral eğim ve 4-12 Hz zarf modülasyonu.

Yalan veya stres kanıtı değildir. Birleşik gösterge elle seçilmiş ağırlıklar kullanır ve gerçek stres ölçümüyle
doğrulanmamıştır. Ölçülemeyen değer için varsayılan sayı üretilmez, None döner.
"""
from __future__ import annotations

import librosa
import numpy as np
from scipy import signal

from . import config as C


MIN_VOICED_FRAMES = 5   # bundan az sesli çerçevede titreşim ölçümü verilmez


def extract_vsa_features(y: np.ndarray, sr: int = C.SAMPLE_RATE) -> dict:
    """Sesli çerçevelerde ölçüm yapar; yeterli sesli çerçeve yoksa ilgili değer None olur."""
    if len(y) < int(0.15 * sr) or float(np.max(np.abs(y))) < 1e-5:
        return dict.fromkeys(("jitter_pct", "shimmer_pct", "hnr_db", "vocal_tension_db",
                              "micro_tremor_index", "vsa_polygraph_score"))

    yt, _ = librosa.effects.trim(y.astype(np.float32), top_db=20)
    core = yt.astype(np.float64) if len(yt) >= int(0.20 * sr) else y.astype(np.float64)
    core = core / (np.max(np.abs(core)) + 1e-12)

    # 1) Yalnızca yüksek periyodisiteli (gerçek ünlü/sesli) çerçevelerde Jitter, Shimmer ve HNR
    sos = signal.butter(3, [80.0, 380.0], btype="bandpass", fs=sr, output="sos")
    glottal = signal.sosfiltfilt(sos, core)

    frame_len = int(0.045 * sr)
    hop_len = int(0.020 * sr)
    lag_min, lag_max = int(sr / 380.0), int(sr / 75.0)
    frame_energy_thr = 0.08 * float(np.mean(core ** 2)) * frame_len

    j_list, s_list, hnr_vals, f0_track = [], [], [], []
    for start in range(0, max(1, len(core) - frame_len), hop_len):
        fr = core[start: start + frame_len]
        if float(np.dot(fr, fr)) < frame_energy_thr:
            continue
        fr0 = fr - np.mean(fr)
        ac = np.correlate(fr0, fr0, mode="full")[frame_len - 1:]
        if ac[0] <= 1e-9 or len(ac) <= lag_max:
            continue
        best_lag = lag_min + int(np.argmax(ac[lag_min:lag_max]))
        r_max = float(ac[best_lag] / ac[0])
        if r_max < 0.55:
            continue   # sessiz / sürtünmeli ünsüz çerçeveleri atla
        r_c = float(np.clip(r_max, 0.05, 0.995))
        hnr_vals.append(10.0 * np.log10(r_c / (1.0 - r_c)))
        f0_track.append(sr / best_lag)

        g_fr = glottal[start: start + frame_len]
        min_d = max(int(best_lag * 0.72), lag_min)
        pks, props = signal.find_peaks(g_fr, distance=min_d, height=0.25 * float(np.max(g_fr) + 1e-9))
        if len(pks) >= 4:
            T = np.diff(pks).astype(np.float64)
            A = props["peak_heights"].astype(np.float64)
            if np.max(T) / max(np.min(T), 1.0) < 1.25:
                j_list.append(float(np.mean(np.abs(np.diff(T))) / (np.mean(T) + 1e-9)) * 100.0)
                s_list.append(float(np.mean(np.abs(np.diff(A))) / (np.mean(A[1:]) + 1e-9)) * 100.0)

    measurable = len(j_list) >= MIN_VOICED_FRAMES
    jitter_pct = float(np.median(j_list)) if measurable else None
    shimmer_pct = float(np.median(s_list)) if measurable else None
    hnr_db = float(np.mean(hnr_vals)) if len(hnr_vals) >= MIN_VOICED_FRAMES else None
    f0_span_hz = float(np.percentile(f0_track, 90) - np.percentile(f0_track, 10)) if f0_track else 0.0

    # 2) Vokal Kord Gerginliği (Lombard / Otonom Gerginlik Spektral Eğimi: 1000-3400 Hz vs 120-1000 Hz)
    freqs, psd_s = signal.welch(core, fs=sr, nperseg=min(512, len(core)))
    e_lo = float(np.mean(psd_s[(freqs >= 120.0) & (freqs < 1000.0)]) + 1e-12)
    e_hi = float(np.mean(psd_s[(freqs >= 1000.0) & (freqs <= 3400.0)]) + 1e-12)
    tension_db = float(10.0 * np.log10(e_hi / e_lo))

    # 3) 4-12 Hz Otonom Sinir Sistemi Vokal Mikro-Titreme Modülasyonu
    env = np.abs(signal.hilbert(glottal))
    step = max(1, sr // 100)
    env_ds = signal.resample_poly(env, 1, step)
    fs_env = sr / step
    if len(env_ds) >= 24:
        fe, pe = signal.welch(env_ds - np.mean(env_ds), fs=fs_env, nperseg=min(64, len(env_ds)))
        tr_b = (fe >= 4.0) & (fe <= 12.0)
        tot_b = (fe >= 1.0) & (fe <= 25.0)
        tremor_ratio = float(np.sum(pe[tr_b]) / (np.sum(pe[tot_b]) + 1e-12))
    else:
        tremor_ratio = None

    # 4) Birleşik gösterge (0..100). Kayıt seviyesi bilerek katılmaz: mikrofon kazancı stres değildir.
    t_tension = np.clip((tension_db + 26.0) / 18.0, 0.0, 1.0)
    t_f0 = np.clip((f0_span_hz - 15.0) / 130.0, 0.0, 1.0)
    vsa_score = None
    if measurable:
        t_jit = np.clip((jitter_pct - 0.5) / 3.0, 0.0, 1.0)
        t_shim = np.clip((shimmer_pct - 2.5) / 12.0, 0.0, 1.0)
        vsa_score = float((0.40 * t_tension + 0.30 * t_f0 + 0.15 * t_jit + 0.15 * t_shim) * 100.0)

    def rnd(v, digits):
        return None if v is None else round(v, digits)

    return {
        "jitter_pct": rnd(jitter_pct, 2),
        "shimmer_pct": rnd(shimmer_pct, 2),
        "hnr_db": rnd(hnr_db, 2),
        "vocal_tension_db": rnd(tension_db, 2),
        "micro_tremor_index": rnd(tremor_ratio, 3),
        "vsa_polygraph_score": rnd(vsa_score, 1),
    }
