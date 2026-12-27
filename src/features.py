"""Akustik ve prosodik öznitelik çıkarımı (Mel-spektrogram, vokal efor, MFCC, pitch, ZCR)."""
from __future__ import annotations

import numpy as np
import librosa

from . import config as C


def load_audio(path, sr: int = C.SAMPLE_RATE) -> np.ndarray:
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float32)


def rms_db(y: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-10))


def peak_normalize(y: np.ndarray, peak: float = 0.95) -> np.ndarray:
    m = np.max(np.abs(y))
    return (y / m * peak).astype(np.float32) if m > 1e-6 else y


def fix_length(y: np.ndarray, sr: int = C.SAMPLE_RATE, seconds: float = C.WINDOW_SEC,
               trim: bool = True) -> np.ndarray:
    """Baş/son sessizliği kırpar, ardından ortadan kesip/doldurarak sabit uzunluk verir."""
    if trim:
        y_trimmed, _ = librosa.effects.trim(y, top_db=30)
        if len(y_trimmed) >= int(0.25 * sr):
            y = y_trimmed
    target = int(sr * seconds)
    if len(y) >= target:
        start = (len(y) - target) // 2
        return y[start:start + target]
    pad = target - len(y)
    return np.pad(y, (pad // 2, pad - pad // 2))


def log_mel(y: np.ndarray, sr: int = C.SAMPLE_RATE) -> np.ndarray:
    """(N_MELS, çerçeve) boyutunda log-Mel spektrogram (dB)."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=C.N_FFT, hop_length=C.HOP_LENGTH, win_length=C.WIN_LENGTH,
        n_mels=C.N_MELS, fmin=C.FMIN, fmax=C.FMAX, power=2.0)
    return librosa.power_to_db(mel, ref=1.0, top_db=None).clip(min=-100.0).astype(np.float32)


def extract_mel_and_prosodic(
    y_raw: np.ndarray,
    sr: int = C.SAMPLE_RATE,
    ref_rms_db: float | None = None,
    precomputed_voiced_f0: tuple[np.ndarray, int] | None = None,
    y_loudness_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize öncesi enerji dinamiklerini koruyarak log-Mel + 105 boyutlu prosodik vektör üretir."""
    y_norm = peak_normalize(y_raw)
    y_env = y_loudness_ref if y_loudness_ref is not None else y_raw

    # 1) Ham ses yüksekliği ve zarf dinamikleri (6 boyut)
    raw_level_db = rms_db(y_env)
    if ref_rms_db is not None:
        # Uzun kayıtlarda kaydın ortalama seviyesine göre bağıl enerji düzeltmesi (-22 dB referans)
        raw_level_db = raw_level_db - ref_rms_db - 22.0
    raw_peak_db = float(20 * np.log10(np.max(np.abs(y_env)) + 1e-10))
    rms_frames = librosa.feature.rms(y=y_env, frame_length=C.WIN_LENGTH, hop_length=C.HOP_LENGTH)[0]
    env_db = 20.0 * np.log10(rms_frames + 1e-8)
    loudness_feats = np.array([
        raw_level_db,
        raw_peak_db,
        float(np.mean(env_db)),
        float(np.std(env_db)),
        float(np.percentile(env_db, 90) - np.percentile(env_db, 10)),
        float(np.max(env_db) - np.mean(env_db)),
    ], dtype=np.float32)

    # 2) Tek STFT üzerinden Mel + spektral vokal efor / eğim (12 boyut)
    D = librosa.stft(y_norm, n_fft=C.N_FFT, hop_length=C.HOP_LENGTH, win_length=C.WIN_LENGTH)
    S_pow = (np.abs(D) ** 2).astype(np.float32)
    mel_pow = librosa.feature.melspectrogram(
        S=S_pow, sr=sr, n_fft=C.N_FFT, hop_length=C.HOP_LENGTH,
        n_mels=C.N_MELS, fmin=C.FMIN, fmax=C.FMAX)
    mel_db = librosa.power_to_db(mel_pow, ref=1.0, top_db=None).clip(min=-100.0).astype(np.float32)

    freqs = librosa.fft_frequencies(sr=sr, n_fft=C.N_FFT)
    low_band = (freqs >= 300.0) & (freqs < 1000.0)
    high_band = (freqs >= 1000.0) & (freqs <= 3300.0)
    e_low = 10.0 * np.log10(S_pow[low_band].mean(axis=0) + 1e-10)
    e_high = 10.0 * np.log10(S_pow[high_band].mean(axis=0) + 1e-10)
    tilt = e_high - e_low   # telefon bandı içinde kazançtan bağımsız vokal efor (stres/bağırma)

    S_mag = np.sqrt(S_pow)
    centroid = librosa.feature.spectral_centroid(S=S_mag, sr=sr, n_fft=C.N_FFT)[0] / (sr * 0.5)
    bandwidth = librosa.feature.spectral_bandwidth(S=S_mag, sr=sr, n_fft=C.N_FFT)[0] / (sr * 0.5)
    rolloff = librosa.feature.spectral_rolloff(S=S_mag, sr=sr, n_fft=C.N_FFT, roll_percent=0.85)[0] / (sr * 0.5)
    flatness = np.log10(librosa.feature.spectral_flatness(S=S_mag)[0] + 1e-8)
    flux = np.sqrt(np.mean(np.diff(mel_db, axis=1) ** 2, axis=0)) if mel_db.shape[1] > 1 else np.zeros(1)

    spec_feats = np.array([
        float(np.mean(tilt)), float(np.std(tilt)),
        float(np.mean(centroid)), float(np.std(centroid)),
        float(np.mean(bandwidth)), float(np.std(bandwidth)),
        float(np.mean(rolloff)), float(np.std(rolloff)),
        float(np.mean(flatness)), float(np.std(flatness)),
        float(np.mean(flux)), float(np.std(flux)),
    ], dtype=np.float32)

    # 3) ZCR ve temel frekans (Pitch / F0) dinamikleri (7 boyut)
    zcr = librosa.feature.zero_crossing_rate(y_norm, frame_length=C.WIN_LENGTH, hop_length=C.HOP_LENGTH)[0]
    if precomputed_voiced_f0 is not None:
        voiced, total_f0_frames = precomputed_voiced_f0
    else:
        _, f0 = pitch_track(y_norm, sr)
        voiced = f0[~np.isnan(f0)]
        total_f0_frames = max(len(f0), 1)
    voiced_ratio = float(len(voiced) / max(total_f0_frames, 1))
    if voiced.size >= 3:
        p_mean = float(np.mean(voiced))
        p_std = float(np.std(voiced))
        p_span = float(np.percentile(voiced, 90) - np.percentile(voiced, 10))
        p_max = float(np.max(voiced))
    elif voiced.size > 0:
        p_mean, p_std, p_span, p_max = float(np.mean(voiced)), 0.0, 0.0, float(np.max(voiced))
    else:
        p_mean = p_std = p_span = p_max = 0.0

    pitch_feats = np.array([
        float(np.mean(zcr)), float(np.std(zcr)),
        voiced_ratio, p_mean / 300.0, p_std / 100.0, p_span / 150.0, p_max / 400.0,
    ], dtype=np.float32)

    # 4) MFCC (20) ve Delta-MFCC özetleri (80 boyut)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel_pow), n_mfcc=20)
    dmfcc = librosa.feature.delta(mfcc, order=1)
    mfcc_feats = np.concatenate([
        mfcc.mean(axis=1),
        mfcc.std(axis=1),
        np.percentile(mfcc, 90, axis=1),
        dmfcc.std(axis=1),
    ]).astype(np.float32)

    aux = np.concatenate([loudness_feats, spec_feats, pitch_feats, mfcc_feats])
    aux = np.nan_to_num(aux, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    assert aux.shape == (C.PROSODIC_DIM,), f"Beklenen {C.PROSODIC_DIM}, gelen {aux.shape}"
    return mel_db, aux


def speech_evidence(y: np.ndarray, sr: int = C.SAMPLE_RATE) -> dict:
    """Pencerenin konuşmaya benzeyip benzemediğini kazançtan bağımsız dört ölçüyle değerlendirir.

    Eğitilmiş bir konuşma algılayıcı değildir: sabit ton, uğultu, siren ve gürültüyü eler; müzik veya
    şarkı gibi değişken perdeli sesleri eleyemeyebilir.
    """
    out = {"is_speech": False, "periodic_ratio": 0.0, "periodicity_std": 0.0, "spectral_change": 0.0, "pitch_spread": 0.0}
    n, hop, n_fft = int(0.04 * sr), int(0.02 * sr), 2048
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if len(y) < int(0.4 * sr) or peak < 1e-6:
        return out
    fr = librosa.util.frame(y / peak, frame_length=n, hop_length=hop).astype(np.float64)
    energy = (fr ** 2).mean(axis=0)
    fr = fr[:, energy >= energy.max() * 10 ** -3.5]
    if fr.shape[1] < 5:
        return out
    win = np.hanning(n)[:, None]
    power = np.abs(np.fft.rfft((fr - fr.mean(axis=0)) * win, n_fft, axis=0)) ** 2
    # Pencerelemenin etkisinden arındırılmış özilinti: 65-400 Hz arasındaki en güçlü tekrar
    ac = np.fft.irfft(power, axis=0)
    ac_win = np.fft.irfft(np.abs(np.fft.rfft(win[:, 0], n_fft)) ** 2)
    r = (ac / (ac[0] + 1e-12)) / (ac_win / ac_win[0] + 1e-9)[:, None]
    lag0, lag1 = int(sr / 400), int(sr / 65) + 1
    periodicity = r[lag0:lag1].max(axis=0)
    voiced = periodicity > 0.6
    f0 = sr / (lag0 + r[lag0:lag1].argmax(axis=0)[voiced])
    mel = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=24, fmin=100, fmax=3400) @ power
    shape_db = 10 * np.log10(mel + 1e-9 * mel.max() + 1e-30)
    out["periodic_ratio"] = float(voiced.mean())
    out["periodicity_std"] = float(periodicity.std())
    out["spectral_change"] = float((shape_db - shape_db.mean(axis=0)).std(axis=1).mean())
    if f0.size >= 3:
        # Özilinti bir oktav yanılabilir; oktav sıçraması perde değişimi sayılmaz
        octaves = np.log2(f0 / np.median(f0))
        out["pitch_spread"] = float(np.percentile(np.abs(octaves - np.round(octaves)), 75))
    out["is_speech"] = (out["periodicity_std"] >= C.SPEECH_MIN_PERIODICITY_STD
                        and out["spectral_change"] >= C.SPEECH_MIN_SPECTRAL_CHANGE
                        and out["pitch_spread"] >= C.SPEECH_MIN_PITCH_SPREAD)
    return out


def pitch_track(y: np.ndarray, sr: int = C.SAMPLE_RATE) -> tuple[np.ndarray, np.ndarray]:
    """Temel frekans (F0) izi; sessiz çerçeveler NaN."""
    f0 = librosa.yin(y, fmin=65, fmax=500, sr=sr, frame_length=1024, hop_length=C.HOP_LENGTH)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=C.HOP_LENGTH)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    f0[rms < 0.1 * (rms.max() + 1e-9)] = np.nan
    times = librosa.frames_to_time(np.arange(n), sr=sr, hop_length=C.HOP_LENGTH)
    return times, f0


def acoustic_summary(y: np.ndarray, sr: int = C.SAMPLE_RATE) -> dict:
    """Rapor için özet akustik ölçümler."""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=C.N_FFT, hop_length=C.HOP_LENGTH)
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=C.HOP_LENGTH)[0]
    rms = librosa.feature.rms(y=y, hop_length=C.HOP_LENGTH)[0]
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=C.N_FFT, hop_length=C.HOP_LENGTH)
    _, f0 = pitch_track(y, sr)
    voiced = f0[~np.isnan(f0)]
    return {
        "duration_sec": round(len(y) / sr, 2),
        "rms_db": round(rms_db(y), 2),
        "rms_std": round(float(np.std(rms)), 5),
        "zcr_mean": round(float(np.mean(zcr)), 4),
        "pitch_mean_hz": round(float(np.mean(voiced)), 1) if voiced.size else None,
        "pitch_std_hz": round(float(np.std(voiced)), 1) if voiced.size else None,
        "mfcc_mean": [round(float(v), 2) for v in mfcc.mean(axis=1)],
        "chroma_mean": [round(float(v), 3) for v in chroma.mean(axis=1)],
    }
