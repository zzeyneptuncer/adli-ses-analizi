"""Hafta 8-10: Uzun ses delillerinin hızlı (< 3 sn / 30 sn kayıt) zaman pencereli tehdit/stres analizi.

Kullanım:
    python -m src.analyze data/demo/demo_ifade_actor22_phone.wav --case DOSYA-2026-001 --examiner "Zeynep Tuncer"
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch

from . import config as C
from .evidence import compute_hashes, register_evidence, verify_evidence
from .features import extract_mel_and_prosodic, fix_length, load_audio, rms_db, speech_evidence
from .model import ForensicAudioNet, StressSpecialistNet, calibrate_intensity_probs, threat_probs


def stress_level(p: float) -> str:
    return "Yüksek" if p >= 0.7 else ("Orta" if p >= 0.4 else "Düşük")


def default_audio_model() -> Path:
    """Varsayılan ilk ses modelidir; yalnızca o yoksa WavLM kullanılır.

    WavLM, RAVDESS'in yeni kişilerinde daha doğru, ama farklı kayıt koşullarında (CREMA-D, YouTube) çok daha
    fazla yanlış alarm verdi. Bu yüzden gerçek kayıtlar için daha dengeli olan ilk model varsayılandır.
    """
    first = C.MODELS_DIR / "best_model.pt"
    wavlm = C.MODELS_DIR / C.WAVLM_HEADS_PATH.name
    return first if first.exists() or not wavlm.exists() else wavlm


class ForensicAnalyzer:
    def __init__(self, checkpoint: Path | None = None, device: str | None = None):
        checkpoint = Path(checkpoint or default_audio_model())
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.wavlm = "heads" in ckpt
        if self.wavlm:
            self._init_wavlm(checkpoint, ckpt)
            return
        aux_dim = int(ckpt.get("aux_dim", C.PROSODIC_DIM))
        self.model = ForensicAudioNet(aux_dim=aux_dim).to(self.device).eval()
        self.model.load_state_dict(ckpt["state_dict"])
        self.mean, self.std = ckpt["mean"], ckpt["std"]
        self.alarm_critical = float(ckpt.get("alarm_critical_threshold", C.ALARM_CRITICAL_THRESHOLD))
        self.alarm_stress = float(ckpt.get("alarm_stress_threshold", C.ALARM_STRESS_THRESHOLD))
        self.model_info = {
            "file": Path(checkpoint).name, "sha256": compute_hashes(Path(checkpoint))["sha256"],
            "epoch": ckpt.get("epoch"), "torch": torch.__version__, "level_check_db": C.LEVEL_CHECK_DB,
            "alarm_critical_threshold": self.alarm_critical, "alarm_stress_threshold": self.alarm_stress,
            "uncertain_below": C.UNCERTAIN_BELOW, "backend": "ForensicAudioNet (ilk ses modeli)",
        }
        self.aux_mean = ckpt.get("aux_mean", np.zeros(aux_dim, np.float32))
        self.aux_std = ckpt.get("aux_std", np.ones(aux_dim, np.float32))

        self.stress_net: StressSpecialistNet | None = None
        self.stress_blend: float = 0.0
        if "stress_state_dict" in ckpt:
            self.stress_net = StressSpecialistNet(aux_dim=aux_dim).to(self.device).eval()
            self.stress_net.load_state_dict(ckpt["stress_state_dict"])
            self.stress_aux_mean = ckpt["stress_aux_mean"]
            self.stress_aux_std = ckpt["stress_aux_std"]
            self.stress_blend = float(ckpt.get("stress_blend", 0.65))
        # İlk çağrıdaki Numba/FFTW derleme gecikmesini model yükleme aşamasında tamamla
        librosa.yin(np.zeros(2048, dtype=np.float32), fmin=65, fmax=500, sr=C.SAMPLE_RATE,
                    frame_length=1024, hop_length=C.HOP_LENGTH)

    def _init_wavlm(self, checkpoint: Path, ckpt: dict) -> None:
        from .wavlm_features import WAVLM_DIR, WavLMEncoder, WavLMEnsemble
        self.encoder, self.ensemble = WavLMEncoder(), WavLMEnsemble(ckpt)
        self.alarm_critical = float(ckpt.get("alarm_critical_threshold", C.ALARM_CRITICAL_THRESHOLD))
        self.alarm_stress = float(ckpt.get("alarm_stress_threshold", C.ALARM_STRESS_THRESHOLD))
        self.model_info = {
            "file": Path(checkpoint).name, "sha256": compute_hashes(Path(checkpoint))["sha256"],
            "epoch": [h["epoch"] for h in ckpt["heads"]], "torch": torch.__version__, "level_check_db": C.LEVEL_CHECK_DB,
            "alarm_critical_threshold": self.alarm_critical, "alarm_stress_threshold": self.alarm_stress,
            "uncertain_below": C.UNCERTAIN_BELOW,
            "backend": f"WavLM-base-plus (sabit) + {len(ckpt['heads'])} sınıflandırıcının ortalaması",
            "wavlm_sha256": ckpt.get("wavlm_sha256"),
        }
        librosa.yin(np.zeros(2048, dtype=np.float32), fmin=65, fmax=500, sr=C.SAMPLE_RATE,
                    frame_length=1024, hop_length=C.HOP_LENGTH)

    def _predict_wavlm(self, feats: np.ndarray, aux_raw: np.ndarray, db: float = 0.0):
        pe, pi = self.ensemble.predict(feats, aux_raw, db)
        return pe, threat_probs(pe), pi

    def _predict(self, x: torch.Tensor, a_mt: torch.Tensor, a_sp: torch.Tensor | None):
        """Üç küçük zaman kaydırmasının ortalaması: duygu, tehdit ve stres olasılıkları."""
        pe_sum, pi_mt_sum, pi_sp_sum = 0.0, 0.0, 0.0
        for sh in (0, -8, 8):
            xs = torch.roll(x, sh, dims=-1) if sh else x
            le, li = self.model(xs, a_mt)
            pe_sum = pe_sum + torch.softmax(le, 1)
            pi_mt_sum = pi_mt_sum + torch.softmax(li, 1)
            if self.stress_net is not None and a_sp is not None:
                pi_sp_sum = pi_sp_sum + torch.softmax(self.stress_net(xs, a_sp), 1)
        pe, pi = (pe_sum / 3.0).cpu(), (pi_mt_sum / 3.0).cpu()
        if self.stress_net is not None and a_sp is not None:
            pi = (1.0 - self.stress_blend) * pi + self.stress_blend * (pi_sp_sum / 3.0).cpu()
        return pe, threat_probs(pe), calibrate_intensity_probs(pe, pi)

    @staticmethod
    def _shift_level(aux: torch.Tensor, aux_std: np.ndarray, db: float) -> torch.Tensor:
        out = aux.clone()
        out[:, :3] += db / torch.from_numpy(np.asarray(aux_std[:3], dtype=np.float32)).to(aux.device)
        return out

    def is_alarm(self, threat: np.ndarray, stress: float) -> bool:
        """Kritik tehdit olasılığı veya (düşük riskli olmayan pencerede) stres olasılığı eşiği aşarsa alarm."""
        return bool(threat[2] >= self.alarm_critical or (int(np.argmax(threat)) >= 1 and stress >= self.alarm_stress))

    @staticmethod
    def _speech_segments(y: np.ndarray, sr: int) -> list[list[float]]:
        """Kısa (< SEGMENT_MIN_GAP) sessizliklerle bölünmeyen konuşma bölümleri (sn)."""
        if len(y) < 1024 or not np.any(y):
            return []
        seg: list[list[float]] = []
        for s, e in librosa.effects.split(y, top_db=C.SEGMENT_TOP_DB, frame_length=1024, hop_length=256) / sr:
            if seg and s - seg[-1][1] < C.SEGMENT_MIN_GAP:
                seg[-1][1] = float(e)
            else:
                seg.append([float(s), float(e)])
        return seg

    @staticmethod
    def _smoothing_groups(spans: list[tuple[float, float]], segments: list[list[float]], k: int) -> list[np.ndarray]:
        """Her pencere için ortalamaya girecek pencereler: aynı konuşma bölümünde en fazla ±k komşu.

        Bütün kayıt tek bölüm görünse bile ortalama ±k pencereyle sınırlı kalır; kısa bir öfke anı silinmez.
        """
        if k <= 0 or not segments:
            return [np.array([i]) for i in range(len(spans))]
        seg_id = [int(np.argmax([max(0.0, min(b, e) - max(a, s)) for s, e in segments])) for a, b in spans]
        out = []
        for i, g in enumerate(seg_id):
            out.append(np.array([j for j in range(max(0, i - k), min(len(spans), i + k + 1)) if seg_id[j] == g]))
        return out

    @torch.no_grad()
    def timeline(self, y: np.ndarray, sr: int = C.SAMPLE_RATE,
                 window: float = C.WINDOW_SEC, hop: float = C.HOP_SEC,
                 smooth: int = C.SMOOTH_WINDOWS) -> pd.DataFrame:
        dur = len(y) / sr
        starts = [0.0] if dur <= window else list(np.arange(0.0, dur - window + 1e-6, hop))
        if dur - window - starts[-1] > 0.05:
            starts.append(dur - window)   # adıma tam bölünmeyen kaydın sonu da incelensin
        segs = [y[int(s * sr): int((s + window) * sr)] for s in starts]
        seg_dbs = [rms_db(seg) for seg in segs]
        peak_seg_db = max(seg_dbs) if seg_dbs else -100.0
        # Eşik kaydın kendi en yüksek penceresine göredir; kayıt seviyesi sonucu değiştirmez
        silence_thresh_db = max(C.SILENCE_FLOOR_DB, peak_seg_db - C.SILENCE_BELOW_PEAK_DB)

        # Yayın / YouTube gibi yüksek seviyeli kayıtları eğitim verisinin seviyesine indir
        gain_scale = 1.0
        active_dbs = [db for db in seg_dbs if db >= peak_seg_db - 32.0]
        if len(active_dbs) >= 5:
            p20_db = float(np.percentile(active_dbs, 20))
            if p20_db > -36.0:
                gain_scale = float(10.0 ** (np.clip(-47.5 - p20_db, -28.0, 0.0) / 20.0))

        # H3 Hız Optimizasyonu: YIN temel frekans izini tüm kayıt boyunca tek seferde çıkar
        f0_all, rms_yin_all = None, None
        if len(starts) > 1 and len(y) >= 1024:
            f0_all = librosa.yin(y, fmin=65, fmax=500, sr=sr, frame_length=1024, hop_length=C.HOP_LENGTH)
            rms_yin_all = librosa.feature.rms(y=y, frame_length=1024, hop_length=C.HOP_LENGTH)[0]
            n_common = min(len(f0_all), len(rms_yin_all))
            f0_all, rms_yin_all = f0_all[:n_common], rms_yin_all[:n_common]

        rows, specs, auxs_mt, auxs_sp, active = [], [], [], [], []
        target_len = int(window * sr)
        win_frames = int(round(window * sr / C.HOP_LENGTH)) + 1
        for s, seg, s_db in zip(starts, segs, seg_dbs):
            too_quiet = s_db < silence_thresh_db
            silent = too_quiet or not speech_evidence(seg, sr)["is_speech"]
            rows.append({"start_sec": round(float(s), 2), "end_sec": round(float(min(s + window, dur)), 2),
                         "silent": silent, "emotion": "Sessizlik" if too_quiet else "Konuşma Değil"})
            if not silent:
                seg_cal = (seg * gain_scale).astype(np.float32) if gain_scale != 1.0 else seg
                pre_f0 = None
                loudness_ref = None
                if f0_all is not None and len(seg_cal) == target_len:
                    f_idx0 = int(round(s * sr / C.HOP_LENGTH))
                    f_slice = f0_all[f_idx0: f_idx0 + win_frames].copy()
                    r_slice = rms_yin_all[f_idx0: f_idx0 + win_frames]
                    if len(f_slice) > 0 and len(r_slice) == len(f_slice):
                        voiced_mask = r_slice >= 0.1 * (r_slice.max() + 1e-9)
                        voiced_vals = f_slice[voiced_mask & ~np.isnan(f_slice)]
                        pre_f0 = (voiced_vals, len(f_slice))
                    seg_fixed = seg_cal
                elif len(seg_cal) < target_len:
                    # Kısa dış kaynak kayıtlarında (< 3 sn) yapay sıfır dolgusu yerine konuşma tekrarı kullan
                    loudness_ref = seg_cal
                    yt, _ = librosa.effects.trim(seg_cal, top_db=26)
                    core = yt if len(yt) >= int(0.25 * sr) else seg_cal
                    reps = int(np.ceil(target_len / max(len(core), 1)))
                    seg_fixed = np.tile(core, reps)[:target_len].astype(np.float32)
                else:
                    seg_fixed = fix_length(seg_cal, sr, window, trim=False)

                mel_db, aux_raw = extract_mel_and_prosodic(
                    seg_fixed, sr, precomputed_voiced_f0=pre_f0, y_loudness_ref=loudness_ref
                )
                active.append(len(rows) - 1)
                if self.wavlm:
                    specs.append(seg_fixed.astype(np.float32))
                    auxs_mt.append(aux_raw.astype(np.float32))
                    continue
                specs.append((mel_db - self.mean) / self.std)
                auxs_mt.append((aux_raw - self.aux_mean) / self.aux_std)
                if self.stress_net is not None:
                    auxs_sp.append((aux_raw - self.stress_aux_mean) / self.stress_aux_std)

        for r in rows:
            r.update(emotion_conf=np.nan, threat="-", threat_conf=np.nan,
                     stress_prob=np.nan, stress_level="-", level_sensitive=False, uncertain=False, alarm=False)
        if specs and self.wavlm:
            feats = np.concatenate([self.encoder.encode(np.stack(specs[k:k + 8])) for k in range(0, len(specs), 8)])
            aux = np.stack(auxs_mt)
            pe, pt, pi = self._predict_wavlm(feats, aux)
            shifted = [self._predict_wavlm(feats, aux, db)[1:] for db in (-C.LEVEL_CHECK_DB, C.LEVEL_CHECK_DB)]
        elif specs:
            x = torch.from_numpy(np.stack(specs).astype(np.float32)).unsqueeze(1).to(self.device)
            a_mt = torch.from_numpy(np.stack(auxs_mt).astype(np.float32)).to(self.device)
            a_sp = torch.from_numpy(np.stack(auxs_sp).astype(np.float32)).to(self.device) if auxs_sp else None

            pe, pt, pi = self._predict(x, a_mt, a_sp)
            # Kazanç yalnızca ilk üç prosodik boyutu kaydırır; farklı seviyede kararın değişip değişmediğine bak
            shifted = []
            for db in (-C.LEVEL_CHECK_DB, C.LEVEL_CHECK_DB):
                _, pt_s, pi_s = self._predict(x, self._shift_level(a_mt, self.aux_std, db),
                                              None if a_sp is None else self._shift_level(a_sp, self.stress_aux_std, db))
                shifted.append((pt_s, pi_s))
        if specs and smooth > 0 and len(active) > 1:
            spans = [(rows[r_i]["start_sec"], rows[r_i]["end_sec"]) for r_i in active]
            groups = self._smoothing_groups(spans, self._speech_segments(y, sr), smooth)
            avg = lambda t: torch.stack([torch.as_tensor(t)[g].mean(0) for g in groups])
            pe, pi = avg(pe), avg(pi)
            pt = threat_probs(pe)
            shifted = [(avg(q), avg(s_)) for q, s_ in shifted]   # tehdit olasılığı duyguların toplamı: ortalaması da aynıdır
        if specs:
            for k, r_i in enumerate(active):
                e, t = int(pe[k].argmax()), int(pt[k].argmax())
                sp = float(pi[k, 1])
                alarm = self.is_alarm(pt[k].numpy(), sp)
                level_sensitive = any(self.is_alarm(q[k].numpy(), float(s[k, 1])) != alarm for q, s in shifted)
                rows[r_i].update(
                    emotion=C.EMOTION_TR[C.EMOTION_NAMES[e]], emotion_conf=round(float(pe[k, e]), 3),
                    threat=C.THREAT_LEVELS[t], threat_conf=round(float(pt[k, t]), 3),
                    stress_prob=round(sp, 3), stress_level=stress_level(sp),
                    level_sensitive=level_sensitive,
                    uncertain=bool(pt[k, t] < C.UNCERTAIN_BELOW) or level_sensitive,
                    alarm=alarm,
                    **{f"p_{n}": round(float(pe[k, j]), 3) for j, n in enumerate(C.EMOTION_NAMES)},
                )
        return pd.DataFrame(rows)

    def analyze_file(self, path: Path, case_id: str = "", examiner: str = "",
                     window: float = C.WINDOW_SEC, hop: float = C.HOP_SEC,
                     original: dict | None = None, original_path: Path | None = None,
                     derivation: str = "", log_path: Path | None = None) -> dict:
        t0 = time.time()
        evidence = register_evidence(path, case_id, examiner, log_path, original=original, derivation=derivation)
        y = load_audio(path)
        df = self.timeline(y, C.SAMPLE_RATE, window, hop)
        # Analiz ne incelenen dosyayı ne de orijinal delili değiştirmiş olmalı
        integrity_ok = verify_evidence(path, evidence["sha256"]) and (
            original_path is None or verify_evidence(original_path, evidence["original_sha256"]))
        speech = df[~df.silent]
        summary = {
            "windows_total": int(len(df)), "windows_speech": int(len(speech)),
            "windows_not_speech": int((df.emotion == "Konuşma Değil").sum()),
            "alarm_windows": int(df.alarm.sum()),
            "level_sensitive_windows": int(df.level_sensitive.sum()),
            "uncertain_windows": int(df.uncertain.sum()),
            "max_stress_prob": float(speech.stress_prob.max()) if len(speech) else None,
            "mean_stress_prob": float(speech.stress_prob.mean()) if len(speech) else None,
            "dominant_emotion": speech.emotion.mode().iat[0] if len(speech) else None,
            "threat_distribution": speech.threat.value_counts().to_dict(),
            "integrity_verified_after_analysis": integrity_ok,
            "analysis_seconds": round(time.time() - t0, 2),
        }
        return {"evidence": evidence, "summary": summary, "timeline": df, "model": self.model_info}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", type=Path)
    ap.add_argument("--case", default="")
    ap.add_argument("--examiner", default="")
    ap.add_argument("--hop", type=float, default=C.HOP_SEC)
    args = ap.parse_args()

    res = ForensicAnalyzer().analyze_file(args.audio, args.case, args.examiner, hop=args.hop)
    out = C.REPORTS_DIR / f"analiz_{args.audio.stem}"
    out.mkdir(parents=True, exist_ok=True)
    res["timeline"].to_csv(out / "timeline.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"evidence": res["evidence"], "summary": res["summary"], "model": res["model"]},
                                                 indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    from .report import build_html_report
    (out / "rapor.html").write_text(build_html_report(res, load_audio(args.audio)), encoding="utf-8")
    cols = ["start_sec", "end_sec", "emotion", "emotion_conf", "threat", "stress_prob", "stress_level", "uncertain", "alarm"]
    print(res["timeline"][cols].to_string(index=False))
    print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
    print(f"Rapor: {out / 'rapor.html'}")


if __name__ == "__main__":
    main()
