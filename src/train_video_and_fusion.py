"""Görüntü Mimarisi (MobileNetV3-Small + BiGRU + Temporal Attention) Eğitimi,
Çok Kipli (Ses + Görüntü) Füzyon ve Duygu Maskeleme / Sızıntı Tespiti Değerlendirmesi.

Kullanım:
    python -u -m src.train_video_and_fusion --epochs 45
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, f1_score, roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from . import config as C
from .dataset import SpectrogramDataset, load_split
from .features import load_audio
from .model import ForensicAudioNet, calibrate_intensity_probs, threat_probs
from .multimodal import fuse_and_detect_masking
from .polygraph import extract_vsa_features
from .train import describe_split, metrics as compute_metrics, predict as predict_audio
from .video_model import (
    ForensicVideoNet,
    N_VIDEO_FRAMES,
    VIDEO_FEAT_DIM,
    VideoSpatialBackbone,
    _get_face_cascade,
    extract_face_frames,
)


def _find_video_for_wav(wav_name: str, archive_root: Path) -> Path | None:
    """03-01-EE-II-SS-RR-AA.wav -> Video_Speech_Actor_AA/Actor_AA/02-01-... veya 01-01-...mp4."""
    stem = Path(wav_name).stem
    parts = stem.split("-")
    actor = int(parts[-1])
    suffix = "-".join(parts[1:])
    for mod in ("02", "01"):
        vid_name = f"{mod}-{suffix}.mp4"
        for cand in (
            archive_root / f"Video_Speech_Actor_{actor:02d}" / f"Actor_{actor:02d}" / vid_name,
            archive_root / f"Video_Speech_Actor_{actor:02d}" / vid_name,
        ):
            if cand.exists():
                return cand
    return None


def _sync_cache_with_metadata(data: dict, meta: pd.DataFrame) -> dict:
    """Önbellekteki bölme ve dosya yollarını güncel metadata.csv ile eşitler.

    Yüz öznitelikleri bölmeden bağımsızdır; ancak eski `split` sütunu kullanılırsa veri yeni bölmeyle
    hazırlansa bile görüntü modeli sessizce eski (aktörleri paylaşan) bölmeyle eğitilir.
    """
    sp = meta[(meta["vocal_channel"] == 1) & (meta["variant"] == "clean")].set_index("file")
    files = data["filename"].astype(str)
    missing = set(files) ^ set(sp.index)
    if missing:
        raise RuntimeError(f"Görüntü önbelleği metadata.csv ile uyuşmuyor ({len(missing)} kayıt). "
                           "data/processed/video_speech.npz dosyasını silip yeniden çalıştırın.")
    sp = sp.loc[files]
    data.setdefault("crop_mode", np.array("center"))   # bu alan eklenmeden önceki önbellek orta kesimle üretildi
    data["split"] = sp["split"].values.astype("U8")
    data["audio_path"] = sp["path"].values.astype("U260")
    videos = [_find_video_for_wav(fn, C.DATA_RAW) for fn in files]
    if any(v is None for v in videos):
        raise FileNotFoundError(f"Bazı konuşma videoları bulunamadı ({C.DATA_RAW})")
    data["video_path"] = np.array([str(v) for v in videos], dtype="U260")
    return data


def prepare_or_load_video_cache(cache_path: Path, meta_csv: Path) -> dict:
    meta = pd.read_csv(meta_csv)
    if cache_path.exists():
        print(f"Önbellekten görüntü öznitelikleri yüklendi: {cache_path}", flush=True)
        with np.load(cache_path) as d:
            data = {k: d[k] for k in d.files}
        data = _sync_cache_with_metadata(data, meta)
        np.savez_compressed(cache_path, **data)   # panel de güncel bölmeyi ve yolları okusun
        return data

    # Her konuşma kaydının tekil (clean) satırını al (toplam 1440 video)
    sp = meta[(meta["vocal_channel"] == 1) & (meta["variant"] == "clean")].reset_index(drop=True)
    vid_paths = []
    for fn in sp["file"]:
        vp = _find_video_for_wav(fn, C.DATA_RAW)
        if vp is None:
            raise FileNotFoundError(f"{fn} için eşleşen .mp4 bulunamadı ({C.DATA_RAW})")
        vid_paths.append(str(vp))
    sp["video_path"] = vid_paths
    print(f"1440 konuşma videosu eşleştirildi (kaş/dudak landmark'sız yüz kutusu çıkarılıyor)...", flush=True)

    # 1) İş parçacıklı hızlı yüz karesi okuma (8 kare/video)
    def _read_one(vp: str):
        return extract_face_frames(vp, n_frames=N_VIDEO_FRAMES)

    with ThreadPoolExecutor(max_workers=4) as ex:
        extracted = list(tqdm(ex.map(_read_one, vid_paths), total=len(vid_paths)))

    # 2) MobileNetV3-Small ile yığın (batch) uzamsal kodlama
    backbone = VideoSpatialBackbone()
    seqs = np.zeros((len(sp), N_VIDEO_FRAMES, VIDEO_FEAT_DIM), dtype=np.float16)
    batch_vids = 16
    print("MobileNetV3-Small uzamsal kare gömüleri hesaplanıyor...", flush=True)
    for i0 in tqdm(range(0, len(extracted), batch_vids)):
        chunk = extracted[i0: i0 + batch_vids]
        cat_rgb = np.concatenate([c[0] for c in chunk], axis=0)   # (B*T, 224, 224, 3)
        emb = backbone.encode_rgb_frames(cat_rgb).reshape(len(chunk), N_VIDEO_FRAMES, -1)
        mot = np.stack([c[1] for c in chunk], axis=0)
        seqs[i0: i0 + len(chunk)] = np.concatenate([emb, mot], axis=-1).astype(np.float16)

    emo_map = {n: idx for idx, n in enumerate(C.EMOTION_NAMES)}
    out = {
        "crop_mode": np.array("face" if _get_face_cascade() is not None else "center"),
        "X_vid": seqs,
        "split": sp["split"].values.astype("U8"),
        "filename": sp["file"].values.astype("U32"),
        "video_path": sp["video_path"].values.astype("U260"),
        "audio_path": sp["path"].values.astype("U260"),
        "actor": sp["actor"].values.astype(np.int32),
        "emotion": np.array([emo_map[e] for e in sp["emotion"]], dtype=np.int64),
        "intensity": sp["intensity_idx"].values.astype(np.int64),
        "threat": sp["threat_idx"].values.astype(np.int64),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out)
    print(f"Görüntü öznitelikleri kaydedildi -> {cache_path}", flush=True)
    return out


class VideoSeqDataset(Dataset):
    def __init__(self, X: np.ndarray, emo: np.ndarray, inten: np.ndarray,
                 mean: np.ndarray, std: np.ndarray, train: bool = False, seed: int = 42):
        self.X = X.astype(np.float32)
        self.emo, self.inten = emo, inten
        self.mean, self.std, self.train = mean, std, train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = (self.X[i] - self.mean) / self.std   # (T, D)
        if self.train:
            x = x + self.rng.normal(0.0, 0.05, size=x.shape).astype(np.float32)
            # Rastgele 1 kareyi maskele (zamansal dayanıklılık)
            if self.rng.random() < 0.35:
                t_mask = int(self.rng.integers(0, len(x)))
                x[t_mask] = 0.0
        return torch.from_numpy(x), int(self.emo[i]), int(self.inten[i])


@torch.no_grad()
def predict_video(model: ForensicVideoNet, loader: DataLoader, device: str):
    model.eval()
    E, I, P_e, P_i = [], [], [], []
    for x, e, i in loader:
        le, li = model(x.to(device))
        pe = torch.softmax(le, 1).cpu()
        pi = calibrate_intensity_probs(pe, torch.softmax(li, 1).cpu())
        P_e.append(pe); P_i.append(pi); E.append(e); I.append(i)
    return torch.cat(E).numpy(), torch.cat(I).numpy(), torch.cat(P_e), torch.cat(P_i)


def video_loader(vdata: dict, mask: np.ndarray, mean: np.ndarray, std: np.ndarray, train: bool = False,
                 batch_size: int = 64, seed: int = C.SEED) -> DataLoader:
    return DataLoader(VideoSeqDataset(vdata["X_vid"][mask], vdata["emotion"][mask], vdata["intensity"][mask], mean, std, train, seed),
                      batch_size=batch_size, shuffle=train)


def fit_video(vdata: dict, tr_m: np.ndarray, va_m: np.ndarray, *, seed: int = C.SEED, epochs: int = 45,
              batch_size: int = 64, lr: float = 1.5e-3, device: str = "cpu", verbose: bool = True) -> dict:
    """Görüntü modelini `tr_m` satırlarıyla eğitir, `va_m` skoru en iyi olan kayıt sözlüğünü döndürür."""
    torch.manual_seed(seed); np.random.seed(seed)
    X_tr = vdata["X_vid"][tr_m].astype(np.float32)
    v_mean = X_tr.mean(axis=(0, 1), keepdims=True)[0]   # (1, D)
    v_std = X_tr.std(axis=(0, 1), keepdims=True)[0] + 1e-5
    tr_loader = video_loader(vdata, tr_m, v_mean, v_std, True, batch_size, seed)
    va_loader = video_loader(vdata, va_m, v_mean, v_std, batch_size=batch_size)

    counts_e = np.bincount(vdata["emotion"][tr_m], minlength=len(C.EMOTION_NAMES)).astype(np.float32)
    w_e = torch.tensor(counts_e.sum() / (len(counts_e) * np.maximum(counts_e, 1)))
    counts_t = np.bincount(vdata["threat"][tr_m], minlength=len(C.THREAT_LEVELS)).astype(np.float32)
    w_t = torch.tensor(counts_t.sum() / (len(counts_t) * np.maximum(counts_t, 1)))
    e_to_t = torch.tensor([C.EMOTION_TO_THREAT[n] for n in C.EMOTION_NAMES])

    ce_e = nn.CrossEntropyLoss(weight=w_e, label_smoothing=0.05)
    ce_i = nn.CrossEntropyLoss(label_smoothing=0.04)
    nll_t = nn.NLLLoss(weight=w_t)

    vnet = ForensicVideoNet(in_dim=X_tr.shape[-1]).to(device)
    opt = torch.optim.AdamW(vnet.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    best_score, best_ckpt = -1.0, None
    for ep in range(1, epochs + 1):
        vnet.train(); tot = 0.0
        for xb, eb, ib in tr_loader:
            le, li = vnet(xb)
            pt = threat_probs(torch.softmax(le, 1)).clamp_min(1e-6)
            loss = ce_e(le, eb) + 0.7 * nll_t(torch.log(pt), e_to_t[eb]) + ce_i(li, ib)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(vnet.parameters(), 2.0)
            opt.step()
            tot += loss.item() * len(xb)
        sched.step()
        vm = compute_metrics(*predict_video(vnet, va_loader, device))
        sc = (vm["emotion_f1"] + vm["threat_acc"] + vm["intensity_f1"]) / 3.0
        if sc > best_score:
            best_score = sc
            best_ckpt = {"state_dict": {k: v.detach().clone() for k, v in vnet.state_dict().items()}, "mean": v_mean, "std": v_std,
                         "epoch": ep, "seed": seed, "crop_mode": str(vdata["crop_mode"])}
        if verbose and (ep % 10 == 0 or ep == 1 or ep == epochs):
            print(f"[Video {ep:02d}/{epochs}] kayıp={tot/len(X_tr):.3f} | "
                  f"val duygu acc={vm['emotion_acc']:.3f} | tehdit acc={vm['threat_acc']:.3f} | stres F1={vm['intensity_f1']:.3f}",
                  flush=True)
    return best_ckpt


def select_masking_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Yanlış alarm sınırını aşmadan en çok yakalayan eşik. Yalnızca doğrulama kümesinde çağrılır.

    Adli uyarıda yanlış itham, kaçırmadan daha zararlıdır; bu yüzden Youden J yerine yanlış alarm sınırlanır.
    """
    fpr, tpr, thr = roc_curve(y_true, scores, drop_intermediate=False)
    thr = np.where(np.isfinite(thr), thr, 1.0)
    allowed = np.flatnonzero(fpr <= C.MASKING_MAX_FALSE_ALARM)
    return round(float(thr[allowed[int(np.argmax(tpr[allowed]))]]), 3)


def mean_measured(rows: list[dict], key: str) -> float | None:
    """Yalnızca ölçülebilen kayıtların ortalaması."""
    vals = [r[key] for r in rows if r[key] is not None]
    return round(float(np.mean(vals)), 2) if vals else None


def evaluate_masking_detector(
    p_aud_e: np.ndarray, p_aud_i: np.ndarray,
    p_vid_e: np.ndarray, p_vid_i: np.ndarray,
    actors: np.ndarray, threats: np.ndarray, audio_paths: np.ndarray,
    audio_weight: float,
    threshold: float | None = None,
) -> dict:
    """Tutarlı kayıtlar (0) ile aynı aktörün YAPAY çapraz çiftlerini (1) değerlendirir.

    Çiftler farklı kayıtlardan birleştirilir; gerçek duygu maskeleme örneği DEĞİLDİR.
    `threshold` verilmezse (doğrulama kümesi) eşik burada seçilir; test kümesinde aynı eşik verilmelidir.
    """
    vsa_cache = [extract_vsa_features(load_audio(ap)) for ap in audio_paths]

    y_true, scores = [], []
    # 1) Gerçek / Tutarlı (Maskeleme Yok = 0)
    for k in range(len(threats)):
        res = fuse_and_detect_masking(p_aud_e[k], float(p_aud_i[k, 1]),
                                      p_vid_e[k], float(p_vid_i[k, 1]),
                                      vsa_metrics=vsa_cache[k], audio_weight=audio_weight)
        y_true.append(0)
        scores.append(res["masking_score"])

    # 2) Aynı aktör içinde Duygu Maskeleme Senaryoları (Maskeleme Var = 1)
    rng = np.random.default_rng(C.SEED)
    low_idx = np.where(threats == 0)[0]    # Sakin / Nötr / Mutlu
    crit_idx = np.where(threats == 2)[0]   # Öfkeli / Korkmuş

    # Senaryo 2A: Yüz Sakin/Maskeli + Ses Kritik Tehdit/Stres Sızıntısı
    for c_i in crit_idx:
        same_act_low = [j for j in low_idx if actors[j] == actors[c_i]]
        l_i = int(rng.choice(same_act_low)) if same_act_low else int(rng.choice(low_idx))
        res = fuse_and_detect_masking(p_aud_e[c_i], float(p_aud_i[c_i, 1]),
                                      p_vid_e[l_i], float(p_vid_i[l_i, 1]),
                                      vsa_metrics=vsa_cache[c_i], audio_weight=audio_weight)
        y_true.append(1)
        scores.append(res["masking_score"])

    # Senaryo 2B: Ses Kontrollü/Düşük Risk + Yüz Korku/Öfke Mikro-İfade Sızıntısı
    for c_i in crit_idx:
        same_act_low = [j for j in low_idx if actors[j] == actors[c_i]]
        l_i = int(rng.choice(same_act_low)) if same_act_low else int(rng.choice(low_idx))
        res = fuse_and_detect_masking(p_aud_e[l_i], float(p_aud_i[l_i, 1]),
                                      p_vid_e[c_i], float(p_vid_i[c_i, 1]),
                                      vsa_metrics=vsa_cache[l_i], audio_weight=audio_weight)
        y_true.append(1)
        scores.append(res["masking_score"])

    yt = np.array(y_true)
    sc = np.array(scores)
    if threshold is None:
        threshold = select_masking_threshold(yt, sc)
    preds = (sc >= threshold).astype(int)
    sensitivity = float(preds[yt == 1].mean())
    false_alarm = float(preds[yt == 0].mean())

    # VSA poligraf özniteliklerinin Normal vs Yüksek Stres grup ortalamaları
    low_vsa = [vsa_cache[i] for i in low_idx]
    crit_vsa = [vsa_cache[i] for i in crit_idx]

    return {
        "n_congruent": int((yt == 0).sum()),
        "n_masked": int((yt == 1).sum()),
        "masking_roc_auc": round(float(roc_auc_score(yt, sc)), 3),
        "masking_threshold": round(float(threshold), 3),
        "masking_sensitivity": round(sensitivity, 3),
        "masking_false_alarm_rate": round(false_alarm, 3),
        "masking_balanced_acc": round((sensitivity + 1.0 - false_alarm) / 2.0, 3),
        "masking_acc": round(float(accuracy_score(yt, preds)), 3),
        "masking_f1": round(float(f1_score(yt, preds)), 3),
        "mean_score_congruent": round(float(sc[yt == 0].mean()), 3),
        "mean_score_masked": round(float(sc[yt == 1].mean()), 3),
        "vsa_polygraph_comparison": {
            "n_low_risk_measured": sum(v["vsa_polygraph_score"] is not None for v in low_vsa),
            "n_critical_risk_measured": sum(v["vsa_polygraph_score"] is not None for v in crit_vsa),
            **{f"{grp}_mean_{short}": mean_measured(vals, key)
               for short, key in (("jitter_pct", "jitter_pct"), ("shimmer_pct", "shimmer_pct"), ("vsa_score", "vsa_polygraph_score"))
               for grp, vals in (("low_risk", low_vsa), ("critical_risk", crit_vsa))},
        },
    }


def save_multimodal_charts(summary: dict, e_true: np.ndarray, fused_pe: torch.Tensor, out_dir: Path,
                           face_label: str = "MobileNetV3+BiGRU") -> None:
    # 1) Modality karşılaştırma grafiği: Ses vs Görüntü vs Çok Kipli Füzyon
    modes = ["audio_clean", "video_only", "fusion_clean", "fusion_noisy", "fusion_phone"]
    labels = ["Sadece Ses\n(Temiz)", f"Sadece Görüntü\n({face_label})", "Ses + Görüntü\n(Temiz Füzyon)",
              "Ses + Görüntü\n(Gürültülü Ses)", "Ses + Görüntü\n(Telefon Sesi)"]
    x = np.arange(len(modes))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    for idx_m, (mk, ml, col) in enumerate([
        ("emotion_acc", "Duygu Doğruluğu (8 Sınıf)", "#2e75b6"),
        ("threat_acc", "Adli Tehdit Doğruluğu (3 Sınıf)", "#1f4e79"),
        ("intensity_acc", "Stres Yoğunluğu Doğruluğu", "#c62828"),
    ]):
        vals = [summary[m][mk] * 100 for m in modes]
        bars = ax.bar(x + (idx_m - 1) * w, vals, w, label=ml, color=col)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.9, f"%{b.get_height():.1f}",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 109); ax.set_ylabel("Test Doğruluğu (%)")
    ax.set_title("Tek Kipli (Ses / Görüntü) ve Çok Kipli (Ses + Görüntü) Adli Analiz Karşılaştırması")
    ax.legend(loc="lower right"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "multimodal_comparison.png", dpi=150)
    plt.close(fig)

    # 2) Çok kipli füzyon 8-duygu karmaşıklık matrisi
    e_pred = fused_pe.argmax(1).numpy()
    emo_labels = [C.EMOTION_TR[e] for e in C.EMOTION_NAMES]
    cm = confusion_matrix(e_true, e_pred, labels=list(range(len(emo_labels))), normalize="true")
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ConfusionMatrixDisplay(cm, display_labels=emo_labels).plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_title("Çok Kipli (Ses + Görüntü) Karmaşıklık Matrisi – 8 Duygu")
    fig.tight_layout()
    fig.savefig(out_dir / "cm_multimodal_emotion.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    args = ap.parse_args()

    torch.manual_seed(C.SEED); np.random.seed(C.SEED)
    n_cpu = os.cpu_count() or 4
    torch.set_num_threads(min(6, max(1, n_cpu // 2 if n_cpu >= 8 else n_cpu)))
    device = "cpu"

    vdata = prepare_or_load_video_cache(
        C.DATA_PROCESSED / "video_speech.npz", C.DATA_PROCESSED / "metadata.csv"
    )

    print(f"Kare kesimi: {vdata['crop_mode']} (face: bulunan yüz kutusu, center: görüntünün ortası)", flush=True)
    tr_m = vdata["split"] == "train"
    va_m = vdata["split"] == "val"
    te_m = vdata["split"] == "test"

    v_ckpt_path = C.MODELS_DIR / "best_video_model.pt"
    print(f"Görüntü Mimarisi (ForensicVideoNet: BiGRU + Temporal Attention) eğitiliyor ({args.epochs} epoch)...", flush=True)
    v_ckpt = fit_video(vdata, tr_m, va_m, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=device)
    torch.save(v_ckpt, v_ckpt_path)
    vnet = ForensicVideoNet().to(device)
    va_loader = video_loader(vdata, va_m, v_ckpt["mean"], v_ckpt["std"])
    te_loader = video_loader(vdata, te_m, v_ckpt["mean"], v_ckpt["std"])
    vnet.load_state_dict(v_ckpt["state_dict"])
    ev_va, iv_va, pv_e_va, pv_i_va = predict_video(vnet, va_loader, device)
    ev_te, iv_te, pv_e_te, pv_i_te = predict_video(vnet, te_loader, device)

    # Ses modelini yükle ve birebir aynı dosya sırasıyla hizala
    a_ckpt = torch.load(C.MODELS_DIR / "best_model.pt", map_location=device, weights_only=False)
    anet = ForensicAudioNet(aux_dim=int(a_ckpt["aux_dim"])).to(device).eval()
    anet.load_state_dict(a_ckpt["state_dict"])
    val_npz = load_split(C.DATA_PROCESSED / "val.npz")
    test_npz = load_split(C.DATA_PROCESSED / "test.npz")

    def _aligned_audio_preds(npz_dict: dict, target_files: np.ndarray, variant_id: int):
        v_mask = npz_dict["variant"] == variant_id
        sub = {k: v[v_mask] for k, v in npz_dict.items()}
        order = {fn: idx for idx, fn in enumerate(sub["filename"].astype(str))}
        perm = np.array([order[str(fn)] for fn in target_files])
        aligned = {k: v[perm] for k, v in sub.items()}
        dl = DataLoader(
            SpectrogramDataset(aligned, a_ckpt["mean"], a_ckpt["std"], a_ckpt["aux_mean"], a_ckpt["aux_std"], False),
            batch_size=128, shuffle=False,
        )
        return predict_audio(anet, dl, device, tta=True)

    _, _, pa_e_va, pa_i_va = _aligned_audio_preds(val_npz, vdata["filename"][va_m], 0)

    # Doğrulama (val) kümesinde en iyi Ses/Görüntü füzyon ağırlığını seç
    best_w, best_f_sc = 0.45, -1.0
    for w_cand in (0.25, 0.35, 0.45, 0.50, 0.60):
        pe_f = w_cand * pa_e_va + (1.0 - w_cand) * pv_e_va
        pi_f = calibrate_intensity_probs(pe_f, w_cand * pa_i_va + (1.0 - w_cand) * pv_i_va)
        mf = compute_metrics(ev_va, iv_va, pe_f, pi_f)
        f_sc = (mf["emotion_acc"] + mf["threat_acc"] + mf["intensity_f1"]) / 3.0
        if f_sc > best_f_sc:
            best_f_sc, best_w = f_sc, w_cand

    # Maskeleme eşiği de yalnızca doğrulama kümesinde seçilir; panel kayıt dosyasındaki aynı eşiği kullanır
    print("Maskeleme uyarı eşiği doğrulama kümesinde seçiliyor...", flush=True)
    mask_val = evaluate_masking_detector(
        pa_e_va.numpy(), pa_i_va.numpy(), pv_e_va.numpy(), pv_i_va.numpy(),
        vdata["actor"][va_m], vdata["threat"][va_m], vdata["audio_path"][va_m], audio_weight=best_w,
    )
    mask_thr = mask_val["masking_threshold"]
    torch.save({**v_ckpt, "fusion_audio_weight": best_w, "masking_threshold": mask_thr}, v_ckpt_path)

    # Test kümesi: Sadece Ses vs Sadece Görüntü vs Çok Kipli Füzyon (Temiz / Gürültülü / Telefon)
    clean_Metric = lambda d: {k: round(float(v), 4) for k, v in d.items() if not k.startswith("_")}
    vid_m = clean_Metric(compute_metrics(ev_te, iv_te, pv_e_te, pv_i_te))

    summary = {
        "best_video_epoch": int(v_ckpt["epoch"]), "fusion_audio_weight": best_w, "crop_mode": str(vdata["crop_mode"]),
        "split": describe_split(vdata["actor"][tr_m], vdata["actor"][te_m], int(te_m.sum())),
        "video_only": vid_m,
    }
    pa_clean_e, pa_clean_i = None, None
    fused_clean_pe = None
    for v_id, v_name in enumerate(C.VARIANTS):
        ea, ia, pa_e, pa_i = _aligned_audio_preds(test_npz, vdata["filename"][te_m], v_id)
        assert np.array_equal(ea, ev_te)
        if v_name == "clean":
            pa_clean_e, pa_clean_i = pa_e, pa_i
        summary[f"audio_{v_name}"] = clean_Metric(compute_metrics(ea, ia, pa_e, pa_i))
        pe_f = best_w * pa_e + (1.0 - best_w) * pv_e_te
        pi_f = calibrate_intensity_probs(pe_f, best_w * pa_i + (1.0 - best_w) * pv_i_te)
        if v_name == "clean":
            fused_clean_pe = pe_f
        summary[f"fusion_{v_name}"] = clean_Metric(compute_metrics(ev_te, iv_te, pe_f, pi_f))

    # Duygu Maskeleme / Sızıntı Tespiti ve VSA Poligraf değerlendirmesi
    print("Duygu Maskeleme / Akustik Sızıntı ve VSA Poligraf değerlendirmesi çalıştırılıyor...", flush=True)
    mask_eval = evaluate_masking_detector(
        pa_clean_e.numpy(), pa_clean_i.numpy(),
        pv_e_te.numpy(), pv_i_te.numpy(),
        vdata["actor"][te_m], vdata["threat"][te_m], vdata["audio_path"][te_m],
        audio_weight=best_w, threshold=mask_thr,
    )
    summary["masking_and_polygraph_eval"] = mask_eval

    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.REPORTS_DIR / "multimodal_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_multimodal_charts(summary, ev_te, fused_clean_pe, C.REPORTS_DIR)

    print(f"\n=== ÇOK KİPLİ (SES + GÖRÜNTÜ) TEST SONUÇLARI (n={int(te_m.sum())} Tekil Test Kaydı) ===", flush=True)
    for k in ("audio_clean", "video_only", "fusion_clean", "audio_noisy", "fusion_noisy", "audio_phone", "fusion_phone"):
        r = summary[k]
        print(f"{k:15s} -> Duygu Acc=%{r['emotion_acc']*100:.1f} | Tehdit Acc=%{r['threat_acc']*100:.1f} | "
              f"Stres Acc=%{r['intensity_acc']*100:.1f} (F1=%{r['intensity_f1']*100:.1f})", flush=True)
    print("\n=== DUYGU MASKELEME & VSA POLİGRAF SONUÇLARI ===", flush=True)
    print(json.dumps(mask_eval, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
