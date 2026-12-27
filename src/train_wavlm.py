"""WavLM tabanlı ses modeli: temel sabit kalır, üstündeki küçük sınıflandırıcı RAVDESS ile eğitilir.

Kullanım:
    python -m src.train_wavlm --extract     # bir kez; kesilirse kaldığı yerden sürer
    python -m src.train_wavlm               # 24 aktörle çapraz ölçüm
"""
from __future__ import annotations

import argparse
import zlib

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import config as C
from .augment import apply_variant, load_noise_bank
from .cross_validate import CV_DIR, N_FOLDS, SEEDS, _audio_all, _init_worker, fold_actors, pred_path
from .features import fix_length, load_audio
from .model import calibrate_intensity_probs, threat_probs
from .train import metrics
from .wavlm_features import DIM, N_LAYERS, WavLMEncoder, WavLMHead

FEATS = C.DATA_PROCESSED / "wavlm_feats.npy"      # (kayıt, 13, 1536) float16
DONE = C.DATA_PROCESSED / "wavlm_done.npy"
INDEX = C.DATA_PROCESSED / "wavlm_index.csv"


def extract(batch: int = 4) -> None:
    """Asıl ses modelinin gördüğü aynı 3 saniyelik parçalar ve aynı gürültü/telefon koşulları kullanılır."""
    meta = pd.read_csv(C.DATA_PROCESSED / "metadata.csv")
    meta = meta[meta.vocal_channel == 1].reset_index(drop=True)
    if not INDEX.exists():
        meta.to_csv(INDEX, index=False)
        np.lib.format.open_memmap(FEATS, "w+", np.float16, (len(meta), N_LAYERS, 2 * DIM)).flush()
        np.save(DONE, np.zeros(len(meta), bool))
    assert (pd.read_csv(INDEX)[["file", "variant"]].values == meta[["file", "variant"]].values).all()
    X, done, bank, enc = np.load(FEATS, mmap_mode="r+"), np.load(DONE), load_noise_bank(), WavLMEncoder()
    todo = np.flatnonzero(~done)
    print(f"Kalan: {len(todo)}/{len(meta)}", flush=True)
    for n, k in enumerate(range(0, len(todo), batch)):
        ids, waves = todo[k:k + batch], []
        for i in ids:
            r = meta.iloc[i]
            rng = np.random.default_rng(zlib.crc32(f"{r.file}|{r.variant}|{C.SEED}".encode()))
            waves.append(apply_variant(fix_length(load_audio(r.path)), C.SAMPLE_RATE, r.variant, rng, bank))
        X[ids] = enc.encode(np.stack(waves))
        done[ids] = True
        if n % 50 == 49 or k + batch >= len(todo):
            X.flush(); np.save(DONE, done)
            print(f"{done.sum()}/{len(meta)}", flush=True)


def load_features() -> dict:
    """WavLM sayılarını, asıl modelin prosodik öznitelikleriyle aynı kayıt ve koşulda eşleştirir."""
    idx = pd.read_csv(INDEX)
    assert np.load(DONE).all(), "WavLM öznitelikleri eksik; önce --extract çalıştırın."
    d = _audio_all()
    pos = {(f, v): i for i, (f, v) in enumerate(zip(d["filename"].astype(str), d["variant"]))}
    q = np.array([pos[(f, C.VARIANTS.index(v))] for f, v in zip(idx.file, idx.variant)])
    return {"X": np.load(FEATS).astype(np.float32), **{k: d[k][q] for k in ("aux", "emotion", "intensity", "actor", "variant", "filename")}}


def fit_head(d: dict, tr: np.ndarray, va: np.ndarray, *, seed: int = C.SEED, epochs: int = 40, lr: float = 1e-3) -> dict:
    torch.manual_seed(seed)
    X, aux = torch.from_numpy(d["X"][tr]), torch.from_numpy(d["aux"][tr].astype(np.float32))
    ey, iy = torch.from_numpy(d["emotion"][tr]), torch.from_numpy(d["intensity"][tr])
    stats = (X.mean(0, keepdim=True), X.std(0, keepdim=True) + 1e-4, aux.mean(0, keepdim=True), aux.std(0, keepdim=True) + 1e-5)
    X, aux = (X - stats[0]) / stats[1], (aux - stats[2]) / stats[3]
    e2t = torch.tensor([C.EMOTION_TO_THREAT[n] for n in C.EMOTION_NAMES])
    w = lambda y, n: (c := torch.bincount(y, minlength=n).float()).sum() / (n * c.clamp_min(1))
    ce_e, ce_i = nn.CrossEntropyLoss(weight=w(ey, 8), label_smoothing=0.05), nn.CrossEntropyLoss(label_smoothing=0.04)
    nll = nn.NLLLoss(weight=w(e2t[ey], 3))
    net = WavLMHead()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, 2e-5)
    best = {"score": -1.0}
    for ep in range(1, epochs + 1):
        net.train()
        for b in torch.randperm(len(X)).split(64):
            a = aux[b] + 0.04 * torch.randn(len(b), aux.shape[1])
            a[:, :3] += 0.2 * torch.randn(len(b), 1)
            le, li = net(X[b], a)
            pt = threat_probs(torch.softmax(le, 1)).clamp_min(1e-6)
            loss = ce_e(le, ey[b]) + 0.7 * nll(torch.log(pt), e2t[ey[b]]) + ce_i(li, iy[b])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        ck = {"state_dict": {k: v.clone() for k, v in net.state_dict().items()}, "stats": stats, "epoch": ep, "seed": seed}
        m = metrics(d["emotion"][va], d["intensity"][va], *predict_head(ck, d, va))
        s = (m["emotion_f1"] + m["threat_acc"] + m["intensity_f1"]) / 3.0
        if s > best["score"]:
            best = {**ck, "score": s}
    return best


@torch.no_grad()
def predict_head(ck: dict, d: dict, m: np.ndarray):
    net = WavLMHead().eval()
    net.load_state_dict(ck["state_dict"])
    xm, xs, am, as_ = ck["stats"]
    le, li = net((torch.from_numpy(d["X"][m]) - xm) / xs, (torch.from_numpy(d["aux"][m].astype(np.float32)) - am) / as_)
    pe = torch.softmax(le, 1)
    return pe, calibrate_intensity_probs(pe, torch.softmax(li, 1))


def cross_validate() -> None:
    d = load_features()
    CV_DIR.mkdir(parents=True, exist_ok=True)
    for f in range(N_FOLDS):
        val, test = fold_actors(f)
        va, te = np.isin(d["actor"], val), np.isin(d["actor"], test)
        for s in SEEDS:
            if pred_path("wavlm", f, s).exists():
                continue
            ck, out = fit_head(d, ~(va | te), va, seed=s), {}
            for name, m in (("val", va), ("test", te)):
                pe, pi = predict_head(ck, d, m)
                out |= {f"{name}_pe": pe.numpy(), f"{name}_pi": pi.numpy(), f"{name}_file": d["filename"][m], f"{name}_variant": d["variant"][m]}
            np.savez_compressed(pred_path("wavlm", f, s), epoch=ck["epoch"], **out)
            print(f"wavlm kat {f + 1} başlangıç {s}: epoch {ck['epoch']}, val skor {ck['score']:.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    _init_worker(args.threads)
    extract() if args.extract else cross_validate()
