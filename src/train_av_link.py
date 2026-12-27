"""Ses-Yüz Bağ Modeli'nin verisi, eğitimi ve 24 aktörle çapraz ölçümü.

Kullanım:
    python -m src.train_av_link --prepare
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from . import config as C
from .augment import apply_variant
from .av_link import (AVLinkNet, FPS, audio_frames, best_lag, lag_similarity, link_score, link_timeline, lower_face_crops,
                      read_frames)
from .cross_validate import CV_DIR, N_FOLDS, _init_worker, fold_actors
from .features import load_audio

CACHE = C.DATA_PROCESSED / "av_link.npz"
# RAVDESS'in ayrı ses dosyaları, aynı kaydın sesli videosundaki sese göre her kayıtta 1 kare (33.3 ms) öndedir (30 kayıtta ölçüldü)
WAV_DELAY = int(round(C.SAMPLE_RATE / FPS))


def _extract(args: tuple[str, str, str]):
    video, wav, name = args
    cv2.setNumThreads(1)
    crops = lower_face_crops(read_frames(video))
    y = np.pad(load_audio(wav), (WAV_DELAY, 0))
    feats = []
    for v in C.VARIANTS:
        rng = np.random.default_rng(zlib.crc32(f"{name}|{v}|{C.SEED}".encode()))
        feats.append(audio_frames(apply_variant(y, C.SAMPLE_RATE, v, rng, []), len(crops)))
    # Konuşma maskesi temiz sesten alınır; panelde yalnızca eldeki ses vardır, bu yüzden varyant maskeleri de saklanır
    return crops, np.stack([f[0] for f in feats]).astype(np.float16), np.stack([f[1] for f in feats])


def prepare(workers: int = 3) -> None:
    d = np.load(C.DATA_PROCESSED / "video_speech.npz")
    jobs = [(str(v), str(a), str(f)) for v, a, f in zip(d["video_path"], d["audio_path"], d["filename"])]
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(1,)) as ex:
        res = []
        for n, r in enumerate(ex.map(_extract, jobs, chunksize=4), 1):
            res.append(r)
            if n % 200 == 0:
                print(f"{n}/{len(jobs)} video", flush=True)
    np.savez(CACHE, crops=np.concatenate([r[0] for r in res]), audio=np.concatenate([r[1] for r in res], 1),
             speech=np.concatenate([r[2] for r in res], 1), start=np.cumsum([0] + [len(r[0]) for r in res]),
             filename=d["filename"], actor=d["actor"])
    print(f"{len(res)} video -> {CACHE}", flush=True)


# --- Eğitim ------------------------------------------------------------------------------------------
class ClipStore:
    """Önbellekteki kayıtlar; i. kaydın kareleri start[i]:start[i+1] aralığındadır."""
    def __init__(self):
        with np.load(CACHE) as d:
            self.crops, self.audio, self.speech, self.start = d["crops"], d["audio"], d["speech"], d["start"]
            self.file, self.actor = d["filename"].astype(str), d["actor"]
        self.sentence = np.array([int(f.split("-")[4]) for f in self.file])

    def clip(self, i: int, variant: int = 0):
        s = slice(self.start[i], self.start[i + 1])
        return self.crops[s], self.audio[variant, s].astype(np.float32), self.speech[variant, s]


def _train_batch(st: ClipStore, by_actor: dict, rng, n_actors: int, per_actor: int, T: int):
    """Aynı aktörün `per_actor` kaydından T karelik parçalar; olumsuz örnekler hep aynı kişidendir."""
    V, A, M = [], [], []
    for act in rng.choice(list(by_actor), n_actors, replace=False):
        for i in rng.choice(by_actor[act], per_actor, replace=False):
            v, a, _ = st.clip(i, int(rng.integers(len(C.VARIANTS))))
            m = st.clip(i, 0)[2]                              # eğitimde konuşma maskesi temiz sesten
            first, last = np.flatnonzero(m)[[0, -1]]
            s = int(np.clip(rng.integers(first - T // 2, max(first, last - T // 2) + 1), 0, max(0, len(v) - T)))
            v, a, m = v[s:s + T].astype(np.float32), a[s:s + T], m[s:s + T]
            if len(v) < T:
                pad = T - len(v)
                v, a, m = np.pad(v, ((0, pad), (0, 0), (0, 0)), "edge"), np.pad(a, ((0, pad), (0, 0))), np.pad(m, (0, pad))
            if rng.random() < 0.5:
                v = v[:, :, ::-1]
            dy, dx = rng.integers(-3, 4, 2)
            v = np.roll(v, (dy, dx), (1, 2))
            v = 255.0 * (np.clip(v, 0, 255) / 255.0) ** rng.uniform(0.7, 1.4) + rng.normal(0, 4.0, v.shape)
            a = a.copy()
            f0 = int(rng.integers(0, 56)); a.reshape(T, -1, 64)[:, :, f0:f0 + int(rng.integers(0, 9))] = 0.0
            V.append(v.astype(np.float32)); A.append(a); M.append(m)
    return torch.from_numpy(np.stack(V)), torch.from_numpy(np.stack(A)), torch.from_numpy(np.stack(M))


def link_loss(ev: torch.Tensor, ea: torch.Tensor, m: torch.Tensor, scale: torch.Tensor, per_actor: int) -> torch.Tensor:
    """Yüz karesi, aynı kişinin bütün ses kareleri arasından kendi anını bulmalı (ve tersi)."""
    B, T, _ = ev.shape
    t = torch.arange(T).repeat(per_actor)
    c = torch.arange(per_actor).repeat_interleave(T)
    near = (c[:, None] == c[None]) & ((t[:, None] - t[None]).abs() == 1)   # komşu kare ne doğru ne yanlış sayılır
    target, total = torch.arange(per_actor * T), 0.0
    for g in range(0, B, per_actor):
        s = scale * ev[g:g + per_actor].flatten(0, 1) @ ea[g:g + per_actor].flatten(0, 1).T
        s = s.masked_fill(near, -1e4)
        q = m[g:g + per_actor].flatten()
        total = total + nn.functional.cross_entropy(s[q], target[q]) + nn.functional.cross_entropy(s.T[q], target[q])
    return total / (2 * B // per_actor)


@torch.no_grad()
def embed(net: AVLinkNet, st: ClipStore, ids) -> dict:
    """Her kayıt için yüz vektörleri ve üç ses koşulunun vektörleri."""
    net.eval()
    out = {}
    for i in ids:
        v, _, _ = st.clip(i)
        a = np.stack([st.clip(i, k)[1] for k in range(len(C.VARIANTS))])
        out[int(i)] = (net.encode_video(torch.from_numpy(v.astype(np.float32))[None])[0].numpy(),
                       net.encode_audio(torch.from_numpy(a)).numpy(), np.stack([st.clip(i, k)[2] for k in range(len(C.VARIANTS))]))
    return out


def _fit_len(x: np.ndarray, T: int, shift: int = 0) -> np.ndarray:
    """Sesi `shift` kare geciktirip T kareye getirir; dışarıda kalan kısım boştur."""
    out = np.zeros((T, *x.shape[1:]), x.dtype)
    a, b = max(0, shift), min(T, len(x) + shift)
    if b > a:
        out[a:b] = x[a - shift:b - shift]
    return out


SHIFTS = (3, 6, 9, 15)     # kare: 0.1, 0.2, 0.3, 0.5 sn


def build_cases(st: ClipStore, emb: dict, variant: int, seed: int = C.SEED) -> dict:
    """Gerçek kayıtlar ve bilerek bozulmuş halleri: {durum: [(yüz, ses, konuşma, değişen kareler)]}."""
    rng = np.random.default_rng(seed)
    cases = {k: [] for k in ("original", "swap_other_sentence", "swap_same_sentence", "partial", *(f"shift_{s}" for s in SHIFTS))}
    ids = np.array(sorted(emb))
    for i in ids:
        ev, EA, SP = emb[i]
        ea, sp, T = EA[variant], SP[variant], len(ev)
        cases["original"].append((ev, ea, sp, None))
        for s in SHIFTS:
            k = s * int(rng.choice([-1, 1]))
            cases[f"shift_{s}"].append((ev, _fit_len(ea, T, k), _fit_len(sp, T, k), k))
        same = ids[(st.actor[ids] == st.actor[i]) & (ids != i)]
        onset = np.flatnonzero(SP[0])[0]
        for name, pool in (("swap_other_sentence", same[st.sentence[same] != st.sentence[i]]),
                           ("swap_same_sentence", same[st.sentence[same] == st.sentence[i]])):
            j = int(rng.choice(pool))
            k = int(onset - np.flatnonzero(emb[j][2][0])[0])   # en zor hal: takılan sesin başlangıcı hizalanır
            cases[name].append((ev, _fit_len(emb[j][1][variant], T, k), _fit_len(emb[j][2][variant], T, k), None))
        # 1 saniyelik bölüm, aynı kişinin başka kaydının konuşmasıyla değiştirilir
        sp0, j = np.flatnonzero(SP[0]), int(rng.choice(same))
        src = np.flatnonzero(emb[j][2][0])
        a = int(rng.integers(sp0[0], max(sp0[0], sp0[-1] - FPS) + 1)); b = min(T, a + FPS)
        s = int(np.clip(rng.integers(src[0], max(src[0], src[-1] - FPS) + 1), 0, len(emb[j][0]) - (b - a)))
        ea2, sp2, changed = ea.copy(), sp.copy(), np.zeros(T, bool)
        ea2[a:b], sp2[a:b], changed[a:b] = emb[j][1][variant][s:s + b - a], emb[j][2][variant][s:s + b - a], True
        cases["partial"].append((ev, ea2, sp2, changed))
    return cases


def scores(rows: list) -> np.ndarray:
    return np.array([link_score(lag_similarity(v, a), sp) for v, a, sp, _ in rows])


def _auc(orig: np.ndarray, fake: np.ndarray) -> float:
    o, f = orig[np.isfinite(orig)], fake[np.isfinite(fake)]
    return float(roc_auc_score(np.r_[np.zeros(len(o)), np.ones(len(f))], -np.r_[o, f]))


def fit_link(st: ClipStore, tr: np.ndarray, va: np.ndarray, *, seed: int = C.SEED, epochs: int = 30, steps: int = 40,
             lr: float = 1.5e-3, n_actors: int = 4, per_actor: int = 6, T: int = 50, verbose: bool = True) -> dict:
    """Bağ modelini eğitir; doğrulama aktörlerinde bozulmuş sesi en iyi ayıran epoch'u döndürür."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    by_actor = {a: np.flatnonzero(tr & (st.actor == a)) for a in np.unique(st.actor[tr])}
    net = AVLinkNet()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.15)
    best = {"val_auc": -1.0}
    for ep in range(1, epochs + 1):
        net.train(); t0, tot = time.time(), 0.0
        for _ in range(steps):
            v, a, m = _train_batch(st, by_actor, rng, n_actors, per_actor, T)
            loss = link_loss(net.encode_video(v), net.encode_audio(a), m, net.log_temp.exp().clamp(5, 50), per_actor)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step(); sched.step()
            tot += loss.item()
        if ep % 2 and ep != epochs:
            continue
        cs = build_cases(st, embed(net, st, np.flatnonzero(va)), 0)
        o = scores(cs["original"])
        auc = float(np.mean([_auc(o, scores(cs[k])) for k in ("swap_other_sentence", "swap_same_sentence", "shift_3", "shift_6")]))
        if verbose:
            print(f"[Bağ {ep:02d}/{epochs}] kayıp={tot / steps:.3f} | val AUC={auc:.3f} | {time.time() - t0:.0f} sn/epoch", flush=True)
        if auc > best["val_auc"]:
            best = {"state_dict": {k: x.detach().clone() for k, x in net.state_dict().items()}, "epoch": ep, "seed": seed, "val_auc": auc}
    return {**best, **link_thresholds(st, best, va)}


def link_thresholds(st: ClipStore, ckpt: dict, va: np.ndarray) -> dict:
    """Eşikler yalnızca doğrulama aktörlerinin gerçek kayıtlarından seçilir.

    Panel, kaydın temiz mi gürültülü mü olduğunu bilmez. Bu yüzden tek eşik, her ses koşulunda ayrı ayrı
    yanlış alarm en fazla LINK_MAX_FALSE_ALARM olacak biçimde seçilir (en kötü koşul belirler).
    """
    net = AVLinkNet()
    net.load_state_dict(ckpt["state_dict"])
    emb = embed(net, st, np.flatnonzero(va))
    org = [build_cases(st, emb, k)["original"] for k in range(len(C.VARIANTS))]
    tl = [np.concatenate([link_timeline(lag_similarity(v, a), s) for v, a, s, _ in o]) for o in org]
    return {"threshold": float(min(np.nanquantile(scores(o), C.LINK_MAX_FALSE_ALARM) for o in org)),
            "timeline_threshold": float(min(np.nanquantile(t, 0.05) for t in tl))}


def evaluate_link(st: ClipStore, ckpt: dict, te: np.ndarray) -> dict:
    net = AVLinkNet()
    net.load_state_dict(ckpt["state_dict"])
    emb, out = embed(net, st, np.flatnonzero(te)), {}
    for vi, vn in enumerate(C.VARIANTS):
        cs = build_cases(st, emb, vi)
        o = scores(cs["original"])
        r = {"false_alarm": float(np.mean(o < ckpt["threshold"])),
             "lag_correct_original": float(np.mean([abs(best_lag(lag_similarity(v, a), s)) <= 1 for v, a, s, _ in cs["original"]]))}
        for k in cs:
            if k not in ("original", "partial"):
                f = scores(cs[k])
                r[k] = {"auc": _auc(o, f), "catch": float(np.mean(f < ckpt["threshold"]))}
            if k.startswith("shift_"):
                r[k]["lag_correct"] = float(np.mean([abs(best_lag(lag_similarity(v, a), s) - sh) <= 1 for v, a, s, sh in cs[k]]))
        tl = [(link_timeline(lag_similarity(v, a), s), ch) for v, a, s, ch in cs["partial"]]
        x, y = np.concatenate([t for t, _ in tl]), np.concatenate([c for _, c in tl])
        ok = np.isfinite(x)
        r["partial_frame_auc"] = float(roc_auc_score(y[ok], -x[ok]))
        out[vn] = r
    return out


def link_path(fold: int) -> Path:
    return CV_DIR / f"link_f{fold}.pt"


def run_fold(fold: int) -> str:
    t0, st = time.time(), ClipStore()
    val, test = fold_actors(fold)
    va, te = np.isin(st.actor, val), np.isin(st.actor, test)
    ckpt = fit_link(st, ~(va | te), va, verbose=False)
    torch.save({**ckpt, "test": evaluate_link(st, ckpt, te)}, link_path(fold))
    return f"bağ kat {fold + 1}: epoch {ckpt['epoch']}, val AUC {ckpt['val_auc']:.3f}, {time.time() - t0:.0f} sn"


def summarize() -> dict:
    tests = [torch.load(link_path(f), weights_only=False)["test"] for f in range(N_FOLDS)]

    def agg(get):
        x = np.array([get(t) for t in tests])
        return {"mean": round(float(x.mean()), 3), "fold_std": round(float(x.std(ddof=1)), 3), "by_fold": x.round(3).tolist()}
    out = {}
    for vn in C.VARIANTS:
        ref = tests[0][vn]
        out[vn] = {k: ({m: agg(lambda t: t[vn][k][m]) for m in ref[k]} if isinstance(ref[k], dict) else agg(lambda t: t[vn][k])) for k in ref}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="Videolardan yüz ve ses özniteliklerini çıkar")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rethreshold", action="store_true", help="Kayıtlı katların eşiklerini yeniden seç ve yeniden ölç")
    args = ap.parse_args()
    if args.prepare or not CACHE.exists():
        prepare(args.workers)
    CV_DIR.mkdir(parents=True, exist_ok=True)
    if args.rethreshold:
        _init_worker(args.threads)
        st = ClipStore()
        for f in range(N_FOLDS):
            ck = torch.load(link_path(f), weights_only=False)
            val, test = fold_actors(f)
            ck.update(link_thresholds(st, ck, np.isin(st.actor, val)))
            ck["test"] = evaluate_link(st, ck, np.isin(st.actor, test))
            torch.save(ck, link_path(f))
            print(f"bağ kat {f + 1}: eşik {ck['threshold']:.3f}", flush=True)
    # Panelin modeli asıl bölmenin katıdır (eğitim 1-18, doğrulama 19-20, test 21-24)
    main_fold = next(f for f in range(N_FOLDS) if fold_actors(f)[1] == C.TEST_ACTORS)
    folds = [f for f in range(N_FOLDS) if not link_path(f).exists()]
    if folds:
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=_init_worker, initargs=(args.threads,)) as ex:
            for fu in as_completed([ex.submit(run_fold, f) for f in folds]):
                print(fu.result(), flush=True)
    ck = torch.load(link_path(main_fold), weights_only=False)
    torch.save({k: ck[k] for k in ("state_dict", "epoch", "seed", "val_auc", "threshold", "timeline_threshold")}, C.AV_LINK_PATH)
    out = summarize()
    (C.REPORTS_DIR / "av_link_metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
