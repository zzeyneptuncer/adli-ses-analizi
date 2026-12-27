"""Aktör bazlı 6 katlı çapraz ölçüm: 24 aktörün her biri, onu hiç görmemiş bir modelle bir kez test edilir.

Her katta 4 aktör test, ondan önceki 2 aktör doğrulama, kalan 18 aktör eğitimdir (6. kat, projenin asıl bölmesidir).
Aynı tahminlerle tek model ile 5 modelin ortalaması da karşılaştırılır. Yarıda kesilirse kaldığı yerden sürer.

Kullanım:
    python -m src.cross_validate            # kesilirse aynı komut kaldığı yerden sürer
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config as C
from .dataset import SpectrogramDataset, compute_aux_stats, compute_norm_stats, load_split
from .model import ForensicAudioNet, calibrate_intensity_probs
from .train import fit_audio, metrics, predict

N_FOLDS = 6
SEEDS = (42, 43, 44, 45, 46)
FUSION_WEIGHTS = (0.25, 0.35, 0.45, 0.50, 0.60)
CV_DIR = C.DATA_PROCESSED / "cv"
METRIC_KEYS = ("emotion_acc", "threat_acc", "intensity_acc")


def fold_actors(fold: int) -> tuple[list[int], list[int]]:
    """(doğrulama, test) aktörleri. Tek numaralar erkek, çiftler kadındır; her küme cinsiyet dengelidir."""
    test = [4 * fold + k for k in (1, 2, 3, 4)]
    return [(test[0] - 3) % 24 + 1, (test[0] - 2) % 24 + 1], test


def load_songs_of_heldout_actors() -> dict:
    """Asıl bölmede eğitime girmeyen 19-24. aktörlerin şarkı kayıtları; diğer katlarda eğitim verisidir."""
    path = CV_DIR / "songs_19_24.npz"
    if not path.exists():
        from .prepare_data import _iter_wavs, _process
        from .labels import parse_filename
        rows = {}
        for p in _iter_wavs(C.DATA_RAW):
            lab = parse_filename(p.name)
            if lab is not None and lab.is_audio_only and not lab.is_speech_audio and lab.actor in C.VAL_ACTORS + C.TEST_ACTORS:
                rows.setdefault(p.name, (str(p), lab.to_dict()))
        print(f"{len(rows)} şarkı kaydının öznitelikleri çıkarılıyor...", flush=True)
        with ProcessPoolExecutor(4) as ex:
            feats = list(ex.map(_process, [(p, n) for n, (p, _) in rows.items()], chunksize=8))
        out = {k: [] for k in ("X", "aux", "emotion", "intensity", "threat", "actor", "variant", "filename")}
        for (name, (_, lab)), (mels, auxs) in zip(rows.items(), feats):
            for v in range(len(C.VARIANTS)):
                for k, val in (("X", mels[v]), ("aux", auxs[v]), ("emotion", lab["emotion_idx"]), ("intensity", lab["intensity_idx"]),
                               ("threat", lab["threat_idx"]), ("actor", lab["actor"]), ("variant", v), ("filename", name)):
                    out[k].append(val)
        CV_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{k: np.array(v) for k, v in out.items()})
    return load_split(path)


_AUDIO: dict | None = None
_VIDEO: dict | None = None


def _init_worker(threads: int) -> None:
    torch.set_num_threads(threads)
    if os.name == "nt":   # saatler sürer; bilgisayar bu sırada kullanılabilir kalsın
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)   # BELOW_NORMAL


def _audio_all() -> dict:
    global _AUDIO
    if _AUDIO is None:
        parts = [load_split(C.DATA_PROCESSED / f"{s}.npz") for s in ("train", "val", "test")] + [load_songs_of_heldout_actors()]
        _AUDIO = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return _AUDIO


def _video_all() -> dict:
    global _VIDEO
    if _VIDEO is None:
        _VIDEO = load_split(C.DATA_PROCESSED / "video_speech.npz")
    return _VIDEO


def fold_audio(fold: int) -> tuple[dict, dict, dict]:
    """(eğitim, doğrulama, test). Şarkılar yalnızca eğitim aktörlerinden alınır; test ve doğrulama saf konuşmadır."""
    d = _audio_all()
    val, test = fold_actors(fold)
    speech = np.char.startswith(d["filename"].astype(str), "03-01-")
    va, te = np.isin(d["actor"], val) & speech, np.isin(d["actor"], test) & speech
    tr = ~np.isin(d["actor"], val + test)
    return tuple({k: v[m] for k, v in d.items()} for m in (tr, va, te))


def pred_path(kind: str, fold: int, seed: int) -> Path:
    return CV_DIR / f"{kind}_f{fold}_s{seed}.npz"


def run_job(kind: str, fold: int, seed: int) -> str:
    t0 = time.time()
    if kind == "audio":
        tr, va, te = fold_audio(fold)
        stats = (*compute_norm_stats(tr["X"]), *compute_aux_stats(tr["aux"]))
        ckpt, _ = fit_audio(tr, va, stats, seed=seed, verbose=False)
        net = ForensicAudioNet(aux_dim=ckpt["aux_dim"])
        net.load_state_dict(ckpt["state_dict"])
        out = {}
        for name, d in (("val", va), ("test", te)):
            dl = DataLoader(SpectrogramDataset(d, *stats, False), batch_size=128)
            _, _, pe, pi = predict(net, dl, "cpu", tta=True)
            out |= {f"{name}_pe": pe.numpy(), f"{name}_pi": pi.numpy(), f"{name}_file": d["filename"], f"{name}_variant": d["variant"]}
    else:
        from .train_video_and_fusion import fit_video, predict_video, video_loader
        from .video_model import ForensicVideoNet
        v = _video_all()
        val, test = fold_actors(fold)
        va, te = np.isin(v["actor"], val), np.isin(v["actor"], test)
        ckpt = fit_video(v, ~(va | te), va, seed=seed, verbose=False)
        net = ForensicVideoNet()
        net.load_state_dict(ckpt["state_dict"])
        out = {}
        for name, m in (("val", va), ("test", te)):
            _, _, pe, pi = predict_video(net, video_loader(v, m, ckpt["mean"], ckpt["std"]), "cpu")
            out |= {f"{name}_pe": pe.numpy(), f"{name}_pi": pi.numpy(), f"{name}_file": v["filename"][m]}
    p = pred_path(kind, fold, seed)
    tmp = p.with_name(p.stem + ".part.npz")   # yarıda kesilen yazma bitmiş sayılmasın
    np.savez_compressed(tmp, epoch=ckpt["epoch"], **out)
    os.replace(tmp, p)
    return f"{kind} kat {fold + 1} başlangıç {seed}: epoch {ckpt['epoch']}, {time.time() - t0:.0f} sn"


# --- Değerlendirme -------------------------------------------------------------------------------
def _labels(files: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from .labels import parse_filename
    labs = [parse_filename(str(f)).to_dict() for f in files]
    return tuple(np.array([x[k] for x in labs]) for k in ("emotion_idx", "intensity_idx", "actor"))


def _load(kind: str, fold: int, seeds, part: str) -> dict:
    ds = [load_split(pred_path(kind, fold, s)) for s in seeds]
    assert all((d[f"{part}_file"] == ds[0][f"{part}_file"]).all() for d in ds)
    out = {"file": ds[0][f"{part}_file"].astype(str), "pe": np.mean([d[f"{part}_pe"] for d in ds], 0),
           "pi": np.mean([d[f"{part}_pi"] for d in ds], 0)}
    if kind == "audio":
        out["variant"] = ds[0][f"{part}_variant"]
    return out


def _fuse(a: dict, v: dict, w: float) -> dict:
    pos = {f: i for i, f in enumerate(v["file"])}
    q = np.array([pos[f] for f in a["file"]])
    pe = w * a["pe"] + (1.0 - w) * v["pe"][q]
    pi = calibrate_intensity_probs(torch.from_numpy(pe), torch.from_numpy(w * a["pi"] + (1.0 - w) * v["pi"][q])).numpy()
    return {**a, "pe": pe, "pi": pi}


def _score(p: dict) -> dict:
    e, i, _ = _labels(p["file"])
    return {k: float(x) for k, x in metrics(e, i, torch.from_numpy(p["pe"]), torch.from_numpy(p["pi"])).items() if not k.startswith("_")}


def _sub(p: dict, m: np.ndarray) -> dict:
    return {k: v[m] for k, v in p.items()}


def _alarm_frame(p: dict):
    import pandas as pd
    e, i, _ = _labels(p["file"])
    e2t = np.array([C.EMOTION_TO_THREAT[n] for n in C.EMOTION_NAMES])
    t = np.stack([p["pe"][:, e2t == k].sum(1) for k in range(3)], 1)
    return pd.DataFrame({"t0": t[:, 0], "t1": t[:, 1], "t2": t[:, 2], "stress": p["pi"][:, 1], "silent": False,
                         "should_alarm": (e2t[e] == 2) | ((e2t[e] == 1) & (i == 1))})


def evaluate(seeds) -> dict:
    """Verilen başlangıçların ortalamasıyla her katı ölçer. Füzyon ağırlığı ve alarm eşiği yalnızca katın doğrulamasında seçilir."""
    from .calibrate_alarm import alarm_rates, select_thresholds
    res = {k: [] for k in ("audio_all", "audio_clean", "video", "fusion_clean", "alarm")}
    for f in range(N_FOLDS):
        a_va, a_te, v_va, v_te = (_load(k, f, seeds, p) for k, p in (("audio", "val"), ("audio", "test"), ("video", "val"), ("video", "test")))
        ac_va, ac_te = _sub(a_va, a_va["variant"] == 0), _sub(a_te, a_te["variant"] == 0)

        def val_score(w):
            m = _score(_fuse(ac_va, v_va, w))
            return (m["emotion_acc"] + m["threat_acc"] + m["intensity_f1"]) / 3.0
        w = max(FUSION_WEIGHTS, key=val_score)
        res["audio_all"].append(_score(a_te)); res["audio_clean"].append(_score(ac_te)); res["video"].append(_score(v_te))
        res["fusion_clean"].append({**_score(_fuse(ac_te, v_te, w)), "audio_weight": w})
        res["alarm"].append(alarm_rates(_alarm_frame(a_te), *select_thresholds(_alarm_frame(a_va))))
    return res


def summarize() -> dict:
    single = [evaluate((s,)) for s in SEEDS]
    ens = evaluate(SEEDS)
    out = {"folds": [dict(zip(("val_actors", "test_actors"), fold_actors(f))) for f in range(N_FOLDS)], "seeds": list(SEEDS)}
    for name in ens:
        keys = ("catch_rate", "false_alarm_rate") if name == "alarm" else METRIC_KEYS
        for k in keys:
            s = np.array([[r[name][f][k] for f in range(N_FOLDS)] for r in single])   # (başlangıç, kat)
            e = np.array([ens[name][f][k] for f in range(N_FOLDS)])
            out.setdefault(name, {})[k] = {
                "single_mean": round(float(s.mean()), 4), "single_fold_std": round(float(s.mean(0).std(ddof=1)), 4),
                "single_seed_std": round(float(s.std(0, ddof=1).mean()), 4),
                "ensemble_mean": round(float(e.mean()), 4), "ensemble_fold_std": round(float(e.std(ddof=1)), 4),
                "ensemble_by_fold": [round(float(x), 4) for x in e], "single_by_fold": [round(float(x), 4) for x in s.mean(0)],
                "folds_ensemble_higher": int((e > s.mean(0)).sum())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2, help="Her eğitimin kullandığı iş parçacığı")
    ap.add_argument("--kinds", nargs="+", choices=("video", "audio"), default=("video", "audio"))
    ap.add_argument("--no-summary", action="store_true", help="Yalnızca eksik eğitimleri tamamla")
    args = ap.parse_args()
    load_songs_of_heldout_actors()
    jobs = [(k, f, s) for s in SEEDS for k in args.kinds for f in range(N_FOLDS) if not pred_path(k, f, s).exists()]
    print(f"Kalan eğitim: {len(jobs)}", flush=True)
    if jobs:
        # "spawn": her işçi veriyi kendi yükler; torch durumu ana süreçten kopyalanmaz
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=_init_worker, initargs=(args.threads,)) as ex:
            futs = [ex.submit(run_job, *j) for j in jobs]
            for n, fu in enumerate(as_completed(futs), 1):
                print(f"[{n}/{len(jobs)}] {fu.result()}", flush=True)
    if args.no_summary:
        return
    out = summarize()
    (C.REPORTS_DIR / "cross_validation.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
