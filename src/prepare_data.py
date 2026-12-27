"""Hafta 1-3: RAVDESS'i etiketle, adli koşulları simüle et, öznitelikleri önbelleğe al.

Kullanım:
    python -m src.prepare_data --workers 4                           # aktör bazlı (konuşmacıdan bağımsız) bölme
    python -m src.prepare_data --workers 4 --split-mode stratified   # kayıt bazlı; aynı aktör eğitimde ve testte olur
"""
from __future__ import annotations

import argparse
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

from . import config as C
from .augment import apply_variant, load_noise_bank
from .features import extract_mel_and_prosodic, fix_length, load_audio
from .labels import parse_filename

_NOISE_BANK: list[np.ndarray] | None = None


def _actor_split(actor: int) -> str:
    if actor in C.TEST_ACTORS:
        return "test"
    if actor in C.VAL_ACTORS:
        return "val"
    return "train"


def _iter_wavs(root: Path):
    """Video_* klasörlerini atlayarak yalnızca ses (.wav) dosyalarını hızlıca tarar."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("Video_"))
        for fn in sorted(filenames):
            if fn.lower().endswith(".wav"):
                yield Path(dirpath) / fn


def find_files(root: Path, include_song: bool = False, split_mode: str = "actor") -> pd.DataFrame:
    rows, seen = [], set()
    for p in _iter_wavs(root):
        lab = parse_filename(p.name)
        if lab is None or p.name in seen:
            continue
        if include_song:
            if not lab.is_audio_only:
                continue
        else:
            if not lab.is_speech_audio:
                continue
        seen.add(p.name)
        rows.append({"path": str(p), "file": p.name, "split": _actor_split(lab.actor), **lab.to_dict()})

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    if split_mode == "actor":
        # Şarkı kayıtları yalnızca eğitim aktörlerinden (1..18) alınır; val/test %100 saf konuşma kalır
        if include_song:
            df = df[(df.vocal_channel == 1) | (df.split == "train")].reset_index(drop=True)
        return df

    if split_mode == "stratified":
        # Orijinal .wav kaydı bazında katmanlı bölme. DİKKAT: aktörler ortaktır, sonuçlar
        # yeni konuşmacılara genellenemez. Bir kaydın clean / noisy / phone varyantlarının tamamı aynı kümede kalır!
        speech_mask = df.vocal_channel == 1
        speech_df = df[speech_mask].copy().reset_index(drop=True)
        strata = (
            speech_df["emotion_id"].astype(str) + "_"
            + speech_df["intensity_id"].astype(str) + "_"
            + speech_df["gender"]
        )
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=C.SEED)
        train_idx, temp_idx = next(sss1.split(speech_df, strata))

        temp_df = speech_df.iloc[temp_idx]
        temp_strata = strata.iloc[temp_idx]
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.60, random_state=C.SEED)  # %10 val, %15 test
        val_rel, test_rel = next(sss2.split(temp_df, temp_strata))

        splits = np.array(["train"] * len(speech_df), dtype=object)
        splits[temp_idx[val_rel]] = "val"
        splits[temp_idx[test_rel]] = "test"
        speech_df["split"] = splits

        if include_song and (~speech_mask).any():
            song_df = df[~speech_mask].copy()
            song_df["split"] = "train"   # şarkı kayıtları yalnızca eğitim kümesini zenginleştirir
            out_df = pd.concat([speech_df, song_df], ignore_index=True)
        else:
            out_df = speech_df

        # Sızıntı kontrolü: hiçbir orijinal dosya adı iki farklı kümede yer alamaz
        tr_f = set(out_df[out_df.split == "train"].file)
        va_f = set(out_df[out_df.split == "val"].file)
        te_f = set(out_df[out_df.split == "test"].file)
        assert tr_f.isdisjoint(va_f) and tr_f.isdisjoint(te_f) and va_f.isdisjoint(te_f)
        return out_df

    raise ValueError(f"Bilinmeyen split_mode: {split_mode}")


def _process(args: tuple[str, str]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    global _NOISE_BANK
    if _NOISE_BANK is None:
        _NOISE_BANK = load_noise_bank()
    path, name = args
    base_raw = fix_length(load_audio(path))   # Ham genlik korunur (stres/bağırma enerjisi silinmez)
    mels, auxs = [], []
    for variant in C.VARIANTS:
        rng = np.random.default_rng(zlib.crc32(f"{name}|{variant}|{C.SEED}".encode()))
        y_var = apply_variant(base_raw, C.SAMPLE_RATE, variant, rng, _NOISE_BANK)
        mel_db, aux = extract_mel_and_prosodic(y_var, C.SAMPLE_RATE)
        mels.append(mel_db.astype(np.float16))
        auxs.append(aux.astype(np.float32))
    return mels, auxs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=C.DATA_RAW)
    ap.add_argument("--out", type=Path, default=C.DATA_PROCESSED)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--split-mode", choices=["stratified", "actor"], default="actor")
    ap.add_argument("--speech-only", action="store_true", help="Şarkı kayıtlarını eğitime dahil etme")
    args = ap.parse_args()

    df = find_files(args.raw, include_song=not args.speech_only, split_mode=args.split_mode)
    if df.empty:
        raise SystemExit(f"'{args.raw}' altında RAVDESS ses dosyası bulunamadı.")
    n_speech = int((df.vocal_channel == 1).sum())
    n_song = int((df.vocal_channel == 2).sum())
    print(f"Toplam {len(df)} kayıt bulundu (konuşma: {n_speech}, şarkı: {n_song}) | "
          f"aktör: {df.actor.nunique()} | bölme: {args.split_mode}")
    print(df.groupby("split").size().to_string())

    jobs = list(zip(df.path, df.file))
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as ex:
            feats = list(tqdm(ex.map(_process, jobs, chunksize=8), total=len(jobs)))
    else:
        feats = [_process(j) for j in tqdm(jobs)]

    args.out.mkdir(parents=True, exist_ok=True)
    meta_rows = []
    for split in ["train", "val", "test"]:
        idx = np.where(df.split.values == split)[0]
        X, A, emo, inten, thr, actor, var, files = [], [], [], [], [], [], [], []
        for i in idx:
            r = df.iloc[i]
            mels_i, auxs_i = feats[i]
            for v_i, v in enumerate(C.VARIANTS):
                X.append(mels_i[v_i])
                A.append(auxs_i[v_i])
                emo.append(r.emotion_idx); inten.append(r.intensity_idx); thr.append(r.threat_idx)
                actor.append(r.actor); var.append(v_i); files.append(r.file)
                meta_rows.append({
                    "split": split, "file": r.file, "path": r.path, "variant": v,
                    "vocal_channel": r.vocal_channel, "actor": r.actor,
                    "emotion": r.emotion, "intensity_idx": r.intensity_idx,
                    "threat_idx": r.threat_idx, "gender": r.gender,
                })
        if not X:
            print(f"Uyarı: '{split}' bölümü boş.")
            continue
        np.savez_compressed(
            args.out / f"{split}.npz",
            X=np.stack(X),
            aux=np.stack(A),
            emotion=np.array(emo),
            intensity=np.array(inten),
            threat=np.array(thr),
            actor=np.array(actor),
            variant=np.array(var),
            filename=np.array(files),
        )
        print(f"{split}: {len(X)} örnek -> {args.out / f'{split}.npz'}")
    pd.DataFrame(meta_rows).to_csv(args.out / "metadata.csv", index=False)


if __name__ == "__main__":
    main()
