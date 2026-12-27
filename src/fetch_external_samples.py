"""Açık veri (CREMA-D GitHub) ve gerçek YouTube test kayıtlarını data/external/ altına indirir."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from . import config as C
from .external_media import download_youtube_wav

CREMAD_BASE = "https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV"
ACTORS = [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008]
SPECS = [
    ("IEO", "NEU", "XX"),   # Düşük Risk, Normal Stres
    ("IEO", "HAP", "LO"),   # Düşük Risk, Normal Stres
    ("IEO", "SAD", "LO"),   # Orta Risk,  Normal Stres
    ("IEO", "DIS", "LO"),   # Orta Risk,  Normal Stres
    ("IEO", "ANG", "HI"),   # Kritik Risk, Yüksek Stres
    ("IEO", "FEA", "HI"),   # Kritik Risk, Yüksek Stres
    ("DFA", "NEU", "XX"),   # Farklı cümle - Düşük Risk
    ("DFA", "ANG", "XX"),   # Farklı cümle - Kritik Risk
]

YOUTUBE_QUERIES = [
    ("yt_911_emergency", "ytsearch1:police department released 911 emergency call audio", 45),
    ("yt_high_stress_argument", "ytsearch1:heated courtroom confrontation shouting argument", 45),
    ("yt_calm_control_speech", "ytsearch1:calm BBC news presenter speaking studio report", 45),
    ("yt_calm_audiobook_control", "ytsearch5:short poem reading calm voice librivox", 45),
]


def fetch_cremad(out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for actor in ACTORS:
        for sent, emo, lvl in SPECS:
            fn = f"{actor}_{sent}_{emo}_{lvl}.wav"
            dst = out_dir / fn
            if not dst.exists() or dst.stat().st_size < 1000:
                url = f"{CREMAD_BASE}/{fn}"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                try:
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        dst.write_bytes(resp.read())
                except Exception as exc:
                    print(f"  Atlandı ({fn}): {exc}", flush=True)
                    continue
            downloaded.append({"file": fn, "actor": actor, "sentence": sent, "emo": emo, "level": lvl, "path": str(dst)})
    print(f"CREMA-D: {len(downloaded)} açık veri ses dosyası hazır -> {out_dir}", flush=True)
    return downloaded


def fetch_youtube(out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for prefix, query, max_sec in YOUTUBE_QUERIES:
        existing = list(out_dir.glob(f"{prefix}_*.wav"))
        if existing:
            print(f"YouTube önbellekten bulundu: {existing[0].name}", flush=True)
            meta_p = out_dir / f"{prefix}_meta.json"
            if meta_p.exists():
                items.append(json.loads(meta_p.read_text(encoding="utf-8")))
                continue
        print(f"YouTube indiriliyor: {prefix} ({query})...", flush=True)
        info = download_youtube_wav(query, out_dir, max_duration_sec=max_sec, prefix=prefix)
        info["scenario"] = prefix
        (out_dir / f"{prefix}_meta.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  -> İndirildi: {info['title']} ({info['webpage_url']})", flush=True)
        items.append(info)
    return items


def main() -> None:
    ext_root = C.ROOT / "data" / "external"
    crema = fetch_cremad(ext_root / "cremad")
    yt = fetch_youtube(ext_root / "youtube")
    manifest = {"cremad": crema, "youtube": yt}
    (ext_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Manifest kaydedildi: {ext_root / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
