"""Dış kaynak (YouTube URL ve .mp4/.mkv/.webm video) ses çıkarımı ve dönüştürme araçları."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import imageio_ffmpeg

from . import config as C
from .evidence import describe_file

VIDEO_AND_AUDIO_EXTS = ["wav", "flac", "mp3", "ogg", "m4a", "mp4", "mkv", "webm", "avi", "mov"]


def get_ffmpeg() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def convert_to_forensic_wav(src_path: str | Path, dst_wav: str | Path,
                            max_duration_sec: int | None = None) -> Path:
    """Herhangi bir video/ses dosyasını 16 kHz, mono, 16-bit PCM WAV adli inceleme formatına dönüştürür."""
    src_path, dst_wav = Path(src_path), Path(dst_wav)
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [get_ffmpeg(), "-y", "-i", str(src_path)]
    if max_duration_sec is not None and max_duration_sec > 0:
        cmd += ["-t", str(int(max_duration_sec))]
    cmd += ["-vn", "-ac", "1", "-ar", str(C.SAMPLE_RATE), "-acodec", "pcm_s16le", str(dst_wav)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not dst_wav.exists():
        raise RuntimeError(f"FFmpeg dönüştürme hatası: {proc.stderr[-400:]}")
    return dst_wav


def _safe_slug(text: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")
    return (slug[:max_len] or "youtube_audio").lower()


def download_youtube_wav(url_or_query: str, out_dir: str | Path,
                         max_duration_sec: int = 60, prefix: str = "") -> dict:
    """YouTube URL'sinden (veya ytsearch1:... sorgusundan) sesi indirip 16 kHz mono WAV üretir."""
    import yt_dlp

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_tmpl = str(out_dir / "_yt_tmp_%(id)s.%(ext)s")
    ydl_opts = {
        "format": "worstaudio[abr>=48]/bestaudio/best",
        "outtmpl": tmp_tmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    if url_or_query.startswith("ytsearch"):
        ydl_opts["match_filter"] = yt_dlp.utils.match_filter_func("duration < 300")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url_or_query, download=True)
        if "entries" in info:
            entries = [e for e in info["entries"] if e]
            if not entries:
                raise RuntimeError(f"Sorgu için video bulunamadı: {url_or_query}")
            info = entries[0]
        dl_path = Path(ydl.prepare_filename(info))

    vid_id = info.get("id", "vid")
    title = info.get("title", vid_id)
    tag = f"{prefix}_{vid_id}" if prefix else f"{vid_id}_{_safe_slug(title, 28)}"
    wav_path = out_dir / f"{tag}.wav"
    source = describe_file(dl_path)   # indirilen akış silinmeden önce orijinal özeti al
    try:
        convert_to_forensic_wav(dl_path, wav_path, max_duration_sec=max_duration_sec)
    finally:
        if dl_path.exists() and dl_path != wav_path:
            dl_path.unlink(missing_ok=True)

    return {
        "video_id": vid_id,
        "title": title,
        "uploader": info.get("uploader") or info.get("channel") or "-",
        "webpage_url": info.get("webpage_url") or f"https://www.youtube.com/watch?v={vid_id}",
        "orig_duration_sec": info.get("duration"),
        "wav_path": str(wav_path),
        "source": source,
        "clipped_to_sec": max_duration_sec,
    }
