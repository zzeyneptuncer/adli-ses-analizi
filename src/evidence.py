"""Dijital delil bütünlüğü: hash hesaplama, üst veri ve gözetim zinciri kaydı."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import soundfile as sf

from . import config as C

_THREAD_LOCK = threading.Lock()

EVIDENCE_TMP_PREFIX = "adli_ses_oturum_"


def purge_stale_evidence(max_age_hours: float = 24.0, root: str | Path | None = None) -> int:
    """Panel zorla kapatıldığında geride kalan, süresi geçmiş oturum klasörlerini siler."""
    removed, limit = 0, time.time() - max_age_hours * 3600
    for d in Path(root or tempfile.gettempdir()).glob(f"{EVIDENCE_TMP_PREFIX}*"):
        try:
            if d.is_symlink() or not d.is_dir() or max([d.stat().st_mtime, *(f.stat().st_mtime for f in d.iterdir())]) > limit:
                continue   # açık bir oturum her çalışmada dosyalarını yeniden yazar
            shutil.rmtree(d)
            removed += 1
        except OSError:
            continue
    return removed


def compute_hashes(path: str | Path, chunk_size: int = 1 << 20) -> dict:
    """Dosyanın MD5 ve SHA-256 özetlerini akış halinde hesaplar."""
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            md5.update(chunk)
            sha.update(chunk)
    return {"md5": md5.hexdigest(), "sha256": sha.hexdigest()}


def audio_metadata(path: str | Path) -> dict:
    path = Path(path)
    meta = {"file_name": path.name, "size_bytes": path.stat().st_size}
    try:
        info = sf.info(str(path))
        meta.update(sample_rate=info.samplerate, channels=info.channels,
                    frames=info.frames, duration_sec=round(info.duration, 3),
                    format=info.format, subtype=info.subtype)
    except Exception as exc:  # soundfile'ın okuyamadığı biçimler
        meta["metadata_error"] = str(exc)
    return meta


def describe_file(path: str | Path) -> dict:
    """Orijinal delilin kimliği: ad, boyut, MD5 ve SHA-256."""
    path = Path(path)
    return {"file_name": path.name, "size_bytes": path.stat().st_size, **compute_hashes(path)}


@contextmanager
def _log_lock(log_path: Path, timeout: float = 10.0):
    """Panel ve komut satırı aynı anda yazarsa zincirin çatallanmasını önler."""
    lock_path = log_path.with_suffix(log_path.suffix + ".lock")
    with _THREAD_LOCK, open(lock_path, "a+b") as lock_file:
        deadline = time.monotonic() + timeout
        while True:
            try:
                lock_file.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Gözetim günlüğü kilitli: {log_path}")
                time.sleep(0.05)
        try:
            yield
        finally:
            lock_file.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock_file, fcntl.LOCK_UN)


def _entry_hash(record: dict) -> str:
    body = {k: v for k, v in record.items() if k != "entry_hash"}
    raw = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _scan_log(data: bytes) -> dict:
    """Zinciri baştan sona denetler. Zincir öncesi (eski) satırlar, ilk zincirli kayda topluca bağlanır."""
    tip, legacy, chained, offset = hashlib.sha256(b"").hexdigest(), 0, 0, 0
    for no, line in enumerate(data.splitlines(keepends=True), 1):
        start, offset = offset, offset + len(line)
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            return {"ok": False, "error": f"{no}. satır okunamıyor", "legacy": legacy, "chained": chained, "tip": tip}
        if not isinstance(rec, dict) or "entry_hash" not in rec:
            if chained:
                return {"ok": False, "error": f"{no}. satır zincire bağlı değil", "legacy": legacy,
                        "chained": chained, "tip": tip}
            legacy += 1
            continue
        expected_prev = tip if chained else hashlib.sha256(data[:start]).hexdigest()
        if rec.get("prev_hash") != expected_prev or rec["entry_hash"] != _entry_hash(rec):
            return {"ok": False, "error": f"{no}. satır veya öncesi değiştirilmiş", "legacy": legacy,
                    "chained": chained, "tip": tip}
        tip, chained = rec["entry_hash"], chained + 1
    if not chained:
        tip = hashlib.sha256(data).hexdigest()
    return {"ok": True, "error": None, "legacy": legacy, "chained": chained, "tip": tip}


def verify_custody_log(log_path: Path | None = None) -> dict:
    """Gözetim günlüğünde değişiklik, silme veya araya ekleme olup olmadığını denetler.

    Sınır: günlüğün SONUNDAN kayıt silinmesi ya da tüm dosyanın baştan üretilmesi tek başına
    bu denetimle anlaşılamaz; rapordaki `entry_hash` değeriyle karşılaştırılmalıdır.
    """
    log_path = Path(log_path or C.CUSTODY_LOG)
    return _scan_log(log_path.read_bytes() if log_path.exists() else b"")


def register_evidence(path: str | Path, case_id: str = "", examiner: str = "",
                      log_path: Path | None = None, original: dict | None = None,
                      derivation: str = "") -> dict:
    """Delili kayıt altına alır ve hash zincirli gözetim günlüğüne (JSONL) ekler.

    `sha256`/`md5` incelenen dosyaya, `original_*` ise el konulan/indirilen orijinal dosyaya aittir.
    `original` verilmezse incelenen dosyanın kendisi orijinaldir.
    """
    log_path = Path(log_path or C.CUSTODY_LOG)
    analysed = {**audio_metadata(path), **compute_hashes(path)}
    original = original or analysed
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "case_id": case_id,
        "examiner": examiner,
        "action": "ACQUIRED_FOR_ANALYSIS",
        **{f"original_{k}": original[k] for k in ("file_name", "size_bytes", "md5", "sha256")},
        "derivation": derivation or "Yok (orijinal dosya doğrudan incelendi)",
        **analysed,
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with _log_lock(log_path):
        data = log_path.read_bytes() if log_path.exists() else b""
        if data and not data.endswith(b"\n"):
            data += b"\n"
            with open(log_path, "ab") as f:
                f.write(b"\n")
        state = _scan_log(data)
        if not state["ok"]:
            raise RuntimeError(f"Gözetim günlüğü bozuk ({state['error']}); yeni kayıt eklenmedi: {log_path}")
        record["prev_hash"] = state["tip"]
        record["entry_hash"] = _entry_hash(record)
        with open(log_path, "ab") as f:
            f.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
    return record


def verify_evidence(path: str | Path, expected_sha256: str) -> bool:
    """Analiz sonrası dosyanın değişmediğini doğrular."""
    return compute_hashes(path)["sha256"].lower() == expected_sha256.strip().lower()
