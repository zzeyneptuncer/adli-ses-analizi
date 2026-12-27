"""Grafikler ve yazdırılabilir (A4/PDF uyumlu) resmi Türkçe HTML adli inceleme raporu."""
from __future__ import annotations

import base64
import html
import io
import json
from datetime import datetime

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .features import log_mel, pitch_track

THREAT_COLORS = {
    "Düşük Risk": "#2e7d32",
    "Orta Risk": "#f9a825",
    "Kritik Risk": "#c62828",
    "-": "#bdbdbd",
}

EVIDENCE_LABELS_TR = {
    "timestamp_utc": "Kayıt Zamanı (UTC)",
    "case_id": "Soruşturma / Dosya No",
    "examiner": "İnceleyen Adli Uzman",
    "action": "Gözetim Zinciri İşlemi",
    "original_file_name": "Orijinal Delil Dosya Adı",
    "original_size_bytes": "Orijinal Delil Boyutu (Bayt)",
    "original_md5": "Orijinal Delil MD5 Özeti",
    "original_sha256": "Orijinal Delil SHA-256 Özeti",
    "derivation": "İncelenen Dosyanın Türetilmesi",
    "prev_hash": "Önceki Günlük Kaydının Özeti",
    "entry_hash": "Bu Günlük Kaydının Özeti (Zincir)",
    "file_name": "İncelenen Dosya Adı",
    "size_bytes": "Dosya Boyutu (Bayt)",
    "sample_rate": "Örnekleme Hızı (Hz)",
    "channels": "Kanal Sayısı",
    "frames": "Toplam Örnek (Frame)",
    "duration_sec": "Süre (Saniye)",
    "format": "Ses Dosya Biçimi",
    "subtype": "Kodlama Alt Türü",
    "md5": "İncelenen Dosya MD5 Özeti",
    "sha256": "İncelenen Dosya SHA-256 Özeti",
}

SUMMARY_LABELS_TR = {
    "windows_total": "Toplam İncelenen Zaman Penceresi",
    "windows_speech": "Konuşma İçeren Aktif Pencere",
    "windows_not_speech": "Konuşma Bulunmayan (Elenen) Pencere",
    "alarm_windows": "Kritik Tehdit / Yüksek Stres Alarm Penceresi",
    "level_sensitive_windows": "Alarm Kararı Kayıt Seviyesine Duyarlı Pencere",
    "uncertain_windows": "Belirsiz Sonuçlu Pencere (seviyeye duyarlılar dahil)",
    "max_stress_prob": "Tepe Yüksek Stres Olasılığı",
    "mean_stress_prob": "Ortalama Stres Olasılığı",
    "dominant_emotion": "Baskın Duygu Sınıfı",
    "threat_distribution": "Tehdit Seviyesi Dağılımı",
    "integrity_verified_after_analysis": "Analiz Sonrası SHA-256 Bütünlük Doğrulaması",
    "analysis_seconds": "Toplam Analiz Yanıt Süresi (sn)",
}


def plot_waveform_spectrogram(y: np.ndarray, sr: int = C.SAMPLE_RATE):
    fig, ax = plt.subplots(3, 1, figsize=(11, 6.8), sharex=True)
    t = np.arange(len(y)) / sr
    ax[0].plot(t, y, lw=0.55, color="#1f4e79")
    ax[0].set_title("1) Ses Dalga Formu (Genlik - Zaman)")
    ax[0].set_ylabel("Genlik")
    ax[0].grid(alpha=0.25)

    S = log_mel(y, sr)
    librosa.display.specshow(
        S, sr=sr, hop_length=C.HOP_LENGTH, x_axis="time", y_axis="mel",
        fmin=C.FMIN, fmax=C.FMAX, ax=ax[1], cmap="magma"
    )
    ax[1].set_title("2) Log-Mel Spektrogram (dB)")
    ax[1].set_ylabel("Frekans (Hz)")

    times, f0 = pitch_track(y, sr)
    ax[2].plot(times, f0, ".", ms=2.5, color="#c62828")
    ax[2].set_title("3) Temel Frekans / Pitch (F0) Konturu")
    ax[2].set_ylabel("F0 (Hz)")
    ax[2].set_xlabel("Zaman (sn)")
    ax[2].grid(alpha=0.25)
    fig.tight_layout()
    return fig


def performance_rows(model: dict) -> list[tuple[str, str]]:
    """Rapora yazılacak hata oranları. Ölçüm başka bir model dosyasına aitse kullanılmaz."""
    def read(name):
        p = C.REPORTS_DIR / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    pct = lambda v: f"%{v * 100:.1f}"
    rows = []
    m, ext = read("metrics.json"), read("external_eval_summary.json")
    al, sha = m.get("alarm", {}), model.get("sha256")
    if sha and al.get("model_sha256") == sha and "test_overall" in m:
        t = m["test_overall"]
        rows += [("Test doğruluğu (RAVDESS, eğitimde bulunmayan aktörler)",
                  f"duygu {pct(t['emotion_acc'])} · tehdit {pct(t['threat_acc'])} · stres {pct(t['intensity_acc'])}"),
                 ("Alarm (RAVDESS test)", f"yakalama {pct(al['test']['catch_rate'])} · yanlış alarm {pct(al['test']['false_alarm_rate'])}")]
    if sha and ext.get("model_sha256") == sha:
        c = ext["cremad_benchmark"]
        rows.append((f"Alarm (farklı veri kümesi: CREMA-D, {c['n_recordings']} kayıt)",
                     f"yakalama {pct(c['alarm_catch_rate'])} · yanlış alarm {pct(c['alarm_false_rate'])} · "
                     f"3 sınıflı tehdit doğruluğu {pct(c['threat_3class_acc'])}"))
    return rows or [("Bilinen hata oranları", "Bu model dosyası için ölçüm bulunamadı")]


def plot_timeline(df: pd.DataFrame, stress_threshold: float = C.ALARM_STRESS_THRESHOLD):
    fig, ax = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True, gridspec_kw={"height_ratios": [1, 2.2]})
    for _, r in df.iterrows():
        ax[0].barh(
            0, r.end_sec - r.start_sec, left=r.start_sec,
            color=THREAT_COLORS.get(r.threat, "#bdbdbd"), alpha=0.65, edgecolor="white", linewidth=0.6
        )
        if bool(r.alarm):
            ax[1].axvspan(r.start_sec, r.end_sec, color="#ffcdd2", alpha=0.28)
    ax[0].set_yticks([])
    ax[0].set_title("Adli Tehdit Seviyesi Bandı (Yeşil: Düşük Risk · Sarı: Orta Risk · Kırmızı: Kritik Risk)")

    mid = (df.start_sec + df.end_sec) / 2
    ax[1].plot(mid, df.stress_prob, "o-", color="#1f4e79", lw=1.8, ms=4.5, label="P(Yüksek Stres)")
    if "threat_conf" in df.columns:
        kritik_y = np.where(df.threat == "Kritik Risk", df.threat_conf, np.nan)
        if not np.all(np.isnan(kritik_y)):
            ax[1].plot(mid, kritik_y, "s", color="#c62828", ms=5.5, label="Kritik Tehdit Güveni")
    if stress_threshold <= 1.0:
        ax[1].axhline(stress_threshold, ls="--", color="#c62828", lw=1.2, label=f"Stres Alarm Eşiği ({stress_threshold:.2f})")
    ax[1].set_ylim(-0.02, 1.05)
    ax[1].set_ylabel("Olasılık")
    ax[1].set_xlabel("Zaman (sn)")
    ax[1].grid(alpha=0.25)
    ax[1].legend(loc="upper left", fontsize=8.5)
    ax[1].set_title("Zaman Damgalı Stres Yoğunluğu ve Kritik Alarm Bölgeleri")
    fig.tight_layout()
    return fig


def plot_link_timeline(link: dict):
    """Ses-Yüz Bağ puanının zaman içinde değişimi; eşiğin altındaki bölümler uzmanca yeniden izlenmelidir."""
    tl = np.asarray(link["timeline"], float)
    t = np.arange(len(tl)) / link["fps"]
    thr = link["timeline_threshold"]
    fig, ax = plt.subplots(figsize=(11, 2.4))
    ax.plot(t, tl, color="#1f4e79", lw=1.6, label="Anlık ses-yüz bağı")
    ax.axhline(thr, ls="--", color="#c62828", lw=1.1, label=f"Zayıf bağ sınırı ({thr:.2f})")
    ax.fill_between(t, tl, thr, where=np.isfinite(tl) & (tl < thr), color="#ffcdd2", alpha=0.6, label="Zayıf bağ")
    ax.set_xlabel("Zaman (sn)"); ax.set_ylabel("Bağ")
    ax.set_title("Ses-Yüz Bağı Çizelgesi (boş bölüm: yeterli konuşma yok)")
    ax.grid(alpha=0.25); ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_emotion_bars(row: pd.Series):
    labels = [C.EMOTION_TR[n] for n in C.EMOTION_NAMES]
    vals = [float(row.get(f"p_{n}", 0.0)) * 100.0 for n in C.EMOTION_NAMES]
    colors = [THREAT_COLORS[C.THREAT_LEVELS[C.EMOTION_TO_THREAT[n]]] for n in C.EMOTION_NAMES]
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color=colors, alpha=0.85)
    for b in bars:
        w = b.get_width()
        ax.text(w + 1.0, b.get_y() + b.get_height() / 2, f"%{w:.1f}", va="center", fontsize=8.5)
    ax.set_yticks(y_pos); ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 112); ax.set_xlabel("Olasılık (%)")
    ax.set_title(f"[{row['start_sec']:.1f}s – {row['end_sec']:.1f}s] 8-Sınıf Duygu Olasılık Dağılımı")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def _fig_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _fmt_summary_val(k: str, v) -> str:
    if v is None:
        return "-"
    if k in ("max_stress_prob", "mean_stress_prob"):
        return f"%{float(v) * 100:.1f}"
    if k == "integrity_verified_after_analysis":
        return "DOĞRULANDI (SHA-256 Eşleşti)" if v else "BAŞARISIZ (Bütünlük Hatası!)"
    if k == "threat_distribution" and isinstance(v, dict):
        return " · ".join(f"{tk}: {tv} pencere" for tk, tv in v.items()) or "-"
    if k == "analysis_seconds":
        return f"{v} sn"
    return str(v)


def build_html_report(result: dict, y: np.ndarray, sr: int = C.SAMPLE_RATE) -> str:
    ev, sm, df = result["evidence"], result["summary"], result["timeline"]
    ev_rows = "".join(
        f"<tr><th>{html.escape(EVIDENCE_LABELS_TR.get(k, str(k)))}</th>"
        f"<td style='font-family:{'Consolas,monospace' if str(k).endswith(('md5','sha256','_hash')) else 'inherit'}'>"
        f"{html.escape(str(v))}</td></tr>"
        for k, v in ev.items()
    )
    sm_rows = "".join(
        f"<tr><th>{html.escape(SUMMARY_LABELS_TR.get(k, str(k)))}</th>"
        f"<td>{html.escape(_fmt_summary_val(k, v))}</td></tr>"
        for k, v in sm.items()
    )

    model = result.get("model") or {}
    stress_thr = model.get("alarm_stress_threshold", C.ALARM_STRESS_THRESHOLD)
    md_rows = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>" for k, v in [
        ("Ses Modeli", model.get("backend", "-")),
        ("Model Dosyası", model.get("file", "-")), ("Model SHA-256 Özeti", model.get("sha256", "-")),
        ("Eğitim Turu / PyTorch Sürümü", f"{model.get('epoch', '-')} / {model.get('torch', '-')}"),
        ("Kritik Tehdit Alarm Eşiği", model.get("alarm_critical_threshold", "-")),
        ("Stres Alarm Eşiği", stress_thr if stress_thr <= 1.0 else "Stres tek başına alarm üretmez"),
        ("Belirsiz Sayılma Sınırı", f"tehdit olasılığı < {model.get('uncertain_below', C.UNCERTAIN_BELOW)} veya ±{model.get('level_check_db', C.LEVEL_CHECK_DB):.0f} dB'de alarm kararı değişiyor"),
        *performance_rows(model),
    ])

    col_map = {
        "start_sec": "Başlangıç (sn)",
        "end_sec": "Bitiş (sn)",
        "emotion": "Tahmin Edilen Duygu",
        "emotion_conf": "Duygu Güveni",
        "threat": "Adli Tehdit Seviyesi",
        "threat_conf": "Tehdit Güveni",
        "stress_prob": "Yüksek Stres Olasılığı",
        "stress_level": "Stres Sınıfı",
        "uncertain": "Belirsiz",
        "alarm": "Kritik Alarm",
    }
    df = df if "uncertain" in df.columns else df.assign(uncertain=False)
    tl = df[list(col_map.keys())].rename(columns=col_map).copy()
    tl_html = tl.to_html(
        index=False, classes="tl", na_rep="-",
        formatters={"Belirsiz": lambda u: "Belirsiz" if u else "-", "Kritik Alarm": lambda a: "⚠️ ALARM" if a else "-"}
    )
    badge_cls = "ok" if sm.get("integrity_verified_after_analysis") else "err"
    badge_txt = "DELİL BÜTÜNLÜĞÜ DOĞRULANDI (SHA-256)" if sm.get("integrity_verified_after_analysis") else "BÜTÜNLÜK UYARISI"

    return f"""<!doctype html><html lang="tr"><head><meta charset="utf-8">
<title>Adli Ses Delili İnceleme Raporu - {html.escape(str(ev.get('case_id') or 'VAKA'))}</title>
<style>
  body{{font-family:'Segoe UI',Calibri,Arial,sans-serif;margin:28px auto;max-width:1020px;color:#1e293b;line-height:1.45}}
  .hdr{{border-bottom:3px solid #1f4e79;padding-bottom:10px;margin-bottom:18px;display:flex;justify-content:space-between;align-items:flex-end}}
  h1{{color:#1f4e79;margin:0;font-size:22px}} h2{{color:#1f4e79;font-size:16px;margin-top:22px;border-left:4px solid #1f4e79;padding-left:8px}}
  .badge{{padding:5px 11px;border-radius:5px;font-weight:700;font-size:12px}}
  .ok{{background:#e8f5e9;color:#1b5e20;border:1px solid #81c784}} .err{{background:#ffebee;color:#b71c1c;border:1px solid #e57373}}
  table{{border-collapse:collapse;width:100%;margin-bottom:16px;font-size:12.5px}}
  th,td{{border:1px solid #cbd5e1;padding:6px 9px;text-align:left}} th{{background:#f1f5f9;width:32%}}
  table.tl th{{width:auto;background:#1f4e79;color:#fff}}
  table.tl tr:nth-child(even){{background:#f8fafc}}
  .note{{font-size:12px;color:#475569;background:#fffbeb;border-left:4px solid #f59e0b;padding:10px 12px;margin-top:18px}}
  @media print{{body{{margin:10px}} h2{{page-break-after:avoid}}}}
</style></head><body>
<div class="hdr">
  <div>
    <h1>ADLİ BİLİŞİM SES DELİLİ İNCELEME RAPORU</h1>
    <div style="font-size:12.5px;color:#64748b">YZM365 Adli Bilişim · Derin Öğrenme Tabanlı Tehdit ve Stres Analiz Sistemi · Rapor Tarihi: {datetime.now().strftime('%d.%m.%Y %H:%M:%S')}</div>
  </div>
  <span class="badge {badge_cls}">{badge_txt}</span>
</div>
<h2>1. Dijital Delil Kimliği ve Gözetim Zinciri (Chain of Custody)</h2><table>{ev_rows}</table>
<h2>2. Yapay Zeka Analiz Özeti</h2><table>{sm_rows}</table>
<h2>3. Akustik ve Spektrografik İnceleme</h2><img src="data:image/png;base64,{_fig_b64(plot_waveform_spectrogram(y, sr))}" width="100%">
<h2>4. Zaman Damgalı Tehdit ve Stres Yoğunluğu Çizelgesi</h2><img src="data:image/png;base64,{_fig_b64(plot_timeline(df, stress_thr))}" width="100%">
{tl_html}
<h2>5. Model Kimliği, Eşikler ve Bilinen Hata Oranları</h2><table>{md_rows}</table>
<div class="note"><strong>Adli Uzman Değerlendirme Notu:</strong> Bu teknik rapor, raporun model bölümünde adı ve SHA-256 özeti verilen derin öğrenme modeli tarafından üretilmiş bir karar destek çıktısıdır. Sistem, ses delilinin ikili (binary) içeriğini değiştirmeden salt-okunur modda çalışmış ve analiz bitiminde SHA-256 özet eşleşmesini doğrulamıştır. Alarm, suç veya yalan kanıtı değildir; yukarıdaki hata oranlarıyla birlikte okunmalıdır. Nihai adli kanaat için akustik bulgular uzman dinlemesi ve diğer soruşturma delilleriyle birlikte değerlendirilmelidir.</div>
</body></html>"""
