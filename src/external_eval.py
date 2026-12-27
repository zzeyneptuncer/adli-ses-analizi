"""Açık veri (CREMA-D) ve gerçek YouTube videoları üzerinde kapsamlı dış geçerlilik (in-the-wild) testi."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from . import config as C
from .analyze import ForensicAnalyzer
from .features import load_audio, rms_db
from .report import build_html_report

CREMA_TO_THREAT = {
    "NEU": "Düşük Risk",
    "HAP": "Düşük Risk",
    "SAD": "Orta Risk",
    "DIS": "Orta Risk",
    "ANG": "Kritik Risk",
    "FEA": "Kritik Risk",
}


def _resolve_external(raw: str) -> Path:
    """Manifestteki mutlak yol, proje taşındıysa geçersizdir; aynı dosyayı data/external altında bulur."""
    p = Path(raw)
    parts = raw.replace("\\", "/").split("/data/external/", 1)
    return p if p.exists() or len(parts) == 1 else C.ROOT / "data" / "external" / parts[1]


def run_cremad_benchmark(analyzer: ForensicAnalyzer, items: list[dict]) -> tuple[dict, pd.DataFrame]:
    rows = []
    for item in items:
        y = load_audio(_resolve_external(item["path"]))
        df = analyzer.timeline(y, C.SAMPLE_RATE, window=C.WINDOW_SEC, hop=C.HOP_SEC)
        r = df.iloc[0]
        true_threat = CREMA_TO_THREAT[item["emo"]]
        p_kritik = float(r.get("p_angry", 0.0) + r.get("p_fearful", 0.0))
        rows.append({
            "file": item["file"],
            "actor": item["actor"],
            "sentence": item["sentence"],
            "emo_code": item["emo"],
            "level": item["level"],
            "raw_rms_db": round(rms_db(y), 1),
            "true_threat": true_threat,
            "pred_threat": r["threat"],
            "pred_emotion": r["emotion"],
            "rejected_not_speech": bool(r["silent"]),
            "p_kritik": round(p_kritik, 3),
            "stress_prob": float(r["stress_prob"]) if pd.notna(r["stress_prob"]) else 0.0,
            "alarm": bool(r["alarm"]),
        })
    cdf = pd.DataFrame(rows)

    acc_3 = accuracy_score(cdf["true_threat"], cdf["pred_threat"])
    y_crit = (cdf["true_threat"] == "Kritik Risk").astype(int).values
    p_crit_default = (cdf["pred_threat"] == "Kritik Risk").astype(int).values
    alarm = cdf["alarm"].to_numpy(dtype=int)   # eşikler RAVDESS doğrulama kümesinden gelir, burada ayarlanmaz
    crit_auc = roc_auc_score(y_crit, cdf["p_kritik"].values)

    sub_int = cdf[cdf["level"].isin(["LO", "HI"]) | (cdf["emo_code"] == "NEU")].copy()
    y_int = (sub_int["level"] == "HI").astype(int).values
    p_int = (sub_int["stress_prob"].values >= analyzer.alarm_stress).astype(int)
    int_auc = roc_auc_score(y_int, sub_int["stress_prob"].values)

    summary = {
        "dataset": "CREMA-D (GitHub Açık Veri - Hiç Görülmemiş 8 Aktör, Farklı Mikrofon & Cümleler)",
        "n_recordings": int(len(cdf)),
        "n_actors": int(cdf["actor"].nunique()),
        "threat_3class_acc": round(float(acc_3), 3),
        "critical_threat_acc_argmax": round(float(accuracy_score(y_crit, p_crit_default)), 3),
        "threat_3class_f1": round(float(f1_score(cdf["true_threat"], cdf["pred_threat"], labels=C.THREAT_LEVELS,
                                                 average="macro", zero_division=0)), 3),
        "alarm_catch_rate": round(float(alarm[y_crit == 1].mean()), 3),
        "alarm_false_rate": round(float(alarm[y_crit == 0].mean()), 3),
        "n_critical": int(y_crit.sum()),
        "n_not_critical": int((y_crit == 0).sum()),
        "happy_correct": int(((cdf["emo_code"] == "HAP") & (cdf["pred_emotion"] == "Mutlu")).sum()),
        "n_happy": int((cdf["emo_code"] == "HAP").sum()),
        "rejected_not_speech": int(cdf["rejected_not_speech"].sum()),
        "critical_threat_roc_auc": round(float(crit_auc), 3),
        "high_stress_acc": round(float(accuracy_score(y_int, p_int)), 3),
        "high_stress_f1": round(float(f1_score(y_int, p_int)), 3),
        "high_stress_roc_auc": round(float(int_auc), 3),
        "mean_p_kritik_by_emotion": cdf.groupby("emo_code")["p_kritik"].mean().round(3).to_dict(),
        "mean_stress_prob_by_emotion": cdf.groupby("emo_code")["stress_prob"].mean().round(3).to_dict(),
    }
    return summary, cdf


def run_youtube_benchmark(analyzer: ForensicAnalyzer, yt_items: list[dict]) -> list[dict]:
    yt_results = []
    for yt in yt_items:
        wav_p = _resolve_external(yt["wav_path"])
        res = analyzer.analyze_file(wav_p, case_id=yt["scenario"].upper(), examiner="Zeynep Tuncer",
                                    # Başarım ölçümü bir vaka işlemi değildir; asıl gözetim günlüğüne yazılmaz
                                    log_path=C.REPORTS_DIR / "external_eval_log.jsonl")
        out_dir = C.REPORTS_DIR / f"analiz_{yt['scenario']}"
        out_dir.mkdir(parents=True, exist_ok=True)
        res["timeline"].to_csv(out_dir / "timeline.csv", index=False)
        (out_dir / "rapor.html").write_text(build_html_report(res, load_audio(wav_p)), encoding="utf-8")

        sm = res["summary"]
        alarm_rate = round(sm["alarm_windows"] / max(sm["windows_speech"], 1), 3)
        yt_results.append({
            "scenario": yt["scenario"],
            "title": yt["title"],
            "url": yt["webpage_url"],
            "uploader": yt["uploader"],
            "report_html": (out_dir / "rapor.html").relative_to(C.ROOT).as_posix(),
            "windows_speech": sm["windows_speech"],
            "alarm_windows": sm["alarm_windows"],
            "alarm_rate": alarm_rate,
            "dominant_emotion": sm["dominant_emotion"],
            "max_stress_prob": round(float(sm["max_stress_prob"] or 0.0), 3),
            "mean_stress_prob": round(float(sm["mean_stress_prob"] or 0.0), 3),
            "threat_distribution": sm["threat_distribution"],
            "sha256": res["evidence"]["sha256"],
            "analysis_seconds": sm["analysis_seconds"],
        })
    return yt_results


def save_external_chart(crema_sum: dict, yt_res: list[dict], out_path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Sol: CREMA-D çapraz veri kümesi metrikleri
    m_names = ["Kritik Tehdit\nROC-AUC", "Tehdit 3 Sınıf\nDoğruluk", "Yüksek Stres\nROC-AUC", "Yüksek Stres\nDoğruluk"]
    m_vals = [
        crema_sum["critical_threat_roc_auc"] * 100,
        crema_sum["threat_3class_acc"] * 100,
        crema_sum["high_stress_roc_auc"] * 100,
        crema_sum["high_stress_acc"] * 100,
    ]
    bars1 = ax[0].bar(m_names, m_vals, color=["#1f4e79", "#2e75b6", "#c62828", "#e57373"], width=0.55)
    for b in bars1:
        ax[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"%{b.get_height():.1f}",
                   ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax[0].set_ylim(0, 108)
    ax[0].set_ylabel("Başarım (%)")
    ax[0].set_title("CREMA-D Açık Veri Kümesi (Cross-Corpus, n=64)")
    ax[0].grid(axis="y", alpha=0.3)

    # Sağ: Gerçek YouTube videoları alarm ve ortalama stres oranı
    short_lbl = {
        "yt_911_emergency": "911 Acil\nÇağrısı",
        "yt_high_stress_argument": "Mahkeme\nTartışması",
        "yt_calm_control_speech": "BBC Canlı\nYayın Kazası",
        "yt_calm_audiobook_control": "Sakin Şiir\nOkuma (Kontrol)",
    }
    x = np.arange(len(yt_res))
    w = 0.34
    al_vals = [r["alarm_rate"] * 100 for r in yt_res]
    st_vals = [r["mean_stress_prob"] * 100 for r in yt_res]
    b_a = ax[1].bar(x - w / 2, al_vals, w, label="Kritik Alarm Oranı (%)", color="#c62828")
    b_s = ax[1].bar(x + w / 2, st_vals, w, label="Ort. Stres Olasılığı (%)", color="#f9a825")
    for b in list(b_a) + list(b_s):
        ax[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"%{b.get_height():.0f}",
                   ha="center", va="bottom", fontsize=8.5)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([short_lbl.get(r["scenario"], r["scenario"]) for r in yt_res])
    ax[1].set_ylim(0, 108)
    ax[1].set_title("Gerçek YouTube Videoları – Alarm ve Stres Karşılaştırması")
    ax[1].legend(loc="upper right", fontsize=8.5)
    ax[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    ext_root = C.ROOT / "data" / "external"
    mf = json.loads((ext_root / "manifest.json").read_text(encoding="utf-8"))
    analyzer = ForensicAnalyzer()

    crema_sum, cdf = run_cremad_benchmark(analyzer, mf["cremad"])
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cdf.to_csv(C.REPORTS_DIR / "external_cremad_results.csv", index=False)

    yt_res = run_youtube_benchmark(analyzer, mf["youtube"])
    full_out = {"model_sha256": analyzer.model_info["sha256"], "cremad_benchmark": crema_sum, "youtube_cases": yt_res}
    (C.REPORTS_DIR / "external_eval_summary.json").write_text(
        json.dumps(full_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_external_chart(crema_sum, yt_res, C.REPORTS_DIR / "external_validation.png")

    print("=== 1) CREMA-D AÇIK VERİ SONUÇLARI ===", flush=True)
    print(json.dumps(crema_sum, indent=2, ensure_ascii=False), flush=True)
    print("\n=== 2) GERÇEK YOUTUBE VİDEO SONUÇLARI ===", flush=True)
    for r in yt_res:
        print(f"- {r['scenario']} ({r['title'][:52]}): alarm={r['alarm_windows']}/{r['windows_speech']} "
              f"(%{r['alarm_rate']*100:.1f}) | ort_stres=%{r['mean_stress_prob']*100:.1f} | "
              f"baskın={r['dominant_emotion']} | tehdit={r['threat_distribution']} | {r['analysis_seconds']}s",
              flush=True)


if __name__ == "__main__":
    main()
