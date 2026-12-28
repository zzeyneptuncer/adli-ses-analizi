"""Adli Ses İnceleme Paneli (Streamlit).

Çalıştırma:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import io
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

from src import config as C
from src.analyze import default_audio_model
from src.augment import add_noise, telephone_channel
from src.evidence import (
    EVIDENCE_TMP_PREFIX,
    audio_metadata,
    compute_hashes,
    describe_file,
    purge_stale_evidence,
    register_evidence,
    verify_custody_log,
)
from src.external_media import VIDEO_AND_AUDIO_EXTS, convert_to_forensic_wav, download_youtube_wav
from src.features import acoustic_summary, load_audio
from src.polygraph import extract_vsa_features
from src.report import (
    build_html_report,
    plot_emotion_bars,
    plot_link_timeline,
    plot_timeline,
    plot_waveform_spectrogram,
)
from src.test_videos import list_test_videos
from src.video_model import EvidenceNotAnalyzable, default_face_model

st.set_page_config(page_title="Adli Ses İnceleme Paneli", page_icon="🔊", layout="wide")
st.title("🔊 Tehdit ve Stres Analiz Paneli")
st.caption("YZM365 Adli Bilişim · Zeynep Tuncer (231118002)")

MODEL_PATH, FACE_PATH = default_audio_model(), default_face_model()
YT_DIR = C.ROOT / "data" / "external" / "youtube"
SRC_TEST, SRC_FILE, SRC_READY, SRC_YT = "🎬 Test videoları", "📂 Dosya yükle", "🎙️ Hazır ses kayıtları", "🔗 YouTube bağlantısı"


@st.cache_data(show_spinner=False)
def get_test_videos():
    return {v.name: v for v in list_test_videos()}


def ready_recordings() -> dict[str, Path]:
    names = {"Vaka 1: Acil çağrı, telefon hattı (Aktör 22)": C.DATA_DEMO / "demo_ifade_actor22_phone.wav",
             "Vaka 2: Sorgu ifadesi, temiz kayıt (Aktör 21)": C.DATA_DEMO / "demo_ifade_actor21.wav"}
    out = {k: p for k, p in names.items() if p.exists()}
    out.update({f"YouTube: {p.stem}": p for p in sorted(YT_DIR.glob("*.wav"))})
    return out


test_videos, ready = get_test_videos(), ready_recordings()

window, hop, sim_mode, snr_val = C.WINDOW_SEC, C.HOP_SEC, "Yok", 15
case_id, examiner = "DOSYA-2026-001", "Zeynep Tuncer"
if test_videos and not getattr(C, "PANEL_ALL_SOURCES", False):
    source_mode = SRC_TEST      # sade görünüm: tek kaynak test kümesi, sol menü yok
else:
    with st.sidebar:
        source_mode = st.radio("Ne incelenecek?", ([SRC_TEST] if test_videos else []) + [SRC_FILE] + ([SRC_READY] if ready else []) + [SRC_YT])
        if source_mode != SRC_TEST:
            with st.expander("Vaka bilgileri"):
                case_id = st.text_input("Dosya no", case_id)
                examiner = st.text_input("İnceleyen uzman", examiner)
            with st.expander("Gelişmiş ayarlar"):
                window = st.slider("Zaman penceresi (sn)", 2.0, 5.0, C.WINDOW_SEC, 0.5)
                hop = st.slider("Kayma adımı (sn)", 0.5, 3.0, C.HOP_SEC, 0.5)
                sim_mode = st.selectbox("Bozulma denemesi", ["Yok", "Telefon Hattı Filtresi (300-3400 Hz, μ-law)", "Ortam Gürültüsü Ekle (SNR)"])
                if sim_mode.startswith("Ortam"):
                    snr_val = st.slider("Gürültü SNR (dB)", 5, 25, 12)

# Model seçimi kullanıcıya sorulmaz. Test kümesinde en iyi ses modeli WavLM'dir; farklı mikrofonla kaydedilmiş dosyalarda
# (CREMA-D ölçümü) ilk model daha az yanlış alarm verdiği için yüklenen dosyalarda o kullanılır.
WAVLM_MODEL = C.MODELS_DIR / C.WAVLM_HEADS_PATH.name
if source_mode == SRC_TEST and WAVLM_MODEL.exists() and (C.MODELS_DIR / "wavlm-base-plus" / "pytorch_model.bin").exists():
    MODEL_PATH = WAVLM_MODEL


@st.cache_resource
def _load_analyzer(path: str):
    from src.analyze import ForensicAnalyzer
    return ForensicAnalyzer(Path(path))


def get_analyzer():
    return _load_analyzer(str(MODEL_PATH))


def fmt(v, spec, post=""):
    return "Ölçülemedi" if v is None else f"{v:{spec}}{post}"


@st.cache_data(show_spinner=False, max_entries=40)
def analyze_test_pair(audio: str, video: str, audio_model: str, face_model: str) -> dict:
    """Test kaydı delil değildir: gözetim günlüğüne yazılmaz. Aynı seçim yeniden hesaplanmaz."""
    from src.multimodal import analyze_multimodal_pair
    return analyze_multimodal_pair(audio, video, analyzer=_load_analyzer(audio_model), video_ckpt_path=face_model,
                                   separate_ravdess_wav=True)


def models_ready() -> bool:
    if not MODEL_PATH.exists():
        st.warning("Eğitilmiş model bulunamadı. Kurulum adımları README.md dosyasındadır.")
    elif not FACE_PATH.exists():
        st.warning("Yüz modeli bulunamadı. Kurulum adımları README.md dosyasındadır.")
    return MODEL_PATH.exists() and FACE_PATH.exists()


def show_link_and_mismatch(res: dict) -> None:
    fus, lk = res["fusion"], res.get("link")
    if lk and "error" not in lk:
        if lk["linked"]:
            st.success(f"🔗 Ses bu yüzle uyumlu (bağ puanı {lk['score']:.2f}, eşik {lk['threshold']:.2f})")
        else:
            st.error(f"🔗 Ses bu yüze veya bu ana ait olmayabilir: dublaj, kayma ya da montaj "
                     f"(bağ puanı {lk['score']:.2f}, eşik {lk['threshold']:.2f})")
    elif lk:
        st.warning(f"🔗 Ses-yüz bağı ölçülemedi: {lk['error']}")
    text = f"{fus['masking_diagnosis']} (puan %{fus['masking_score']*100:.0f}, eşik %{fus['masking_threshold']*100:.0f})"
    (st.warning if fus["masking_alert"] else st.success)(text)
    if not res["face_checked"]:
        st.warning("Yüz bulucu bu kurulumda yok: görüntünün ortası incelendi. Yüz ortada değilse sonucu kullanmayın.")


def show_channels(res: dict) -> None:
    fus = res["fusion"]
    st.dataframe(pd.DataFrame([
        {"Kaynak": k, "Duygu": fus[f"{p}_emotion"], "Tehdit": fus[f"{p}_threat"], "Stres olasılığı": f"%{fus[f'{p}_stress_prob']*100:.0f}"}
        for k, p in (("Ses modeli", "audio"), ("Yüz modeli", "video"), ("Ses + yüz (karar)", "fused"))]), width="stretch", hide_index=True)
    st.caption("Modelin incelediği kareler; yüzde, karenin karardaki ağırlığıdır.")
    for col, img, att in zip(st.columns(len(res["frames_rgb"])), res["frames_rgb"], res["frame_attention"]):
        col.image(img, caption=f"%{att*100:.0f}", width="stretch")
    lk = res.get("link")
    if lk and "error" not in lk:
        st.pyplot(plot_link_timeline(lk))


def is_stressed(res: dict) -> str:
    return "Yüksek" if res["fusion"]["fused_stress_prob"] >= 0.5 else "Normal"


def run_pair(audio: Path, video: Path) -> dict | None:
    try:
        return analyze_test_pair(str(audio), str(video), str(MODEL_PATH), str(FACE_PATH))
    except EvidenceNotAnalyzable as exc:
        st.warning(f"⚠️ {exc}")
        return None


def show_test_videos() -> None:
    f1, f2, f3 = st.columns([1, 1, 1], vertical_alignment="bottom")
    actors = f1.multiselect("Aktör", C.TEST_ACTORS, placeholder="Hepsi")
    emotions = f2.multiselect("Duygu", list(C.EMOTION_TR.values()), placeholder="Hepsi")
    pool = [n for n, v in test_videos.items() if (not actors or v.actor in actors) and (not emotions or v.emotion in emotions)]
    if f3.button("🎲 Rastgele 4 video getir", width="stretch"):
        st.session_state["tv_pick"] = random.sample(pool, min(4, len(pool)))
    chosen = st.session_state.get("tv_pick", [])
    picks = st.multiselect(f"Videolar ({len(pool)} kayıt)", [n for n in test_videos if n in pool or n in chosen], key="tv_pick",
                           max_selections=8, format_func=lambda n: test_videos[n].label, placeholder="Bir veya birkaç video seçin")
    if not picks:
        st.info("Listeden video seçin veya rastgele getirin; analiz kendiliğinden başlar. "
                "Bu kişiler (Aktör 21–24) modellerin eğitiminde hiç kullanılmadı.")
        return
    if not models_ready():
        return
    results, bar = {}, st.progress(0.0, "Videolar inceleniyor...")
    for i, n in enumerate(picks):
        bar.progress(i / len(picks), f"İnceleniyor: {test_videos[n].label}")
        res = run_pair(test_videos[n].audio, test_videos[n].video)
        if res is not None:
            results[n] = res
    bar.empty()
    if not results:
        return

    ok = lambda a, b: f"{'✅' if a == b else '❌'} {b}"
    # RAVDESS'te stres etiketi yoktur; oynanan yoğunluk stres göstergesi sayılır. Sakin duyguda bu anlamlı olmadığı için ✅/❌ konmaz.
    stress = lambda v, r: f"– {is_stressed(r)}" if v.emotion == "Sakin" else ok(v.stress, is_stressed(r))
    rows = [{"Video": test_videos[n].label,
             "Gerçek duygu": test_videos[n].emotion, "Duygu tahmini": ok(test_videos[n].emotion, r["fusion"]["fused_emotion"]),
             "Gerçek tehdit": test_videos[n].threat, "Tehdit tahmini": ok(test_videos[n].threat, r["fusion"]["fused_threat"]),
             "Oynanan yoğunluk": "Güçlü" if test_videos[n].strong else "Normal", "Stres tahmini": stress(test_videos[n], r)}
            for n, r in results.items()]
    st.subheader("Sonuçlar")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    hits = [sum(r[k].startswith("✅") for r in rows) for k in ("Duygu tahmini", "Tehdit tahmini", "Stres tahmini")]
    judged = sum(not r["Stres tahmini"].startswith("–") for r in rows)
    st.caption(f"Doğru: duygu {hits[0]}/{len(rows)}, tehdit {hits[1]}/{len(rows)}" + (f", stres {hits[2]}/{judged}. " if judged else ". ") +
               "Birkaç video genel başarıyı göstermez; onun için **Eğitim ve Başarım** sekmesine bakın.")
    st.caption("Veri kümesinde stres etiketi yoktur: oyuncunun duyguyu normal mi güçlü mü oynadığı yazar. Güçlü oynanan kayıt "
               "yüksek stres göstergesi sayılır. Sakin duyguda bu anlamlı olmadığı için doğru/yanlış işareti konmaz (–).")

    for n, res in results.items():
        v, fus = test_videos[n], res["fusion"]
        with st.container(border=True):
            left, right = st.columns([1, 1.6])
            left.video(str(v.playback))
            with right:
                st.markdown(f"**{v.label}**")
                m = st.columns(3)
                m[0].metric("Duygu", fus["fused_emotion"])
                m[1].metric("Tehdit", fus["fused_threat"])
                m[2].metric("Stres", f"%{fus['fused_stress_prob']*100:.0f}")
                show_link_and_mismatch(res)
            with st.expander("Ayrıntılar"):
                show_channels(res)


def show_montage() -> None:
    st.caption("Bir videonun görüntüsüne aynı kişinin başka kaydındaki sesi takar. "
               "Bağ modeli başka cümlenin sesini 24 aktörlük ölçümde %97, aynı cümlenin başka kaydını %81 oranında yakaladı; "
               "yani bazı montajlar kaçabilir.")
    c1, c2, c3 = st.columns([0.6, 1.2, 1.2])
    actor = c1.selectbox("Aktör", C.TEST_ACTORS, key="mt_actor")
    names = [n for n, v in test_videos.items() if v.actor == actor]
    first = lambda emo, sentence: next((i for i, n in enumerate(names)
                                        if test_videos[n].emotion == emo and test_videos[n].sentence == sentence), 0)
    face = c2.selectbox("Görüntü", names, index=first("Sakin", 1), format_func=lambda n: test_videos[n].label, key=f"mt_face_{actor}")
    voice = c3.selectbox("Ses", names, index=first("Öfkeli", 2), format_func=lambda n: test_videos[n].label, key=f"mt_voice_{actor}")
    if not models_ready():
        return
    with st.spinner("İnceleniyor..."):
        res = run_pair(test_videos[voice].audio, test_videos[face].video)
    if res is None:
        return
    left, right = st.columns([1, 1.6])
    left.video(str(test_videos[face].video))
    left.audio(str(test_videos[voice].audio))
    with right:
        if face == voice:
            st.info("Görüntü ve ses aynı kayıttan; montaj yok.")
        show_link_and_mismatch(res)
    with st.expander("Ayrıntılar"):
        show_channels(res)


def show_performance() -> None:
    metrics_file = C.REPORTS_DIR / "metrics.json"
    if not metrics_file.exists():
        st.info("Henüz `reports/metrics.json` bulunamadı.")
        return
    mdata = json.loads(metrics_file.read_text(encoding="utf-8"))

    mm_json = C.REPORTS_DIR / "multimodal_metrics.json"
    if mm_json.exists():
        st.subheader("Ses + Yüz: Başarım")
        st.caption("Panelde kurulu modeller, eğitimde bulunmayan 4 test aktörü, temiz ses.")
        mm_d = json.loads(mm_json.read_text(encoding="utf-8"))
        mk = mm_d.get("masking_and_polygraph_eval", {})
        mc_top = st.columns(4)
        mc_top[0].metric("Tehdit doğruluğu", f"%{mm_d['fusion_clean']['threat_acc']*100:.1f}")
        mc_top[1].metric("Duygu doğruluğu", f"%{mm_d['fusion_clean']['emotion_acc']*100:.1f}")
        mc_top[2].metric("Stres doğruluğu", f"%{mm_d['fusion_clean']['intensity_acc']*100:.1f}")
        mc_top[3].metric("Uyuşmazlık testi ROC-AUC", f"{mk.get('masking_roc_auc', 0):.3f}")
        with st.expander("Ses + yüz ayrıntıları"):
            if "masking_threshold" in mk:
                st.caption(
                    f"Uyuşmazlık uyarısı, eşik {mk['masking_threshold']:.2f}: dengeli doğruluk %{mk['masking_balanced_acc']*100:.1f}, "
                    f"yakalama %{mk['masking_sensitivity']*100:.1f}, yanlış alarm %{mk['masking_false_alarm_rate']*100:.1f}. "
                    "ROC-AUC bir başarı yüzdesi değildir. Test, aynı aktörün farklı kayıtlarından yapay olarak birleştirilen "
                    "çiftlerle yapıldı; gerçek duygu gizleme üzerinde doğrulanmadı ve gizleme tespiti olarak kullanılamaz.")
            mm_img = C.REPORTS_DIR / "multimodal_comparison.png"
            if mm_img.exists():
                st.image(str(mm_img), caption="Sadece Ses vs. Sadece Görüntü vs. Çok Kipli Füzyon Karşılaştırması")
            cm_mm = C.REPORTS_DIR / "cm_multimodal_emotion.png"
            if cm_mm.exists():
                st.image(str(cm_mm), caption="Çok Kipli (Ses + Görüntü) 8-Sınıf Duygu Karmaşıklık Matrisi", width=520)

    sp_info = mdata.get("split", {})
    st.subheader("Yalnız Ses: Başarım Özeti")
    if sp_info.get("speaker_independent"):
        st.caption(f"Konuşmacıdan bağımsız: test aktörleri ({', '.join(map(str, sp_info['test_actors']))}) eğitimde hiç kullanılmadı.")
    else:
        st.warning("Bu sonuçlar konuşmacıdan bağımsız değil: aynı aktörler eğitimde de var. Yeni kişilerde başarı daha düşük olur.")
    rows_m = []
    label_map = {
        "test_overall": "Genel (Tüm Koşullar)",
        "test_clean": "Temiz Kayıtlar (Clean)",
        "test_noisy": "Ortam Gürültülü (5–20 dB SNR)",
        "test_phone": "Telefon Hattı (300–3400 Hz, μ-law)",
    }
    for k, title in label_map.items():
        if k in mdata:
            r = mdata[k]
            rows_m.append({
                "Adli Test Koşulu": title,
                "Duygu Doğruluğu (8 Sınıf)": f"%{r['emotion_acc']*100:.1f}",
                "Duygu Makro-F1": f"%{r['emotion_f1']*100:.1f}",
                "Tehdit Doğruluğu (3 Sınıf)": f"%{r['threat_acc']*100:.1f}",
                "Tehdit Makro-F1": f"%{r['threat_f1']*100:.1f}",
                "Stres Doğruluğu (2 Sınıf)": f"%{r['intensity_acc']*100:.1f}",
                "Stres Makro-F1": f"%{r['intensity_f1']*100:.1f}",
            })
    st.dataframe(pd.DataFrame(rows_m), width="stretch", hide_index=True)

    with st.expander("Ses modeli ayrıntıları"):
        al = mdata.get("alarm")
        if al:
            st.markdown("**Alarm başarımı (test aktörleri)**")
            ac = st.columns(3)
            ac[0].metric("Uzun Kayıt: Yakalama / Yanlış", f"%{al['test']['catch_rate']*100:.1f} / %{al['test']['false_alarm_rate']*100:.1f}")
            if "test_short_clips" in al:
                sc = al["test_short_clips"]
                ac[1].metric("Tek Cümle: Yakalama / Yanlış", f"%{sc['catch_rate']*100:.1f} / %{sc['false_alarm_rate']*100:.1f}")
            ac[2].metric("Eşikler (kritik / stres)", f"{al['critical_threshold']:.2f} / {al['stress_threshold']:.2f}")
            st.caption("Eşikler yalnızca doğrulama aktörlerinde, hem tek cümlelik hem uzun kayıtlarda yanlış alarm en fazla "
                       f"%{al['max_false_alarm_on_val']*100:.0f} olacak biçimde seçildi. Uzun kayıtlarda karar, aynı konuşma "
                       "bölümündeki ±2 komşu pencerenin ortalamasıyla verilir.")

        cond_img = C.REPORTS_DIR / "forensic_conditions.png"
        if cond_img.exists():
            st.image(str(cond_img), caption="Adli Koşullara Göre Test Başarımı")

        mc1, mc2, mc3 = st.columns(3)
        for col, fn, cap in [
            (mc1, "cm_threat.png", "Adli Tehdit Karmaşıklık Matrisi"),
            (mc2, "cm_emotion.png", "8-Sınıf Duygu Karmaşıklık Matrisi"),
            (mc3, "cm_intensity.png", "Stres Yoğunluğu Karmaşıklık Matrisi"),
        ]:
            p_img = C.REPORTS_DIR / fn
            if p_img.exists():
                col.image(str(p_img), caption=cap)

    ext_json = C.REPORTS_DIR / "external_eval_summary.json"
    if ext_json.exists():
        with st.expander("Farklı kayıtlarda başarım (CREMA-D ve YouTube)"):
            ext_data = json.loads(ext_json.read_text(encoding="utf-8"))
            cb = ext_data.get("cremad_benchmark", {})
            ec = st.columns(4)
            ec[0].metric("CREMA-D Tehdit Doğruluğu (3 Sınıf)", f"%{cb.get('threat_3class_acc', 0)*100:.1f}")
            ec[1].metric("CREMA-D Alarm Yakalama", f"%{cb.get('alarm_catch_rate', 0)*100:.1f}")
            ec[2].metric("CREMA-D Yanlış Alarm", f"%{cb.get('alarm_false_rate', 0)*100:.1f}")
            ec[3].metric("CREMA-D Kritik Tehdit ROC-AUC", f"{cb.get('critical_threat_roc_auc', 0):.3f}")
            st.caption(f"{cb.get('n_recordings', 0)} CREMA-D kaydı; doğru bulunan mutlu kayıt {cb.get('happy_correct', 0)}/{cb.get('n_happy', 0)}. "
                       f"{len(ext_data.get('youtube_cases', []))} YouTube kaydının gerçek etiketi yoktur, doğruluk hesabına girmez.")
            ext_img = C.REPORTS_DIR / "external_validation.png"
            if ext_img.exists():
                st.image(str(ext_img), caption="CREMA-D Açık Veri Kümesi ve Gerçek YouTube Videoları Doğrulama Grafiği")
            yt_cases = ext_data.get("youtube_cases", [])
            if yt_cases:
                st.dataframe(pd.DataFrame(yt_cases)[["scenario", "title", "alarm_windows", "windows_speech", "alarm_rate", "mean_stress_prob", "dominant_emotion", "url"]],
                             width="stretch", hide_index=True)


def show_training() -> None:
    wavlm = MODEL_PATH.name == C.WAVLM_HEADS_PATH.name
    st.subheader("Eğitim")
    c = st.columns(3)
    c[0].metric("Eğitim", "18 kişi", "1080 konuşma kaydı", delta_color="off", delta_arrow="off")
    c[1].metric("Doğrulama", "2 kişi", "120 konuşma kaydı", delta_color="off", delta_arrow="off")
    c[2].metric("Test", "4 kişi", "240 konuşma kaydı", delta_color="off", delta_arrow="off")
    st.caption("Veri kümesi RAVDESS (1440 konuşma videosu). Test edilen kişiler eğitimde hiç kullanılmadı.")
    audio_row = ({"Model": "Ses (duygu, tehdit, stres)", "Hazır alınan kısım": "WavLM-base-plus",
                  "Bizim eğittiğimiz kısım": "5 sınıflandırıcı (temiz, gürültülü ve telefon sesiyle)", "Eğitim": "40 epoch × 5"} if wavlm else
                 {"Model": "Ses (duygu, tehdit, stres)", "Hazır alınan kısım": "Yok",
                  "Bizim eğittiğimiz kısım": "Tamamı (1080 konuşma + 748 şarkı kaydı, üç ses koşulu)", "Eğitim": "35 epoch"})
    st.dataframe(pd.DataFrame([
        audio_row,
        {"Model": "Yüz (duygu, tehdit, stres)", "Hazır alınan kısım": "EfficientNet-B2 (EmotiEffLib)",
         "Bizim eğittiğimiz kısım": "5 BiGRU + zamansal dikkat", "Eğitim": "45 epoch × 5"},
        {"Model": "Ses-yüz bağı", "Hazır alınan kısım": "Yok", "Bizim eğittiğimiz kısım": "Tamamı", "Eğitim": "30 epoch"},
    ]), width="stretch", hide_index=True)
    curves = C.REPORTS_DIR / "training_curves.png"
    if curves.exists():
        with st.expander("Eğitim eğrisi: baştan sona eğittiğimiz ilk ses modeli"):
            st.image(str(curves))
            if wavlm:
                st.caption("Panel bu modeli değil, test kümesinde daha başarılı olan WavLM tabanlı modeli kullanıyor.")


def show_test_performance() -> None:
    """Panelin kendi akışıyla 240 test videosunda ölçülen başarı (src/eval_test_videos.py) ve 24 kişilik çapraz ölçüm."""
    f = C.REPORTS_DIR / "test_videos_metrics.json"
    key = "wavlm" if MODEL_PATH.name == C.WAVLM_HEADS_PATH.name else "ilk"
    data = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"models": {}}
    if key not in data["models"]:
        st.info("Test ölçümü bulunamadı. `python -m src.eval_test_videos` ile oluşturulur.")
        return
    d, pct = data["models"][key], lambda x: f"%{x*100:.1f}"
    st.subheader(f"Test sonucu: {d['n']} video")
    c = st.columns(3)
    for col, k, title in zip(c, ("threat", "emotion", "stress"), ("Tehdit (3 sınıf)", "Duygu (8 sınıf)", "Stres (2 sınıf)")):
        col.metric(title, pct(d["fused"][f"{k}_acc"]), f"F1 {pct(d['fused'][f'{k}_f1'])}", delta_color="off", delta_arrow="off")
    st.caption("Büyük sayı doğruluktur: listedeki videoların kaçta kaçının doğru bilindiği. "
               "Stres, oynanan yoğunluğa (normal / güçlü) göre ve sakin videolar dahil ölçülmüştür.")
    st.dataframe(pd.DataFrame([
        {"Kullanılan": name, "Tehdit doğruluğu": pct(d[p]["threat_acc"]), "Tehdit F1": pct(d[p]["threat_f1"]),
         "Duygu doğruluğu": pct(d[p]["emotion_acc"]), "Duygu F1": pct(d[p]["emotion_f1"]),
         "Stres doğruluğu": pct(d[p]["stress_acc"]), "Stres F1": pct(d[p]["stress_f1"])}
        for name, p in (("Yalnız ses", "audio"), ("Yalnız yüz", "video"), ("Ses + yüz (karar)", "fused"))]), width="stretch", hide_index=True)
    with st.expander("Hangi duygular karışıyor?"):
        names = data["emotions"]
        st.dataframe(pd.DataFrame(d["confusion_emotion"], index=names, columns=names), width="stretch")
        st.caption("Satır gerçek duygu, sütun tahmin; sayılar video adedi.")
    cv_file = C.REPORTS_DIR / "wavlm_face_metrics.json"
    if key == "wavlm" and cv_file.exists():
        with st.expander("24 kişinin tamamında çapraz ölçüm"):
            cv = json.loads(cv_file.read_text(encoding="utf-8"))["cross_validation"]
            show = lambda x: f"%{x['mean']*100:.1f} ± {x['std']*100:.1f}"
            st.dataframe(pd.DataFrame([
                {"Model": name, "Tehdit doğruluğu": show(cv[k]["threat_acc"]), "Duygu doğruluğu": show(cv[k]["emotion_acc"]), "Stres F1": show(cv[k]["intensity_f1"])}
                for name, k in (("WavLM + EfficientNet-B2 (panelde)", "wavlm+efficientnet"), ("Yalnız ses: WavLM", "wavlm"),
                                ("Yalnız yüz: EfficientNet-B2", "efficientnet"), ("İlk ses modeli + EfficientNet-B2", "ilk+efficientnet"))]),
                width="stretch", hide_index=True)
            st.caption("Her kişi, onu hiç görmemiş bir modelle test edildi; 6 grubun ortalaması ± sapması. "
                       "WavLM farklı mikrofonla kaydedilmiş seslerde (CREMA-D) daha zayıftır; bu sonuçlar RAVDESS için geçerlidir.")


def show_forensic_report() -> None:
    name = st.selectbox("Rapor alınacak video", st.session_state.get("tv_pick") or list(test_videos), format_func=lambda n: test_videos[n].label)
    wav = test_videos[name].audio
    st.code(f"Dosya  : {wav.name}\nSHA-256: {compute_hashes(wav)['sha256']}")
    if not models_ready():
        return
    key = (name, MODEL_PATH.name)
    if st.button("Rapor oluştur", type="primary"):
        with st.spinner("Ses inceleniyor..."):
            st.session_state["tv_report"] = (key, get_analyzer().analyze_file(
                wav, case_id, examiner, original={**describe_file(wav), "file_name": wav.name}, original_path=wav))
    st.caption("Rapor videonun ses kaydını inceler ve gözetim günlüğüne bir kayıt ekler.")
    saved = st.session_state.get("tv_report")
    if not saved or saved[0] != key:
        return
    res = saved[1]
    if res["summary"]["integrity_verified_after_analysis"]:
        st.success("Dosya analizden sonra yeniden doğrulandı: SHA-256 özeti aynı.")
    else:
        st.error("❌ Dosyanın SHA-256 özeti analizden sonra doğrulanamadı.")
    st.pyplot(plot_timeline(res["timeline"], res["model"]["alarm_stress_threshold"]))
    d1, d2 = st.columns(2)
    d1.download_button("📄 Raporu indir (HTML)", build_html_report(res, load_audio(wav)), file_name=f"adli_rapor_{name}.html",
                       mime="text/html", width="stretch")
    d2.download_button("🧾 Zaman çizelgesi (CSV)", res["timeline"].to_csv(index=False), file_name=f"timeline_{name}.csv",
                       mime="text/csv", width="stretch")


if source_mode == SRC_TEST:
    tab_v, tab_p, tab_m, tab_r = st.tabs(["Videolar", "Eğitim ve Başarım", "Montaj denemesi", "Adli Rapor"])
    with tab_v:
        show_test_videos()
    with tab_p:
        show_test_performance()
        show_training()
    with tab_m:
        if st.toggle("Montaj denemesini aç"):
            show_montage()
        else:
            st.info("Açınca seçili kişinin sakin görüntüsüne öfkeli sesi takılır; görüntüyü ve sesi değiştirebilirsiniz.")
    with tab_r:
        show_forensic_report()
    st.stop()

raw_bytes: bytes | None = None
orig_name: str = ""
truth_csv: Path | None = None
original: dict | None = None          # el konulan / indirilen orijinal dosyanın kimliği
original_path: Path | None = None     # orijinal dosya elimizdeyse analiz sonrası yeniden doğrulanır
derivations: list[str] = []           # orijinalden incelenen dosyaya uygulanan işlemler
video_path: Path | None = None        # yüklenen dosya videoysa Ses + Yüz sekmesi bunu kullanır

# Delil kopyaları oturuma özel klasörde tutulur; oturum veya panel kapanınca klasör silinir
if "evidence_tmp" not in st.session_state:
    purge_stale_evidence()
    st.session_state["evidence_tmp"] = tempfile.TemporaryDirectory(prefix=EVIDENCE_TMP_PREFIX, ignore_cleanup_errors=True)
evidence_dir = Path(st.session_state["evidence_tmp"].name)

if source_mode == SRC_FILE:
    uploaded = st.file_uploader("Ses veya video dosyası", type=VIDEO_AND_AUDIO_EXTS)
    if uploaded:
        up_bytes = uploaded.getvalue()
        up_name = Path(uploaded.name).name
        ext = Path(up_name).suffix.lower().lstrip(".")
        if ext in ("mp4", "mkv", "webm", "avi", "mov", "m4a"):
            tmp_vid = evidence_dir / f"vid_{hashlib.sha256(up_bytes).hexdigest()[:12]}_{up_name}"
            tmp_vid.write_bytes(up_bytes)
            # Özet, dönüştürmeden ÖNCE ve yüklenen orijinal dosyadan alınır
            original = {**describe_file(tmp_vid), "file_name": up_name}
            original_path = tmp_vid
            derivations.append("FFmpeg ile ses izi çıkarıldı (16 kHz, mono, PCM16 WAV)")
            out_w = convert_to_forensic_wav(tmp_vid, tmp_vid.with_suffix(".wav"))
            raw_bytes = out_w.read_bytes()
            orig_name = out_w.name
            if ext != "m4a":
                video_path, video_audio = tmp_vid, out_w
        else:
            raw_bytes = up_bytes
            orig_name = up_name
elif source_mode == SRC_YT:
    yt_col1, yt_col2 = st.columns([3, 1])
    yt_url = yt_col1.text_input("YouTube bağlantısı", placeholder="https://www.youtube.com/watch?v=...")
    yt_max = yt_col2.number_input("En fazla (sn)", min_value=15, max_value=180, value=60, step=15)
    if yt_url and st.button("Sesi indir", type="primary"):
        with st.spinner("Ses indiriliyor..."):
            yt_info = download_youtube_wav(yt_url.strip(), evidence_dir, max_duration_sec=int(yt_max))
            st.session_state["yt_loaded"] = yt_info
    yt_saved = st.session_state.get("yt_loaded")
    if yt_saved and Path(yt_saved["wav_path"]).exists():
        wp = Path(yt_saved["wav_path"])
        raw_bytes = wp.read_bytes()
        orig_name = wp.name
        original = yt_saved["source"]
        derivations.append(f"YouTube akışının ilk {yt_saved['clipped_to_sec']} saniyesi 16 kHz mono WAV'a dönüştürüldü")
        st.success(f"📺 **YouTube Kaynağı:** {yt_saved['title']} ({yt_saved['uploader']}) · {yt_saved['webpage_url']}")
elif source_mode == SRC_READY:
    picked = ready[st.selectbox("Kayıt", list(ready))]
    raw_bytes, orig_name = picked.read_bytes(), picked.name
    truth_csv = picked.with_name(f"{picked.stem}_gercek_etiketler.csv")
    if picked.parent == YT_DIR:
        derivations.append("Daha önce YouTube'dan dönüştürülmüş WAV; indirilen orijinal akışın özeti kayıtlı değil")
        for mp in YT_DIR.glob("*_meta.json"):
            md = json.loads(mp.read_text(encoding="utf-8"))
            if Path(md.get("wav_path", "")).name == picked.name:
                st.caption(f"{md['title']} ({md['uploader']}) · {md['webpage_url']}")
                break

if raw_bytes is None:
    st.info("Dosyayı yükleyin veya bağlantıyı yapıştırın; sekmeler ardından açılır.")
    st.stop()

path = evidence_dir / f"{hashlib.sha256(raw_bytes).hexdigest()[:16]}_{orig_name}"
path.write_bytes(raw_bytes)
if original is None:
    original = {**describe_file(path), "file_name": orig_name}
    original_path = path
# İsteğe bağlı canlı adli kanal simülasyonu
if not sim_mode.startswith("Yok"):
    y_base = load_audio(path)
    rng = np.random.default_rng(C.SEED)
    if sim_mode.startswith("Telefon"):
        y_sim = telephone_channel(y_base, C.SAMPLE_RATE, rng)
        sim_tag = "sim_phone"
    else:
        y_sim = add_noise(y_base, float(snr_val), rng)
        sim_tag = f"sim_snr{snr_val}"
    sim_buf = io.BytesIO()
    sf.write(sim_buf, y_sim, C.SAMPLE_RATE, format="WAV", subtype="PCM_16")
    raw_bytes = sim_buf.getvalue()
    orig_name = f"{Path(orig_name).stem}_{sim_tag}.wav"
    path = evidence_dir / f"{hashlib.sha256(raw_bytes).hexdigest()[:16]}_{orig_name}"
    path.write_bytes(raw_bytes)
    derivations.append(f"TEST AMAÇLI SİMÜLASYON uygulandı: {sim_mode}" + (f" {snr_val} dB" if "snr" in sim_tag else ""))
    st.warning(f"🔬 Canlı simülasyon uygulandı: **{sim_mode}** (`{orig_name}`)")

y = load_audio(path)
derivation = "; ".join(derivations)

# Sonuç yalnızca üretildiği delil ve ayarlar için geçerlidir; başka girdiye ait sonuç gösterilmez
analysis_key = (str(path), original["sha256"], derivation, case_id, examiner, window, hop, MODEL_PATH.name)
result = st.session_state.get("result") if st.session_state.get("result_key") == analysis_key else None

tab_an, tab_mm, tab_ac, tab_ev, tab_rep, tab_perf = st.tabs(
    ["Analiz", "Ses + Yüz", "Ses Ölçümleri", "Delil", "Rapor", "Model Başarımı"])

with tab_an:
    if not MODEL_PATH.exists():
        st.warning("Eğitilmiş model bulunamadı. Kurulum adımları README.md dosyasındadır.")
    elif st.button("Analizi Başlat" if result is None else "Yeniden Çalıştır", type="primary"):
        with st.spinner("Ses delili kayan zaman pencereleriyle inceleniyor..."):
            result = get_analyzer().analyze_file(path, case_id, examiner, window=window, hop=hop, original=original,
                                                 original_path=original_path, derivation=derivation)
        st.session_state["result"], st.session_state["result_key"] = result, analysis_key
        st.rerun()   # gözetim günlüğü ve rapor sekmesi yeni kaydı göstersin
    if not MODEL_PATH.exists():
        pass
    elif result is None:
        st.audio(raw_bytes)
        st.caption("Her analiz gözetim günlüğüne bir kayıt ekler.")
    else:
        sm, df = result["summary"], result["timeline"]

        c = st.columns(4)
        c[0].metric("Baskın duygu", sm["dominant_emotion"] or "-")
        c[1].metric("Alarm verilen pencere", f"{sm['alarm_windows']} / {sm['windows_speech']}")
        c[2].metric("En yüksek stres", f"%{sm['max_stress_prob'] * 100:.1f}" if sm["max_stress_prob"] is not None else "-")
        c[3].metric("Analiz süresi", f"{sm['analysis_seconds']} sn")
        if not sm["integrity_verified_after_analysis"]:
            st.error("❌ Delilin SHA-256 özeti analizden sonra doğrulanamadı.")

        if sm["alarm_windows"]:
            st.error(f"⚠️ {sm['alarm_windows']} zaman penceresinde kritik tehdit (öfke/korku) veya yüksek stres bulundu. "
                     "Bu bir ön eleme uyarısıdır, kesin sonuç değildir.")
        else:
            st.success("✅ Alarm verilen pencere yok. Bu, kayıtta risk olmadığını kanıtlamaz.")

        if sm["windows_not_speech"]:
            st.warning(f"{sm['windows_not_speech']} pencerede konuşma bulunamadı (ton, gürültü, siren vb.); bunlar için tahmin üretilmedi.")
        if sm["uncertain_windows"]:
            st.info(f"{sm['uncertain_windows']} pencerenin sonucu belirsiz: tehdit olasılığı %{C.UNCERTAIN_BELOW*100:.0f} altında "
                    f"veya kayıt {C.LEVEL_CHECK_DB:.0f} dB kısılıp yükseltilince alarm kararı değişiyor ({sm['level_sensitive_windows']} pencere).")

        st.pyplot(plot_timeline(df, result["model"]["alarm_stress_threshold"]))

        cols = {"start_sec": "Başlangıç (sn)", "end_sec": "Bitiş (sn)", "emotion": "Duygu", "emotion_conf": "Duygu güveni",
                "threat": "Tehdit", "threat_conf": "Tehdit güveni", "stress_prob": "Stres olasılığı", "stress_level": "Stres",
                "uncertain": "Belirsiz", "alarm": "Alarm"}
        with st.expander("Bütün pencereler (tablo)"):
            st.dataframe(df[list(cols)].rename(columns=cols), width="stretch", hide_index=True)

        speech_df = df[~df.silent].reset_index(drop=True)
        if not speech_df.empty:
            st.subheader("Bir bölümü dinle")
            win_options = [
                f"[{r.start_sec:.1f}s – {r.end_sec:.1f}s] {'⚠️ ' if r.alarm else ''}{r.emotion} ({r.threat}) | Stres: %{r.stress_prob*100:.0f}"
                for _, r in speech_df.iterrows()
            ]
            default_idx = int(speech_df["stress_prob"].idxmax()) if speech_df["stress_prob"].notna().any() else 0
            picked = st.selectbox("Bölüm (ilk gelen: en yüksek stres anı)", range(len(win_options)),
                                  index=default_idx, format_func=lambda i: win_options[i])
            prow = speech_df.iloc[picked]
            seg_audio = y[int(prow.start_sec * C.SAMPLE_RATE): int(prow.end_sec * C.SAMPLE_RATE)]
            seg_buf = io.BytesIO()
            sf.write(seg_buf, seg_audio, C.SAMPLE_RATE, format="WAV", subtype="PCM_16")
            pc1, pc2 = st.columns([1, 1.5])
            with pc1:
                st.markdown(
                    f"**Seçilen Aralık:** `{prow.start_sec:.1f} sn – {prow.end_sec:.1f} sn`  \n"
                    f"**Tahmin Edilen Duygu:** `{prow.emotion}` (Güven: `%{prow.emotion_conf*100:.1f}`)  \n"
                    f"**Adli Tehdit Sınıfı:** `{prow.threat}` (Güven: `%{prow.threat_conf*100:.1f}`)  \n"
                    f"**Yüksek Stres Olasılığı:** `%{prow.stress_prob*100:.1f}` (`{prow.stress_level}`)"
                )
                st.audio(seg_buf.getvalue())
            with pc2:
                st.pyplot(plot_emotion_bars(prow))

        if truth_csv is not None and truth_csv.exists():
            with st.expander("Gerçek etiketler"):
                st.dataframe(pd.read_csv(truth_csv), width="stretch", hide_index=True)

with tab_mm:
    if video_path is None:
        st.info("Bu sekme yüklenen video dosyaları içindir. Test videoları için sol menüden **Test videoları**nı seçin.")
    elif models_ready():
        mm_key = (str(video_audio), str(video_path), case_id, examiner, MODEL_PATH.name, FACE_PATH.name)
        if st.button("Ses + Yüz Analizini Başlat", key="mm_run", type="primary"):
            from src.multimodal import analyze_multimodal_pair
            with st.spinner("Ses ve görüntü birlikte inceleniyor..."):
                register_evidence(video_audio, case_id, examiner, original=original,
                                  derivation="Çok kipli inceleme: FFmpeg ile ses izi çıkarıldı (16 kHz, mono, PCM16 WAV)")
                try:
                    st.session_state["mm_result"] = analyze_multimodal_pair(video_audio, video_path, analyzer=get_analyzer())
                    st.session_state["mm_key"] = mm_key
                except EvidenceNotAnalyzable as exc:
                    st.session_state.pop("mm_key", None)
                    st.warning(f"⚠️ {exc}")
        left, right = st.columns([1, 1.6])
        left.video(str(video_path))
        if st.session_state.get("mm_key") == mm_key:
            mm_res = st.session_state["mm_result"]
            with right:
                m = st.columns(3)
                m[0].metric("Duygu", mm_res["fusion"]["fused_emotion"])
                m[1].metric("Tehdit", mm_res["fusion"]["fused_threat"])
                m[2].metric("Stres", f"%{mm_res['fusion']['fused_stress_prob']*100:.0f}")
                show_link_and_mismatch(mm_res)
            with st.expander("Ayrıntılar"):
                show_channels(mm_res)
        st.caption("Uyuşmazlık ve bağ uyarıları yalan veya gizleme kanıtı değildir; kamera açısı, kötü ses ya da model hatası da "
                   "uyarıya yol açabilir.")

with tab_ac:
    st.pyplot(plot_waveform_spectrogram(y))
    s = acoustic_summary(y)
    vsa_all = extract_vsa_features(y, C.SAMPLE_RATE)
    c = st.columns(4)
    c[0].metric("Toplam Süre", f"{s['duration_sec']} sn")
    c[1].metric("Ortalama Enerji (RMS)", f"{s['rms_db']} dB")
    c[2].metric("Ortalama Pitch (F0)", f"{s['pitch_mean_hz']} Hz" if s["pitch_mean_hz"] else "-")
    c[3].metric("Pitch Değişkenliği (Std)", f"{s['pitch_std_hz']} Hz" if s["pitch_std_hz"] else "-")

    st.subheader("Ses Titreşimi Ölçümleri (Deneysel)")
    st.caption("Yalan veya stres kanıtı değildir; gösterge gerçek stres ölçümüyle doğrulanmadı. "
               "Yeterli sesli bölge yoksa değer üretilmez.")
    vc = st.columns(4)
    vc[0].metric("Frekans Titremesi (Jitter)", fmt(vsa_all["jitter_pct"], ".2f", "%"))
    vc[1].metric("Genlik Titremesi (Shimmer)", fmt(vsa_all["shimmer_pct"], ".2f", "%"))
    vc[2].metric("Harmonik-Gürültü Oranı (HNR)", fmt(vsa_all["hnr_db"], ".1f", post=" dB"))
    vc[3].metric("Birleşik Gösterge (Deneysel)", fmt(vsa_all["vsa_polygraph_score"], ".1f", post=" / 100"))
    with st.expander("Ayrıntılı MFCC / Kroma / ZCR / Mikro-Titreme Vektörleri"):
        st.json({**s, "vsa_polygraph": vsa_all})

with tab_ev:
    hashes, meta = compute_hashes(path), audio_metadata(path)
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.subheader("Delil Özetleri (Hash)")
        st.caption("Orijinal delil")
        st.code(f"Dosya  : {original['file_name']}\nMD5    : {original['md5']}\nSHA-256: {original['sha256']}")
        if hashes["sha256"] != original["sha256"]:
            st.caption(f"İncelenen türetilmiş dosya — {derivation}")
            st.code(f"Dosya  : {orig_name}\nMD5    : {hashes['md5']}\nSHA-256: {hashes['sha256']}")
        elif derivation:
            st.caption(derivation)
        expected = st.text_input("El koyma tutanağındaki beklenen SHA-256 özeti ile karşılaştır:", "")
        if expected:
            if expected.strip().lower() == original["sha256"]:
                st.success("✅ DELİL BÜTÜNLÜĞÜ DOĞRULANDI — SHA-256 özeti el koyma tutanağı ile birebir eşleşiyor.")
            elif expected.strip().lower() == hashes["sha256"]:
                st.warning("Bu özet, orijinal delile değil ondan türetilen inceleme dosyasına ait. Tutanaktaki değer orijinal dosyanın özeti olmalıdır.")
            else:
                st.error("❌ HASH UYUŞMAZLIĞI! Dosya bütünlüğü bozulmuş veya delil değiştirilmiş olabilir.")
        st.subheader("Ses Kaydı")
        st.audio(raw_bytes)
    with c2:
        st.subheader("Dosya Bilgileri")
        st.json(meta)

    if C.CUSTODY_LOG.exists():
        with st.expander("📜 Gözetim zinciri günlüğü", expanded=False):
            lines = [json.loads(ln) for ln in C.CUSTODY_LOG.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                st.dataframe(pd.DataFrame(lines).iloc[::-1], width="stretch", hide_index=True)
            chain = verify_custody_log()
            if not chain["ok"]:
                st.error(f"❌ Günlük zinciri bozuk: {chain['error']}. Yeni analiz kaydı eklenemez.")
            else:
                st.success(f"Günlük zinciri tutarlı: {chain['chained']} zincirli, {chain['legacy']} zincir öncesi kayıt.")
                st.caption(f"Son zincir özeti: `{chain['tip']}`. Sondan silmeyi fark edebilmek için bu değeri tutanağa da yazın.")

with tab_rep:
    if result is None:
        st.info("Rapor için önce **Analiz** sekmesinden analizi başlatın.")
    else:
        st.subheader("İndirilebilir Çıktılar")
        st.markdown("HTML raporu tarayıcıda açıp **Ctrl + P** ile PDF olarak kaydedebilirsiniz.")
        html_str = build_html_report(result, y)
        dc1, dc2, dc3 = st.columns(3)
        dc1.download_button("📄 HTML raporu indir", html_str,
                            file_name=f"adli_rapor_{case_id}.html", mime="text/html", width="stretch")
        dc2.download_button("🧾 Zaman çizelgesi (CSV)", result["timeline"].to_csv(index=False),
                            file_name=f"timeline_{case_id}.csv", mime="text/csv", width="stretch")
        dc3.download_button("🔐 Delil özeti (JSON)",
                            json.dumps({"evidence": result["evidence"], "summary": result["summary"], "model": result["model"]},
                                       ensure_ascii=False, indent=2, default=str),
                            file_name=f"delil_{case_id}.json", mime="application/json", width="stretch")

with tab_perf:
    show_performance()
