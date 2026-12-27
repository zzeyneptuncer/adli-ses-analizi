"""Hafta 11-12: Adli Ses İnceleme Paneli (Streamlit).

Çalıştırma:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

from src import config as C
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

st.set_page_config(page_title="Adli Ses İnceleme Paneli", page_icon="🔊", layout="wide")
st.title("🔊 Adli Ses Delili – Tehdit ve Stres Analiz Paneli")
st.caption("YZM365 Adli Bilişim · Zeynep TUNCER (231118002) | Senaryo A: Acil Çağrı Tehdit Analizi · Senaryo B: İfade/Sorgu Stres Analizi")

from src.analyze import default_audio_model
from src.video_model import default_face_model

MODEL_PATH = default_audio_model()
DEMO_PHONE = C.DATA_DEMO / "demo_ifade_actor22_phone.wav"
DEMO_CLEAN = C.DATA_DEMO / "demo_ifade_actor21.wav"
YT_DIR = C.ROOT / "data" / "external" / "youtube"

with st.sidebar:
    st.header("🗂️ Vaka & Uzman Bilgileri")
    case_id = st.text_input("Soruşturma / Dosya No", "DOSYA-2026-001")
    examiner = st.text_input("İnceleyen Adli Uzman", "Zeynep Tuncer")

    st.header("🎙️ Delil Kaynağı")
    source_options = [
        "📂 Bilgisayardan Ses / Video (.mp4, .wav) Yükle",
        "🔗 YouTube Video Linkinden (URL) İncele",
    ]
    if DEMO_PHONE.exists():
        source_options.append("📞 Hazır Vaka 1: Acil Çağrı / Telefon Hattı (Aktör 22)")
    if DEMO_CLEAN.exists():
        source_options.append("🎙️ Hazır Vaka 2: Sorgu İfadesi / Temiz Kayıt (Aktör 21)")
    if YT_DIR.exists() and list(YT_DIR.glob("*.wav")):
        source_options.append("🌐 Gerçek Dünya YouTube Test Vakaları")
    source_mode = st.radio("İncelenecek kaynak:", source_options)

    st.header("⚙️ Analiz & Simülasyon")
    window = st.slider("Zaman penceresi (sn)", 2.0, 5.0, C.WINDOW_SEC, 0.5)
    hop = st.slider("Kayma adımı (sn)", 0.5, 3.0, C.HOP_SEC, 0.5)
    sim_mode = st.selectbox(
        "Adli Kanal / Bozulma Simülasyonu (Test Amaçlı)",
        ["Yok (Orijinal Delil)", "Telefon Hattı Filtresi (300-3400 Hz, μ-law)", "Ortam Gürültüsü Ekle (SNR)"],
    )
    snr_val = st.slider("Gürültü SNR (dB)", 5, 25, 12) if sim_mode.startswith("Ortam") else 15

    st.markdown("---")
    WAVLM_MODEL = C.MODELS_DIR / C.WAVLM_HEADS_PATH.name
    if MODEL_PATH.name == "best_model.pt" and WAVLM_MODEL.exists():
        choice = st.radio("Ses modeli:", ["İlk model (önerilen)", "WavLM (deneysel)"],
                          help="İlk model farklı mikrofon ve kişilerle (CREMA-D) daha dengeli: yanlış alarm %10, "
                               "stres F1 %77. WavLM aynı stüdyo kayıtlarında (RAVDESS) daha doğru, ama CREMA-D'de "
                               "yanlış alarm %35 ve analiz yaklaşık 2 kat yavaş.")
        if choice.startswith("WavLM"):
            MODEL_PATH = WAVLM_MODEL
    st.write("Ses Modeli:", f"✅ `{MODEL_PATH.name}`" if MODEL_PATH.exists() else "❌ Bulunamadı")
    if MODEL_PATH.name == C.WAVLM_HEADS_PATH.name:
        st.caption("Hazır eğitilmiş WavLM-base-plus ses temeli (sabit) + RAVDESS ile eğitilmiş 5 küçük sınıflandırıcının ortalaması.")


@st.cache_resource
def _load_analyzer(path: str):
    from src.analyze import ForensicAnalyzer
    return ForensicAnalyzer(Path(path))


def get_analyzer():
    return _load_analyzer(str(MODEL_PATH))


raw_bytes: bytes | None = None
orig_name: str = ""
truth_csv: Path | None = None
original: dict | None = None          # el konulan / indirilen orijinal dosyanın kimliği
original_path: Path | None = None     # orijinal dosya elimizdeyse analiz sonrası yeniden doğrulanır
derivations: list[str] = []           # orijinalden incelenen dosyaya uygulanan işlemler

# Delil kopyaları oturuma özel klasörde tutulur; oturum veya panel kapanınca klasör silinir
if "evidence_tmp" not in st.session_state:
    purge_stale_evidence()
    st.session_state["evidence_tmp"] = tempfile.TemporaryDirectory(prefix=EVIDENCE_TMP_PREFIX, ignore_cleanup_errors=True)
evidence_dir = Path(st.session_state["evidence_tmp"].name)

if source_mode.startswith("📂"):
    uploaded = st.file_uploader(
        "Ses veya Video delilini yükleyin (.wav, .mp3, .flac, .ogg, .mp4, .mkv, .webm)",
        type=VIDEO_AND_AUDIO_EXTS,
    )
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
            st.info(f"🎬 Video dosyasından 16 kHz mono adli ses izi çıkarıldı: `{orig_name}`")
        else:
            raw_bytes = up_bytes
            orig_name = up_name
elif source_mode.startswith("🔗"):
    yt_col1, yt_col2 = st.columns([3, 1])
    yt_url = yt_col1.text_input("YouTube Video URL'si yapıştırın:", placeholder="https://www.youtube.com/watch?v=...")
    yt_max = yt_col2.number_input("Maks. Süre (sn)", min_value=15, max_value=180, value=60, step=15)
    if yt_url and st.button("⬇️ YouTube Ses İzini İndir ve Analiz Et", type="primary"):
        with st.spinner("YouTube videosundan ses izi indiriliyor ve 16 kHz WAV formatına dönüştürülüyor..."):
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
elif source_mode.startswith("🌐") and YT_DIR.exists():
    yt_wavs = sorted(YT_DIR.glob("*.wav"))
    picked_yt = st.selectbox("İndirilmiş gerçek YouTube test kaydını seçin:", yt_wavs, format_func=lambda p: p.name)
    if picked_yt:
        raw_bytes = picked_yt.read_bytes()
        orig_name = picked_yt.name
        derivations.append("Daha önce YouTube'dan dönüştürülmüş WAV; indirilen orijinal akışın özeti kayıtlı değil")
        for mp in YT_DIR.glob("*_meta.json"):
            md = json.loads(mp.read_text(encoding="utf-8"))
            if Path(md.get("wav_path", "")).name == picked_yt.name:
                st.info(f"📺 **YouTube Test Vakası:** {md['title']} ({md['uploader']}) · {md['webpage_url']}")
                break
elif source_mode.startswith("📞") and DEMO_PHONE.exists():
    raw_bytes = DEMO_PHONE.read_bytes()
    orig_name = DEMO_PHONE.name
    truth_csv = DEMO_PHONE.with_name(f"{DEMO_PHONE.stem}_gercek_etiketler.csv")
elif source_mode.startswith("🎙️") and DEMO_CLEAN.exists():
    raw_bytes = DEMO_CLEAN.read_bytes()
    orig_name = DEMO_CLEAN.name
    truth_csv = DEMO_CLEAN.with_name(f"{DEMO_CLEAN.stem}_gercek_etiketler.csv")

if raw_bytes is None:
    st.info("Sol menüden **Hazır Vaka**, **Gerçek Dünya YouTube Test Vakası**, **YouTube URL** veya **Ses/Video Dosyası** seçerek analize başlayabilirsiniz.")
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

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🔐 Delil & Gözetim Zinciri",
    "📈 Akustik Ölçümler",
    "🤖 Tehdit & Stres Analizi",
    "🎭 Çok Kipli (Ses+Görüntü) & Ses-Yüz Bağı",
    "📄 Resmi Adli Rapor",
    "📊 Model Başarımı",
])

with tab1:
    hashes, meta = compute_hashes(path), audio_metadata(path)
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.subheader("Kriptografik Delil Özetleri (Hash)")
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
        st.subheader("Ses Delili Dinleyici")
        st.audio(raw_bytes)
    with c2:
        st.subheader("Teknik Dosya Üst Verisi (Metadata)")
        st.json(meta)

    if C.CUSTODY_LOG.exists():
        with st.expander("📜 Gözetim Zinciri Kayıt Günlüğü (custody_log.jsonl)", expanded=False):
            lines = [json.loads(ln) for ln in C.CUSTODY_LOG.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                st.dataframe(pd.DataFrame(lines).iloc[::-1], width="stretch", hide_index=True)
            chain = verify_custody_log()
            if not chain["ok"]:
                st.error(f"❌ Günlük zinciri bozuk: {chain['error']}. Yeni analiz kaydı eklenemez.")
            else:
                st.success(f"Günlük zinciri tutarlı: {chain['chained']} zincirli, {chain['legacy']} zincir öncesi kayıt.")
                st.caption(f"Son zincir özeti: `{chain['tip']}`. Sondan silmeyi fark edebilmek için bu değeri tutanağa da yazın.")

with tab2:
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
    fmt = lambda v, spec, pre="", post="": "Ölçülemedi" if v is None else f"{pre}{v:{spec}}{post}"
    vc = st.columns(4)
    vc[0].metric("Frekans Titremesi (Jitter)", fmt(vsa_all["jitter_pct"], ".2f", "%"))
    vc[1].metric("Genlik Titremesi (Shimmer)", fmt(vsa_all["shimmer_pct"], ".2f", "%"))
    vc[2].metric("Harmonik-Gürültü Oranı (HNR)", fmt(vsa_all["hnr_db"], ".1f", post=" dB"))
    vc[3].metric("Birleşik Gösterge (Deneysel)", fmt(vsa_all["vsa_polygraph_score"], ".1f", post=" / 100"))
    with st.expander("Ayrıntılı MFCC / Kroma / ZCR / Mikro-Titreme Vektörleri"):
        st.json({**s, "vsa_polygraph": vsa_all})

with tab3:
    if not MODEL_PATH.exists():
        st.warning("Eğitilmiş model bulunamadı. Önce `python -m src.prepare_data`, `python -m src.train_wavlm --extract` ve `python -m src.install_wavlm` çalıştırın.")
    elif st.button("▶️ Analizi Başlat" if result is None else "🔁 Analizi Yeniden Çalıştır", type="primary"):
        with st.spinner("Ses delili kayan zaman pencereleriyle inceleniyor..."):
            result = get_analyzer().analyze_file(path, case_id, examiner, window=window, hop=hop, original=original,
                                                 original_path=original_path, derivation=derivation)
        st.session_state["result"], st.session_state["result_key"] = result, analysis_key
        st.rerun()   # gözetim günlüğü ve rapor sekmesi yeni kaydı göstersin
    if not MODEL_PATH.exists():
        pass
    elif result is None:
        st.info("Analiz yalnızca düğmeye basıldığında çalışır ve gözetim günlüğüne tek kayıt ekler. "
                "Delil, dosya no, uzman veya pencere ayarı değişirse yeniden başlatılması gerekir.")
    else:
        sm, df = result["summary"], result["timeline"]

        c = st.columns(5)
        c[0].metric("Baskın Duygu", sm["dominant_emotion"] or "-")
        c[1].metric("Kritik Alarm Penceresi", f"{sm['alarm_windows']} / {sm['windows_speech']}")
        c[2].metric("Tepe Stres Olasılığı", f"%{sm['max_stress_prob'] * 100:.1f}" if sm["max_stress_prob"] is not None else "-")
        c[3].metric("SHA-256 Sonrası Kontrol", "Doğrulandı ✅" if sm["integrity_verified_after_analysis"] else "Hata ❌")
        c[4].metric("Analiz Yanıt Süresi", f"{sm['analysis_seconds']} sn")

        if sm["alarm_windows"]:
            st.error(f"⚠️ Dikkat: İncelenen ses kaydının **{sm['alarm_windows']}** farklı zaman penceresinde **kritik tehdit (öfke/korku)** veya **yüksek stres** tespit edildi. Bu bir ön eleme uyarısıdır; yanlış alarm oranı **Model Başarımı** sekmesindedir.")
        else:
            st.success("✅ Ses kaydında kritik tehdit veya yüksek stres eşiği aşımı tespit edilmedi.")

        if sm["windows_not_speech"]:
            st.warning(f"{sm['windows_not_speech']} pencerede konuşma bulunamadı (ton, gürültü, siren vb.); bunlar için tahmin üretilmedi.")
        if sm["uncertain_windows"]:
            st.info(f"{sm['uncertain_windows']} pencerenin sonucu belirsiz: tehdit olasılığı %{C.UNCERTAIN_BELOW*100:.0f} altında "
                    f"veya kayıt {C.LEVEL_CHECK_DB:.0f} dB kısılıp yükseltilince alarm kararı değişiyor ({sm['level_sensitive_windows']} pencere).")

        st.pyplot(plot_timeline(df, result["model"]["alarm_stress_threshold"]))

        cols = ["start_sec", "end_sec", "emotion", "emotion_conf", "threat", "threat_conf", "stress_prob", "stress_level", "uncertain", "alarm"]
        st.subheader("Zaman Damgalı Adli Analiz Tablosu")
        st.dataframe(df[cols], width="stretch", hide_index=True)

        speech_df = df[~df.silent].reset_index(drop=True)
        if not speech_df.empty:
            st.subheader("🔍 Seçili Zaman Penceresini Dinle ve 8-Duygu Dağılımını İncele")
            win_options = [
                f"[{r.start_sec:.1f}s – {r.end_sec:.1f}s] {'⚠️ ' if r.alarm else ''}{r.emotion} ({r.threat}) | Stres: %{r.stress_prob*100:.0f}"
                for _, r in speech_df.iterrows()
            ]
            default_idx = int(speech_df["stress_prob"].idxmax()) if speech_df["stress_prob"].notna().any() else 0
            picked = st.selectbox("Zaman penceresi seçin (varsayılan: en yüksek stres anı):", range(len(win_options)),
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
            with st.expander("🎯 Simülasyon Gerçek Etiketleri (Ground Truth) ile Karşılaştır"):
                st.dataframe(pd.read_csv(truth_csv), width="stretch", hide_index=True)

with tab4:
    st.subheader("🎭 Çok Kipli İnceleme: Ses + Yüz Birleşimi, Yüz-Ses Duygu Uyuşmazlığı ve Ses-Yüz Bağı")
    audio_desc = "WavLM + 5 sınıflandırıcı, deneysel" if MODEL_PATH.name == C.WAVLM_HEADS_PATH.name else "ilk ses modeli"
    vid_ckpt_p = default_face_model()
    face_desc = ("EfficientNet-B2 + BiGRU" if vid_ckpt_p.name == C.FACE_EMOTION_PATH.name else "MobileNetV3-Small + BiGRU")
    st.caption(
        f"Üç ayrı model: **ses** ({audio_desc}), **yüz ifadesi** ({face_desc}) ve "
        "**Ses-Yüz Bağ Modeli** (ağız bölgesinin hareketi ile sesin aynı ana ait olup olmadığı)."
    )
    st.info("**Ne söyler, ne söylemez?** Yüz-ses duygu uyuşmazlığı, yüzden ve sesten okunan duyguların birbirini "
            "tutmadığını gösterir; bastırılmış ifade, kamera açısı, kötü ses ya da model hatası da buna yol açar. "
            "Ses-Yüz Bağ Modeli ise sesin bu kişiye ve bu ana ait olup olmadığını (dublaj, kayma, montaj) ölçer. "
            "**İkisi de yalan veya gizleme tespiti değildir**; uzmana yeniden izlenecek kayıtları gösterir.")
    vid_cache_p = C.DATA_PROCESSED / "video_speech.npz"
    if not MODEL_PATH.exists():
        st.warning("Çok kipli analiz ses modelini de kullanır; ses modeli bulunamadı.")
    elif not vid_ckpt_p.exists():
        st.warning("Yüz modeli henüz oluşturulmadı. `python -m src.train_video_and_fusion` veya `python -m src.install_face` çalıştırın.")
    else:
        mm_mode = st.radio(
            "Çok kipli test senaryosu seçin:",
            [
                "✅ Senaryo 1: Tutarlı Adli Video Delili (Gerçek Ses + Gerçek Yüz İfadesi)",
                "⚠️ Senaryo 2: Montaj Simülasyonu – Sakin Yüz Videosu + Aynı Kişinin Öfkeli/Korkmuş Sesi",
                "⚠️ Senaryo 3: Montaj Simülasyonu – Öfkeli/Korkmuş Yüz Videosu + Aynı Kişinin Sakin Sesi",
                "📹 Kendi .mp4 Video Dosyanı Yükle ve İncele",
            ],
        )
        aud_p, vid_p, desc_txt, mm_original = None, None, "", None
        if mm_mode.startswith("📹"):
            up_mp4 = st.file_uploader("Analiz edilecek .mp4 video delilini yükleyin:", type=["mp4", "mov", "mkv", "webm"], key="mm_up")
            if up_mp4:
                vb = up_mp4.getvalue()
                vp_tmp = evidence_dir / f"mm_{hashlib.sha256(vb).hexdigest()[:12]}_{Path(up_mp4.name).name}"
                vp_tmp.write_bytes(vb)
                mm_original = {**describe_file(vp_tmp), "file_name": Path(up_mp4.name).name}
                ap_tmp = convert_to_forensic_wav(vp_tmp, vp_tmp.with_suffix(".wav"))
                aud_p, vid_p = ap_tmp, vp_tmp
                desc_txt = f"Yüklenen Video Delili: `{up_mp4.name}`"
        elif vid_cache_p.exists():
            with np.load(vid_cache_p) as vd:
                te_idx = np.where(vd["split"] == "test")[0]
                te_actors = sorted(set(int(a) for a in vd["actor"][te_idx]))
                sel_act = st.selectbox("Test kümesinden aktör seçin:", te_actors, index=0)
                act_idx = [i for i in te_idx if int(vd["actor"][i]) == sel_act]
                calm_cands = [i for i in act_idx if int(vd["threat"][i]) == 0]
                crit_cands = [i for i in act_idx if int(vd["threat"][i]) == 2]
                def _resolve_moved(raw_p) -> Path:
                    p = Path(str(raw_p))
                    if p.exists():
                        return p
                    s = str(p).replace("\\", "/")
                    if "/archive/" in s:
                        return C.ROOT / "archive" / s.split("/archive/", 1)[1]
                    return p

                if calm_cands and crit_cands:
                    i_calm, i_crit = calm_cands[0], crit_cands[0]
                    if mm_mode.startswith("✅"):
                        pick_kind = st.radio("Tutarlı örnek türü:", ["Kritik Tehdit (Öfke/Korku)", "Düşük Risk (Sakin/Nötr)"], horizontal=True)
                        i_sel = i_crit if pick_kind.startswith("Kritik") else i_calm
                        aud_p, vid_p = _resolve_moved(vd["audio_path"][i_sel]), _resolve_moved(vd["video_path"][i_sel])
                        desc_txt = f"Aktör {sel_act:02d} – Tutarlı Kayıt (`{vd['filename'][i_sel]}`)"
                    elif "Sakin Yüz" in mm_mode:
                        aud_p = _resolve_moved(vd["audio_path"][i_crit])
                        vid_p = _resolve_moved(vd["video_path"][i_calm])
                        desc_txt = f"Aktör {sel_act:02d} – Yüz Videosu: Sakin (`{vd['filename'][i_calm]}`) + Ses İzi: Kritik Stres (`{vd['filename'][i_crit]}`)"
                    else:
                        aud_p = _resolve_moved(vd["audio_path"][i_calm])
                        vid_p = _resolve_moved(vd["video_path"][i_crit])
                        desc_txt = f"Aktör {sel_act:02d} – Yüz Videosu: Kritik Korku/Öfke (`{vd['filename'][i_crit]}`) + Ses İzi: Sakin (`{vd['filename'][i_calm]}`)"

        if aud_p and vid_p and aud_p.exists() and vid_p.exists():
            from src.multimodal import analyze_multimodal_pair
            from src.video_model import EvidenceNotAnalyzable
            st.info(f"🔎 **İncelenen Çift:** {desc_txt}")
            mm_key = (str(aud_p), str(vid_p), case_id, examiner, MODEL_PATH.name, vid_ckpt_p.name)
            if st.button("▶️ Çok Kipli Analizi Başlat", key="mm_run"):
                with st.spinner("Ses ve görüntü birlikte inceleniyor..."):
                    if mm_original is not None:   # yalnızca kullanıcının yüklediği delil günlüğe yazılır
                        register_evidence(aud_p, case_id, examiner, original=mm_original,
                                          derivation="Çok kipli inceleme: FFmpeg ile ses izi çıkarıldı (16 kHz, mono, PCM16 WAV)")
                    try:
                        st.session_state["mm_result"] = analyze_multimodal_pair(
                            aud_p, vid_p, analyzer=get_analyzer(), separate_ravdess_wav=mm_original is None)
                        st.session_state["mm_key"] = mm_key
                    except EvidenceNotAnalyzable as exc:
                        st.session_state.pop("mm_key", None)
                        st.warning(f"⚠️ {exc}")
            mm_res = st.session_state.get("mm_result") if st.session_state.get("mm_key") == mm_key else None
        else:
            mm_res = None
        if mm_res is not None:
            fus, vsa_m = mm_res["fusion"], mm_res["vsa"]
            if not mm_res["face_checked"]:
                st.warning("Yüz bulucu bu kurulumda yok: görüntünün ortası incelendi. Aşağıdaki karelerde yüz ortada ve tam "
                           "görünmüyorsa görüntü, füzyon ve uyuşmazlık sonuçlarını kullanmayın.")

            lk = mm_res.get("link")
            if lk and "error" not in lk:
                if lk["linked"]:
                    st.success(f"🔗 **Ses-Yüz Bağı: ses bu yüzle uyumlu.** Bağ puanı {lk['score']:.2f} (eşik {lk['threshold']:.2f}), "
                               f"ölçülen kayma {lk['lag_sec']*1000:+.0f} ms.")
                else:
                    st.error(f"🔗 **Ses-Yüz Bağı zayıf: ses bu yüze veya bu ana ait olmayabilir** (dublaj, kayma, montaj). "
                             f"Bağ puanı {lk['score']:.2f} (eşik {lk['threshold']:.2f}), en iyi kayma {lk['lag_sec']*1000:+.0f} ms.")
                st.pyplot(plot_link_timeline(lk))
            elif lk:
                st.warning(f"🔗 Ses-Yüz Bağı ölçülemedi: {lk['error']}")

            uy = f"Uyuşmazlık puanı: **`%{fus['masking_score']*100:.1f}`** (uyarı eşiği %{fus['masking_threshold']*100:.0f})"
            if fus["masking_alert"]:
                st.warning(f"**{fus['masking_diagnosis']}**  |  {uy}")
            else:
                st.success(f"**{fus['masking_diagnosis']}**  |  {uy}")

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("🎙️ Ses Modeli Kararı", f"{fus['audio_emotion']} ({fus['audio_threat']})",
                      f"Ses Stresi: %{fus['audio_stress_prob']*100:.0f}")
            k2.metric("🎥 Yüz Modeli Kararı", f"{fus['video_emotion']} ({fus['video_threat']})",
                      f"Görsel Stres: %{fus['video_stress_prob']*100:.0f}")
            k3.metric("🧩 Ses + Yüz Birleşik Karar", f"{fus['fused_emotion']} ({fus['fused_threat']})",
                      f"Birleşik Güven: %{fus['fused_threat_conf']*100:.0f}")
            k4.metric("Ses Titreşimi (Deneysel)", fmt(vsa_m["vsa_polygraph_score"], ".1f", post=" / 100"),
                      f"Jitter: {fmt(vsa_m['jitter_pct'], '.2f', '%')} · Shimmer: {fmt(vsa_m['shimmer_pct'], '.1f', '%')}", delta_color="off")

            st.markdown("**🧠 Görüntü Mimarisi Zamansal Dikkat Ağırlıkları (`Temporal Attention` – İncelenen Kareler):**")
            fcols = st.columns(len(mm_res["frames_rgb"]))
            best_f = int(np.argmax(mm_res["frame_attention"]))
            for fi, (fcol, fr_img, att_w) in enumerate(zip(fcols, mm_res["frames_rgb"], mm_res["frame_attention"])):
                tag = f"🔥 Kare {fi+1} (%{att_w*100:.0f})" if fi == best_f else f"Kare {fi+1} (%{att_w*100:.0f})"
                fcol.image(fr_img, caption=tag, width="stretch")
            st.audio(aud_p.read_bytes())

with tab5:
    if result is None:
        st.info("Rapor için önce **Tehdit & Stres Analizi** sekmesinden analizi başlatın.")
    else:
        st.subheader("İndirilebilir Adli Bilişim Çıktıları")
        st.markdown("HTML raporu tarayıcıda açıp **`Ctrl + P` -> PDF Olarak Kaydet** seçeneğiyle doğrudan resmi A4 PDF tutanağına dönüştürebilirsiniz.")
        html_str = build_html_report(result, y)
        dc1, dc2, dc3 = st.columns(3)
        dc1.download_button("📄 Resmi HTML Adli Raporu İndir", html_str,
                            file_name=f"adli_rapor_{case_id}.html", mime="text/html", width="stretch")
        dc2.download_button("🧾 Zaman Çizelgesi (CSV) İndir", result["timeline"].to_csv(index=False),
                            file_name=f"timeline_{case_id}.csv", mime="text/csv", width="stretch")
        dc3.download_button("🔐 Gözetim Zinciri & Özet (JSON)",
                            json.dumps({"evidence": result["evidence"], "summary": result["summary"], "model": result["model"]},
                                       ensure_ascii=False, indent=2, default=str),
                            file_name=f"delil_{case_id}.json", mime="application/json", width="stretch")

with tab6:
    metrics_file = C.REPORTS_DIR / "metrics.json"
    if not metrics_file.exists():
        st.info("Henüz `reports/metrics.json` bulunamadı.")
    else:
        mdata = json.loads(metrics_file.read_text(encoding="utf-8"))
        sp_info = mdata.get("split", {})
        st.subheader(f"Test Veri Kümesi Başarım Özeti ({sp_info.get('n_test', '?')} Konuşma Örneği)")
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
            st.markdown("---")
            st.subheader("🌐 Dış Geçerlilik (Cross-Corpus Açık Veri & Gerçek YouTube Videoları)")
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

        mm_json = C.REPORTS_DIR / "multimodal_metrics.json"
        if mm_json.exists():
            st.markdown("---")
            st.subheader("🎭 Çok Kipli (Ses + Yüz) Birleşim ve Yüz-Ses Duygu Uyuşmazlığı Başarımı")
            mm_d = json.loads(mm_json.read_text(encoding="utf-8"))
            mk = mm_d.get("masking_and_polygraph_eval", {})
            mc_top = st.columns(4)
            mc_top[0].metric("Çok Kipli Tehdit Doğruluğu", f"%{mm_d['fusion_clean']['threat_acc']*100:.1f}")
            mc_top[1].metric("Çok Kipli Duygu Doğruluğu", f"%{mm_d['fusion_clean']['emotion_acc']*100:.1f}")
            mc_top[2].metric("Çok Kipli Stres Doğruluğu", f"%{mm_d['fusion_clean']['intensity_acc']*100:.1f}")
            mc_top[3].metric("Yapay Uyumsuzluk Testi ROC-AUC", f"{mk.get('masking_roc_auc', 0):.3f}")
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
