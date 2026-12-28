"""Proje genelinde kullanılan sabitler ve yollar."""
from pathlib import Path

# --- Yollar -------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
_ARCHIVE = ROOT / "archive"
_ARCHIVE_SPEECH = _ARCHIVE / "Audio_Speech_Actors_01-24"
DATA_RAW = _ARCHIVE if _ARCHIVE.exists() else ROOT / "data" / "raw"
DATA_SPEECH = _ARCHIVE_SPEECH if _ARCHIVE_SPEECH.exists() else DATA_RAW
DATA_NOISE = ROOT / "data" / "noise"        # (opsiyonel) gerçek arka plan gürültüsü .wav dosyaları
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_DEMO = ROOT / "data" / "demo"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
CUSTODY_LOG = REPORTS_DIR / "custody_log.jsonl"

# --- Ses / öznitelik parametreleri -----------------------------------
SAMPLE_RATE = 16000      # telefon simülasyonu ve hız için 16 kHz
WINDOW_SEC = 3.0         # model girişi: 3 saniyelik pencere
HOP_SEC = 1.0            # zaman çizelgesi analizinde kayma adımı
SMOOTH_WINDOWS = 2       # aynı konuşma bölümündeki (sessizlikle ayrılan) ±2 komşu pencerenin olasılık ortalaması; 0: kapalı
SEGMENT_TOP_DB = 30      # konuşma bölümü: kaydın en yüksek seviyesinin bu kadar altı sessizlik sayılır
SEGMENT_MIN_GAP = 0.25   # bundan kısa sessizlik bölümü ayırmaz (sn)
N_FFT = 512
WIN_LENGTH = 400         # 25 ms
HOP_LENGTH = 160         # 10 ms  -> 3 sn = 301 çerçeve
N_MELS = 64
FMIN = 20
FMAX = 8000
PROSODIC_DIM = 105       # hibrit prosodik + spektral efor öznitelik boyutu
SILENCE_BELOW_PEAK_DB = 45.0   # kaydın en yüksek penceresinden bu kadar düşük pencereler "sessizlik" sayılır
SILENCE_FLOOR_DB = -80.0       # tümüyle boş kayıtlar için mutlak taban

# --- RAVDESS etiketleri ----------------------------------------------
# Dosya adı: Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor.wav
EMOTION_CODES = {
    1: "neutral", 2: "calm", 3: "happy", 4: "sad",
    5: "angry", 6: "fearful", 7: "disgust", 8: "surprised",
}
EMOTION_NAMES = [EMOTION_CODES[i] for i in range(1, 9)]   # model çıkış sırası
EMOTION_TR = {
    "neutral": "Nötr", "calm": "Sakin", "happy": "Mutlu", "sad": "Üzgün",
    "angry": "Öfkeli", "fearful": "Korkmuş", "disgust": "İğrenmiş", "surprised": "Şaşkın",
}

# Senaryo A: adli tehdit seviyeleri
THREAT_LEVELS = ["Düşük Risk", "Orta Risk", "Kritik Risk"]
EMOTION_TO_THREAT = {
    "neutral": 0, "calm": 0, "happy": 0,
    "sad": 1, "disgust": 1, "surprised": 1,
    "angry": 2, "fearful": 2,
}

# Senaryo B: stres / duygu yoğunluğu
INTENSITY_NAMES = ["Normal", "Güçlü (Yüksek Stres)"]
# Not: RAVDESS'te "neutral" duygusunun güçlü yoğunlukta kaydı yoktur.

# --- Konuşmacıdan bağımsız veri bölme (aktör bazlı) --------------------
# Aynı aktörün sesi hem eğitimde hem testte olmasın (veri sızıntısını önler).
VAL_ACTORS = [19, 20]
TEST_ACTORS = [21, 22, 23, 24]

# --- Adli koşul simülasyonu ---------------------------------------------
VARIANTS = ["clean", "noisy", "phone"]   # temiz / gürültülü / telefon hattı
NOISE_SNR_RANGE = (5.0, 20.0)           # dB
PHONE_BAND = (300.0, 3400.0)            # Hz

# --- Konuşma denetimi -------------------------------------------------------
# Test dışı aktörlerin birleştirilmiş kayıtlarında 3 sn'lik kayan pencerelerle seçildi. Test aktörlerinde konuşma
# içeren pencerelerin temizde %0'ı, telefonda %0.2'si, gürültüde %3.1'i yanlışlıkla elenir.
SPEECH_MIN_PERIODICITY_STD = 0.03   # sesli/sessiz ünsüz değişimi
SPEECH_MIN_SPECTRAL_CHANGE = 2.7    # spektral biçimin zaman içindeki değişimi (dB)
SPEECH_MIN_PITCH_SPREAD = 0.02      # perdenin ortancadan sapması (oktav); perde bulunamazsa 0 sayılır

# --- Alarm kuralı -------------------------------------------------------------
# Eğitilmiş eşikler modelin kayıt dosyasındadır (src/calibrate_alarm.py); bunlar yedek değerlerdir.
ALARM_CRITICAL_THRESHOLD = 0.45
ALARM_STRESS_THRESHOLD = 0.72
ALARM_MAX_FALSE_ALARM = 0.10   # eşik seçilirken doğrulama kümesinde izin verilen en yüksek yanlış alarm
LEVEL_CHECK_DB = 6.0           # kayıt bu kadar kısılınca/yükselince alarm kararı değişiyorsa sonuç "belirsiz"
UNCERTAIN_BELOW = 0.50         # en olası tehdit sınıfının olasılığı bunun altındaysa sonuç "belirsiz"

# --- Duygu maskeleme uyarısı ------------------------------------------------
# Eğitilmiş eşik görüntü modelinin kayıt dosyasındadır (doğrulama kümesinde seçilir);
# bu değer yalnızca orada eşik yoksa kullanılır.
MASKING_THRESHOLD = 0.42
MASKING_MAX_FALSE_ALARM = 0.10   # eşik seçilirken doğrulama kümesinde izin verilen en yüksek yanlış alarm

# --- Ses-yüz bağı --------------------------------------------------------------
WAVLM_HEADS_PATH = MODELS_DIR / "wavlm_heads.pt"   # varsa panelin ses modeli budur
FACE_ONNX_PATH = MODELS_DIR / "emotieff" / "enet_b2_8.onnx"   # yüz ifadesi için hazır eğitilmiş kare kodlayıcı
FACE_EMOTION_PATH = MODELS_DIR / "face_emotion.pt"           # onun üstünde eğitilen BiGRU'lar; varsa panelin yüz modeli budur
AV_LINK_PATH = MODELS_DIR / "av_link.pt"
LINK_MAX_FALSE_ALARM = 0.10      # gerçek kayıtlarda doğrulama kümesinde izin verilen en yüksek yanlış alarm

# --- Panel ------------------------------------------------------------------------
PANEL_ALL_SOURCES = False   # True: dosya yükleme, hazır ses kayıtları ve YouTube seçenekleri de görünür

SEED = 42
