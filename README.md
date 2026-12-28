# Adli Ses Delillerinde Derin Öğrenme Tabanlı Tehdit ve Stres Analizi

**YZM365 – Adli Bilişim | 2026-2027 Güz | Zeynep TUNCER (231118002)**

Ses delillerinde **duygu / tehdit seviyesi** (Senaryo A – acil çağrı) ve **stres yoğunluğu** (Senaryo B – ifade/sorgu)
tahmini yapar, sonucu **SHA-256 delil doğrulaması** ve **zaman damgalı adli rapor** ile sunar. Üç ayrı model vardır:

1. **Ses modeli:** Panelde **WavLM-base-plus** (hazır, ağırlıkları sabit) + RAVDESS ile eğitilen 5 küçük sınıflandırıcının
   ortalaması kullanılır. Baştan sona bu projede eğitilen **ilk ses modeli** (ECAPA-TDNN benzeri ağ + prosodik MLP) karşılaştırma için
   korunur; WavLM dosyaları yoksa ve panelde dosya yükleme açılırsa o kullanılır. WavLM, RAVDESS'in yeni kişilerinde daha doğru,
   farklı mikrofonla kaydedilmiş seslerde ise daha zayıftır.
2. **Yüz ifadesi modeli:** EfficientNet-B2 (hazır, ağırlıkları sabit) + RAVDESS ile eğitilen 5 BiGRU'nun ortalaması; ses modeliyle
   birleştirilir. Hazır kısım EmotiEffLib'in `enet_b2_8.onnx` dosyasıdır (github.com/sb-ai-lab/EmotiEffLib, Apache-2.0); yazarları
   onu VGGFace2 ve **AffectNet** ile eğitmiştir. Bu projede AffectNet verisi indirilmedi ve kullanılmadı, yalnızca hazır ağırlıklar kullanıldı.
   İlk yüz modeli (MobileNetV3-Small + BiGRU) `models/best_video_model.pt` olarak durur; `models/face_emotion.pt` kaldırılırsa panel ona döner.
3. **Ses-Yüz Bağ Modeli:** Ağız bölgesinin hareketi ile sesin aynı ana ait olup olmadığını ölçer (dublaj, kayma, montaj).
   Duygu etiketi kullanmaz.

## Mimari ve Öne Çıkanlar
- **Hibrit Giriş:** 3-kanallı dinamik spektrogram (`Log-Mel + Δ + Δ²`) + `105` boyutlu prosodik/spektral efor vektörü (normalize öncesi ham ses yüksekliği dinamikleri, `300–3300 Hz` telefon bandı spektral eğimi, Pitch $F_0$, ZCR, MFCC ve $\Delta$-MFCC).
- **Omurga:** Çok ölçekli genişletilmiş `SERes1DBlock` katmanları, çok katmanlı özellik birleştirme (`MFA`) ve **Attentive Statistics Pooling (`ASP`)**.
- **Adli Koşul Simülasyonu:** Her ses kaydı `clean` (temiz), `noisy` (SNR 5–20 dB ortam gürültüsü) ve `phone` (`300–3400 Hz`, 8 kHz, $\mu$-law telefon hattı) koşullarında değerlendirilir.
- **Konuşmacıdan Bağımsız Bölme:** Varsayılan `actor` modunda 21-24 numaralı aktörler yalnızca testte, 19-20 yalnızca doğrulamada kullanılır; şarkı kayıtları da yalnızca eğitim aktörlerinden alınır. `--split-mode stratified` kayıt bazlı böler: aynı aktörler eğitimde de bulunduğu için sonuçları yeni kişilere **genellenemez**.
- **Delil Kimliği ve Gözetim Zinciri:** SHA-256, dönüştürmeden önce yüklenen orijinal dosyadan alınır; türetilen WAV ayrıca kaydedilir. Günlükteki her kayıt bir öncekinin özetini taşır, araya ekleme ve değiştirme fark edilir. Sondan silme, ancak rapordaki zincir özetiyle karşılaştırılarak anlaşılır.

## Paneldeki Test Videoları
Panel yalnızca test kümesini gösterir: eğitimde hiç kullanılmayan 21–24 numaralı aktörlerin 240 videosu. Seçilen videolar
kendiliğinden analiz edilir; gerçek etiket ile tahmin yan yana gösterilir. Model seçimi sorulmaz: test kümesinde en başarılı
birleşim olan **WavLM + EfficientNet-B2** kullanılır (WavLM dosyaları yoksa ilk ses modeli).
Eğitilen sınıflandırıcılar (`models/wavlm_heads.pt`) depodadır; hazır WavLM temeli büyük olduğu için depoda yoktur, huggingface.co/microsoft/wavlm-base-plus
adresinden `models/wavlm-base-plus/` altına indirilmelidir. 240 videonun panel akışıyla ölçümü:
`python -m src.eval_test_videos`. Dosya yükleme, hazır ses ve YouTube seçenekleri kapalıdır; `src/config.py` içinde
`PANEL_ALL_SOURCES = True` yapılınca (veya `archive/` yoksa) görünür ve bu kaynaklarda ilk ses modeli kullanılır.

## Test Sonuçları
Bütün sonuçlar konuşmacıdan bağımsızdır: test edilen kişiler eğitimde hiç bulunmaz.

### 24 aktörle çapraz ölçüm (her aktör, onu görmemiş bir modelle test edildi; 6 grup ortalaması ± sapma)
| Model | Tehdit (3 sınıf) | Duygu (8 sınıf) | Stres F1 | Alarm yakalama / yanlış alarm |
| :--- | :---: | :---: | :---: | :---: |
| İlk ses modeli (tek model) | %70.2 ± 4.0 | %57.9 ± 6.0 | %75.9 ± 4.1 | %62.0 / %16.0 |
| **WavLM, 5 model ortalaması** | **%81.7 ± 4.4** | **%74.5 ± 6.9** | **%78.8 ± 4.4** | **%75.7 / %12.3** |
| İlk yüz modeli (MobileNetV3), 5 model | %64.3 ± 4.2 | %48.0 ± 5.1 | %67.1 ± 5.6 | – |
| **Yeni yüz modeli (EfficientNet-B2), 5 model** | **%80.8 ± 4.7** | **%72.9 ± 4.9** | **%68.1 ± 6.4** | – |
| İlk ses + ilk yüz (temiz ses) | %76.3 ± 4.2 | %64.1 ± 7.2 | %76.6 ± 6.4 | – |
| İlk ses + yeni yüz (temiz ses) | %83.5 ± 3.0 | %76.9 ± 3.9 | %76.7 ± 7.6 | – |
| WavLM + ilk yüz (temiz ses) | %84.9 ± 3.8 | %78.4 ± 6.3 | %79.5 ± 4.9 | – |
| **WavLM + yeni yüz (temiz ses, paneldeki)** | **%88.5 ± 4.1** | **%84.0 ± 4.3** | **%78.5 ± 6.3** | – |

Yeni yüz modeli tehdit ve duyguda açıkça daha iyidir; stres F1 farkı sapmanın çok altındadır, yani streste iyileşme yoktur.
Yüz modelleri yalnızca RAVDESS'in stüdyo videolarında ölçüldü, farklı bir video kümesinde denenmedi.

Çapraz ölçümde birleştirme ağırlığı ve alarm eşikleri her grubun kendi doğrulama aktörlerinde seçildi
(`python -m src.cross_validate`, `python -m src.train_wavlm`, birleşimler: `python -m src.eval_wavlm_face`).

### Kurulu modeller, asıl bölme (eğitim 1-18, doğrulama 19-20, test 21-24; n=720)
| Test koşulu | İlk model: Duygu | Tehdit | Stres F1 | WavLM: Duygu | Tehdit | Stres F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Genel** | **%57.5** | **%71.8** | **%75.9** | %75.4 | %85.1 | %74.5 |
| Temiz | %54.6 | %70.0 | %76.2 | %73.3 | %85.0 | %75.8 |
| Gürültülü | %57.1 | %71.7 | %74.8 | %78.8 | %86.7 | %71.9 |
| Telefon hattı | %60.8 | %73.8 | %76.6 | %74.2 | %83.8 | %75.8 |

**Paneldeki birleşim (WavLM + EfficientNet-B2), panelin kendi akışıyla 240 test videosu** (`reports/test_videos_metrics.json`):

| | Duygu | Duygu F1 | Tehdit | Tehdit F1 | Stres | Stres F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Yalnız ses | %78.8 | %77.8 | %85.4 | %85.6 | %74.6 | %74.4 |
| Yalnız yüz | %74.2 | %73.5 | %79.6 | %79.5 | %64.2 | %63.1 |
| **Ses + yüz** | **%86.7** | **%87.2** | **%88.3** | **%88.4** | **%74.6** | **%74.2** |

Yüz ve ses + yüz, ilk ses modeliyle (temiz ses, n=240):

| | Duygu | Tehdit | Stres F1 |
| :--- | :---: | :---: | :---: |
| Yalnız ilk yüz modeli | %48.3 | %71.2 | %60.0 |
| **Yalnız yeni yüz modeli** | **%74.2** | **%79.6** | **%63.1** |
| İlk ses + ilk yüz | %61.3 | %77.5 | %77.8 |
| **İlk ses + yeni yüz** | **%78.8** | **%82.5** | **%74.2** |

Bu 4 aktörde stres F1 düştü; 24 aktörlü ölçümde ise ilk ve yeni yüz modeli streste aynı düzeydedir (%76.6 ve %76.7).
Doğrulamada seçilen ses ağırlığı iki ses modelinde de 0.5'tir; uyuşmazlık eşiği ilk ses modeli için 0.466, WavLM için 0.490.

Her ölçü (tehdit, duygu, stres) için modeli doğrulama aktörlerine göre ayrı ayrı seçmek de denendi (WavLM hariç):
tehdit %82.9, duygu %78.3, stres F1 %77.7. Tek birleşime (%83.5, %76.9, %76.7) göre farklar sapmanın altında kaldığı için kullanılmadı.

### Uzun kayıtlar ve alarm (ilk model)
Panel uzun kayıtları 3 sn'lik, 1 sn kayan pencerelerle inceler. Her pencerenin kararı, **aynı konuşma bölümündeki
(sessizlikle ayrılan parça) en fazla ±2 komşu pencerenin olasılık ortalamasıyla** verilir. Ortalama ±2 pencereyle
sınırlı olduğu için kayıt tek bölüm görünse bile kısa bir öfke anı silinmez. Ölçüm için her aktörün 60 cümlesi
karıştırılıp 7'şerli, aralarında 0.3-1.0 sn sessizlik olan uzun kayıtlara birleştirildi (temiz, gürültülü, telefon).

| Uzun kayıt, test aktörleri | Pencere pencere (eski) | Bölüm ortalaması ±2 |
| :--- | :---: | :---: |
| Tehdit doğruluğu, temiz | %59.7 | **%66.5** |
| Tehdit doğruluğu, telefon | %65.5 | **%73.9** |
| Duygu doğruluğu, temiz | %45.4 | **%54.8** |

Alarm eşikleri doğrulama aktörlerinde (19-20), **hem tek cümlelik kayıtlarda hem uzun kayıtlarda** yanlış alarm en
fazla %10 olacak biçimde seçilir (kritik tehdit 0.42, stres 0.94). Eski eşikler (0.32 / 0.94) yalnızca tek cümlelik
kayıtlarda seçilmişti ve uzun kayıtlarda temiz seste %35 yanlış alarm veriyordu. Yalnızca uzun kayıtlara göre seçilen
eşik ise (0.66 / 0.74) CREMA-D'de yanlış alarmı %40'a çıkardığı için kullanılmadı.

| Alarm, test aktörleri | Yakalama | Yanlış alarm |
| :--- | :---: | :---: |
| Uzun kayıt (temiz / gürültülü / telefon) | %47.9 (%52.4 / %45.0 / %46.2) | %12.6 (%19.9 / %10.9 / %6.9) |
| Tek cümlelik kayıt | %63.7 | %12.0 |

WavLM'in alarm eşikleri (0.48 / 0.92) yalnızca tek cümlelik kayıtlarda seçilmiştir; uzun kayıtlar için yeniden seçilmedi.

> **Önceki sürümle fark:** İlk sürümdeki %79.0 duygu / %84.4 tehdit (ses) değerleri, aynı aktörlerin hem eğitimde hem
> testte bulunduğu bölmeyle ölçülmüştü.

### Farklı veri kümesinde (CREMA-D, 64 kayıt, eğitimde ve eşik seçiminde kullanılmaz)
Not: Alarm eşiği kuralının iki seçeneği arasındaki karar, CREMA-D sonucu görüldükten sonra verildi; bu yüzden
CREMA-D alarm oranları tamamen bağımsız bir ölçüm sayılmamalıdır.

| Ses modeli | Tehdit doğruluğu | Tehdit F1 | Kritik tehdit ROC-AUC | Alarm yakalama | Yanlış alarm | Stres doğruluğu | Stres F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **İlk model** | **%48.4** | **%49.0** | **0.890** | **%66.7** | **%10.0** | **%87.5** | **%77.4** |
| WavLM | %43.8 | %41.8 | 0.717 | %58.3 | %35.0 | %51.8 | %44.9 |

**Önemli:** WavLM, RAVDESS'in yeni kişilerinde çok daha iyi; ama farklı mikrofon ve kişilerle kaydedilmiş CREMA-D'de
ilk modelden kötü. RAVDESS'in bütün kayıtları aynı stüdyoda alındığı için WavLM sınıflandırıcısı bu kayıt koşuluna
uyum sağlamış olabilir. YouTube'daki sakin BBC röportajında alarm oranı ilk modelde %4.8 (eski eşik ve pencere
pencere kararla %40.5), WavLM'de %83'tür; sesli kitap kontrolünde ilk modelde %0.
Panel yalnızca RAVDESS test videolarını gösterdiği için WavLM kullanır; dosya yükleme açılırsa daha dengeli olan ilk modele döner. WavLM'in raporları `reports/wavlm/` altındadır.

### Denenip kullanılmayan iyileştirmeler
| Yöntem | 24 aktör, tehdit | CREMA-D, tehdit | Neden kullanılmadı |
| :--- | :---: | :---: | :--- |
| WavLM + kişi bazında normalleştirme | %87.5 | %56.3 | Kaydın tamamı tek tehdit düzeyindeyse (ör. baştan sona panik) tehdit %63.9'a düşüyor |
| WavLM + sakin referans kaydıyla normalleştirme | %81.7 | %29.2* | CREMA-D'de ilk modelden (%47.9*) çok kötü |
| İlk model + WavLM birleşimi (ağırlık doğrulamada) | %81.9 | %46.9 | Doğrulama hep WavLM'e yüksek ağırlık verdi; CREMA-D'de ilk modelden kötü |

\* Nötr kayıtlar referans olduğu için ölçüme girmeyen 48 kayıt. WavLM'in CREMA-D'deki sorunu prosodik öznitelikten değil,
WavLM'in kendi sayılarından geliyor: prosodik bilgi çıkarılınca kritik tehdit AUC 0.39'a düşüyor.

### Yüz-ses duygu uyuşmazlığı
Uyuşmazlık, yüzden ve sesten okunan duyguların birbirini tutmadığını gösterir. **Yalan veya gizleme tespiti değildir.**
Test çiftleri aynı aktörün farklı kayıtlarından yapay olarak birleştirildi: ROC-AUC 0.919; doğrulamada seçilen 0.466
eşiğinde yakalama %76.6, yanlış alarm %10.4 (ilk yüz modeliyle: 0.878, %67.2, %13.8). Paneldeki WavLM birleşiminde
ROC-AUC 0.953; 0.490 eşiğinde yakalama %85.2, yanlış alarm %5.8.

### Ses-Yüz Bağ Modeli (24 aktör, 6 grup ortalaması)
| Durum | Temiz | Telefon | Gürültülü |
| :--- | :---: | :---: | :---: |
| Başka cümlenin sesi takılmış: yakalama | %97.4 | %98.0 | %99.4 |
| Aynı cümlenin başka çekimi takılmış: yakalama | %81.3 | %84.2 | %90.1 |
| Ses 0.1 sn kaydırılmış: yakalama | %84.6 | %87.8 | %95.3 |
| Ses 0.2 sn ve fazlası kaydırılmış: yakalama | %100 | %100 | %100 |
| **Gerçek kayıtta yanlış alarm** | **%1.3** | **%4.2** | **%13.6** |

Panel kaydın gürültülü olup olmadığını bilmediği için tek eşik, doğrulamada her ses koşulunda ayrı ayrı yanlış alarm en fazla %10
olacak biçimde seçilir. Gürültülü seste yanlış alarm yine de bu sınırın üstündedir.

### Sınırlar
- **Konuşma denetimi** kural tabanlıdır: ton, uğultu, siren ve gürültüyü eler; müzik, şarkı veya kesikli tonları (ör. tuş
  sesi) eleyemeyebilir. Test aktörlerinde gürültülü kayıttaki konuşma pencerelerinin %3.1'i, telefonda %0.2'si yanlışlıkla elenir.
- **Kayıt seviyesi:** Model ses yüksekliğini kullandığı için sonuç mikrofon kazancından etkilenebilir. Kayıt 6 dB kısılınca veya
  yükselince alarm kararı değişen pencere "belirsiz" işaretlenir. Seviyeyi hiç görmeyen bir model de eğitildi; testte duygu %52.1,
  tehdit %66.2 verdiği için kullanılmadı.
- **Belirsiz sonuç:** En olası tehdit sınıfının olasılığı %50'nin altındaysa pencere yine "belirsiz" işaretlenir.
- **Ses titreşimi (jitter/shimmer)** yalan veya stres kanıtı değildir. Yeterli sesli bölge yoksa "Ölçülemedi" yazılır. Test kayıtlarında
  ortalama gösterge düşük riskte 58.33, kritik riskte 63.37; jitter ise 1.64 ve 1.64.
- **Yüz bulucu:** Görüntü modeli OpenCV 4'ün bulduğu yüz kutusuyla eğitildi. OpenCV 5 bu yüz bulucuyu içermez; `requirements.txt`
  bu yüzden 4.14 sürümüne sabitlidir, yükseltmeyin. Model yalnızca önden çekilmiş, düz fonlu stüdyo videolarında ölçüldü. Yüz kutusu bir kez bulunur ve
  bütün karelerde aynı yer kesilir; yan dönmüş, hareketli veya kalabalık sahnelerde sonuç güvenilir sayılmamalıdır.
- **Hız:** 30 sn'lik kayıt bu bilgisayarda ilk modelle 1.1-2.1 sn'de, WavLM ile 8.5-12.1 sn'de analiz edildi (hedef 3 sn; model yükleme hariç).
- **Konuşma bulunamazsa** (veya yüz bulunamazsa) çok kipli analiz tahmin üretmez.

## Klasör Yapısı
```
adli-ses-analizi/
├── app.py                 # Streamlit adli inceleme paneli
├── requirements.txt
├── archive/               # RAVDESS konuşma (1440) + şarkı (1012) .wav kayıtları
├── data/
│   ├── processed/         # hazırlanmış Mel + prosodik öznitelikler (otomatik)
│   ├── external/          # CREMA-D ve YouTube kayıtları (yalnızca ölçüm)
│   └── demo/              # birleştirilmiş ifade/çağrı simülasyonları (otomatik)
├── models/                # eğitilmiş model (best_model.pt)
├── reports/               # metrikler, karmaşıklık matrisleri, gözetim zinciri günlüğü
├── src/
│   ├── config.py          # tüm parametreler ve etiket eşlemeleri
│   ├── labels.py          # RAVDESS dosya adı -> duygu / yoğunluk / tehdit / cinsiyet
│   ├── evidence.py        # MD5/SHA-256, üst veri, gözetim zinciri (JSONL)
│   ├── augment.py         # gürültü + telefon hattı simülasyonu
│   ├── features.py        # log-Mel + 105 boyutlu prosodik/vokal efor çıkarımı
│   ├── prepare_data.py    # Hafta 1-3 (--split-mode actor | stratified)
│   ├── dataset.py, model.py, train.py   # Hafta 4-7
│   ├── calibrate_alarm.py # alarm eşiklerinin doğrulama kümesinde seçimi
│   ├── video_model.py, multimodal.py, train_video_and_fusion.py  # yüz modeli, ses+yüz birleşimi, uyuşmazlık
│   ├── wavlm_features.py, train_wavlm.py, install_wavlm.py  # WavLM ses modeli
│   ├── install_face.py    # yeni yüz modelinin (EfficientNet-B2 + BiGRU) eğitimi ve kurulumu
│   ├── av_link.py, train_av_link.py, cross_validate.py     # Ses-Yüz Bağ Modeli, 24 aktörle çapraz ölçüm
│   ├── test_videos.py, eval_test_videos.py, eval_wavlm_face.py  # paneldeki test videoları ve ölçümleri
│   ├── polygraph.py       # ses titreşimi ölçümleri (deneysel)
│   ├── external_media.py, fetch_external_samples.py, external_eval.py  # dış kayıtlar ve dış ölçüm
│   ├── analyze.py, report.py, make_demo.py  # Hafta 8-10
└── tests/                 # birim testleri ve panel testi
```

## Kurulum
Python 3.13 ile denendi. RAVDESS kayıtları `archive/` altında bulunmalıdır: ses için `Audio_Speech_Actors_01-24/`,
görüntü için `Video_Speech_Actor_01/` … `Video_Speech_Actor_24/`.
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Çalıştırma Sırası
```powershell
python -m src.prepare_data --workers 4     # etiketleme + gürültü/telefon + hibrit öznitelik
python -m src.train --epochs 35            # ilk ses modeli
python -m src.train_video_and_fusion       # ilk yüz modeli
python -m src.install_face                 # yeni yüz modeli (models/emotieff/enet_b2_8.onnx gerekir)
python -m src.train_wavlm --extract        # WavLM öznitelikleri (models/wavlm-base-plus gerekir)
python -m src.install_wavlm                # paneldeki WavLM ses modeli (raporlar: reports/wavlm/)
python -m src.train_av_link --prepare      # Ses-Yüz Bağ Modeli: 24 aktörle ölçüm ve models/av_link.pt
python -m src.eval_wavlm_face              # paneldeki birleşimin 24 aktörlü ölçümü
python -m src.eval_test_videos             # 240 test videosu, panel akışıyla
python -m src.external_eval                # dış ölçüm (kayıtlar: python -m src.fetch_external_samples)
python -m src.make_demo --actor 22 --phone # yaklaşık 30 sn'lik çağrı simülasyonu
python -m src.analyze data/demo/demo_ifade_actor22_phone.wav --case DOSYA-2026-001
streamlit run app.py                       # web paneli (yalnızca bu bilgisayardan açılır)
pytest -q -p no:cacheprovider              # testler
```
Yalnızca alarm eşiğini yeniden seçmek için: `python -m src.calibrate_alarm` (ardından dış ölçümü yineleyin).
Panel delil kopyalarını oturuma özel geçici klasörde tutar; oturum kapanınca siler, zorla kapatılırsa 24 saat sonra temizler.
