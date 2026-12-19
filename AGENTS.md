# AGENTS.md — T-Edge sensörlü eldiven

İşaret dili (ASL) için sensörlü eldiven, bitirme projesi. Parmak bükülmesi (5 iletken iplik sensör) ve el
yönelimi (BNO055) ölçülüp USB üzerinden PC'ye akıtılıyor. Sensör değerlendirme aşaması bitti; **şimdi
uygulama aşaması: veri toplama ve model eğitimi.** Ayrıntılı bulgular: [docs/FINDINGS.md](docs/FINDINGS.md).

## Çalışma kuralları

- Kullanıcıyla **Türkçe** konuş. Donanım terimlerini sade anlat.
- Kullanıcıya "şunu yap" diye talimat listesi verme: **iş bir araçla çözülebiliyorsa aracı/scripti kur ve
  çalıştır.** Kullanıcının elle yapması gereken tek şey eldiveni takmak ve hareket etmek olmalı.
- Kullanıcıya dönük arayüz metinleri Türkçe ve tek, net komut olsun (örnek: flex_diag'ın butonla aç-kapa
  modu: "Elini AÇ" → "Açtım" butonu → 3 s kayıt → "Elini KAPAT").
- **Görselleştirmenin amacı sensörün gerçekte ne ölçtüğünü görmek.** Ekrana ham davranışı gizleyen düzeltme
  (eşikleme, "kesin aç/kapa", kendi kendine kayan kalibrasyon) koyma. Kullanıcı açıkça isterse yalnızca
  gösterim olarak ekle ve kayda giden veriye karışmasın. (İstisna: "orta = orta + yüzük ortalaması"
  artık proje kararı, bkz. Donanım; yine de ham kanallar kayda olduğu gibi girer.)
- **Model ham voltajla (ya da kırpılmamış u ile) eğitilir**, ekrandaki 0–1 gösterim değerleriyle değil.
- `data/diagnostics/` içindeki kayıtlar ham ölçümdür: değiştirme, üzerine yazma. Yeni ölçüm yeni dosya olur.
- COM6'yı aynı anda tek program tutabilir (flex_diag / noise_probe / glove_recorder / hand_twin / Serial
  Monitor). Port meşgulse kullanıcıya söyle, **process öldürme** (kendi başlattığın hariç).
- Kod değişikliğinden sonra eldivensiz doğrula: Python için `py_compile` ve `--analyze` ile kayıtlı veriyi
  yeniden analiz et; hand_twin için script sözdizimi + tarayıcıda "Demo (eldivensiz)". Eldivenle
  denenmediyse bunu açıkça söyle.

## Donanım

Tam ayrıntı (devre, direnç numaraları, ADC okuma düzeni, derleme ortamı, eldivenlerin yapısı ve bilinmeyenler):
[docs/HARDWARE.md](docs/HARDWARE.md). Özet:

- Kart: ESP32-S3-MINI-1 (240 MHz, 8 MB flash, PSRAM yok, 512 KB SRAM, Arduino core `3.3.12`).
  ADC: **0x48 = ADS1015 (12 bit, 1 mV/adım)**: işaret, orta, yüzük, serçe; **0x49 = ADS1115 (16 bit,
  62,5 µV/adım)**: başparmak. Ölçümle doğrulandı (19 Aralık, ayrı bir çip testi): 0x48 dönüşüm süresi 8,3 ms @DR=000, alt 4 bit hep 0 → ADS1015; 0x49 123,8 ms, alt bitler dolu → ADS1115. 1 mV adım gürültüden (~2 mV) küçük, parmak farkları 100–260 mV: yeniden lehimlemeye gerek yok.
  BNO055 @0x29. I2C SDA=7, SCL=6 (`Wire.begin(7, 6)`). USB-C → **COM6**.
- Kare başına 12 kanal: 5 flex + BNO055'ten 3× doğrusal ivme (`m/s²`, sensör ekseni) ve 4× birim
  kuaterniyon (`w, x, y, z`).
- **Orta parmak sensörü güvenilir değil.** Tüm işaretlerde orta ve yüzük parmağı aynı şeyi yaptığı için
  **orta değeri olarak orta + yüzük ortalaması kullanılır** (proje kararı). Ham orta kanalı kayda yine
  girer; ortalama ham değerlerden hesaplanır.
- Parmak başına devre: `3V3 ── iplik sensör ──┬── R_alt ── GND`, düğüm → ADC girişi. Bükülünce iplik
  gerilir, direnç artar, **gerilim düşer**.
- Parmak → ADC girişi: başparmak **B0** (0x49 AIN0), işaret **A1**, orta **A0**, yüzük **A2**, serçe **A3**
  (0x48). Kodda `glove_io.DEFAULT_MAP = [4, 1, 0, 2, 3]`; araçlarda `--map B0,A1,A0,A2,A3` ile değişir.
- ADC aralığı ±2,048 V. **Yeni eldivende başparmak açık elde 2,01 V'a çıkıyor (sınıra 34 mV).** Doyum riski:
  çözüm başparmağın alt direncini küçültmek ya da firmware'de ±4,096 V'a geçmek.
- Mevcut eldiven: 18 Aralık'ta takılan yeni eldiven (5/5 parmak güvenilir). Eski eldivenin kumaşı gerilip
  geri toplanmadığı için kullanılmıyor; ayrıntı FINDINGS.md'de.

## Repo düzeni

```
firmware/GloveStream/GloveStream.ino   ESP32 firmware (v3): ham akış, filtre yok
firmware/flash.bat, flash_and_check.ps1 derle + yükle + kartın ilk 8 s çıktısını flash_log.txt'ye yaz
tools/glove_io.py        ortak seri bağlantı (Win32, pyserial gerekmez), satır ayrıştırma, parmak eşlemesi
tools/flex_diag.py       canlı grafik + sensör testleri; "Open/Fist by button (no timer)" = butonla aç-kapa
tools/noise_probe.py     gürültü + yumruk stres testi (terminalden yönlendirmeli), --analyze ile yeniden analiz
tools/glove_recorder.py  canlı görüntü, açık/yumruk kalibrasyonu, işaret kaydı (model verisi buradan)
tools/flex_ohm.py        parmak direncini (Ω) canlı gösterir
tools/report_data.py     data/diagnostics'ten rapor JSON'larını üretir (data/report/, git'e girmez)
tools/analyze_twin_diag.py  hand_twin "Teşhis kaydı" dosyasını değerlendirir
web/hand_twin.html       3D dijital ikiz (Web Serial: Chrome/Edge), 3 turlu kalibrasyon
data/diagnostics/        ham test kayıtları (bkz. FINDINGS.md "Veri")
docs/FINDINGS.md         değerlendirme bulguları ve raporlar
docs/HARDWARE.md         donanım: kart, devre, eşleme, firmware ayrıntıları, eldivenler
```

## Komutlar (Windows, PowerShell; Python 3.15, numpy ve pyserial yok)

```powershell
# firmware derle + yükle (COM6). arduino-cli PATH'te değil, script kendisi bulur.
firmware\flash.bat
# elle: & "$env:LOCALAPPDATA\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe" compile --fqbn esp32:esp32:esp32s3:CDCOnBoot=cdc,FlashSize=8M,PSRAM=disabled firmware\GloveStream
#       Kütüphaneler: Adafruit BNO055, Adafruit BusIO, Adafruit Unified Sensor (Documents\Arduino\libraries).

python tools\flex_diag.py --port COM6                 # canlı grafik + testler; kayıt: data\diagnostics\<zaman>\
python tools\flex_diag.py --analyze data\diagnostics\20261218_154407\raw.csv
python tools\noise_probe.py --port COM6               # stres testi; kayıt: data\diagnostics\noise_<zaman>.csv
python tools\noise_probe.py --analyze data\diagnostics\noise_20261207_155941.csv
python tools\glove_recorder.py --port COM6            # işaret kaydı: data\recordings\
python tools\report_data.py                           # data\report\*.json
Start-Process msedge web\hand_twin.html               # dijital ikiz (Chrome/Edge)
```

## Firmware seri formatı (115200 baud, 125 Hz)

`D,seq,t_ms,a0,a1,a2,a3,b0,b1,b2,b3,ax,ay,az,qw,qx,qy,qz,SGAM,flags,busy_us`
— a*/b* mikrovolt (−999999 = okunmadı; B1..B3 hep −999999). flags: bit0/1 ADC yok, bit2 BNO yok, bit3 kare
geç başladı, bit4 okuma hatası, bit5 tam skala. `INFO`/`CHIP` satırları; `i` komutu yeniden basar.
Not: karelerin büyük kısmında bit3 (geç) set ama kare kaybı yok; incelenmedi.

## Model verisi

glove_recorder CSV sütunları: `t_ms,f0..f4,adc0..adc4,v0..v4,ax,ay,az,qw,qx,qy,qz,sgam,faults`.
Modelin girdisi `v0..v4` (volt) ve IMU olmalı; `f0..f4` kalibrasyona bağlı gösterim değeridir.
Her takışta kalibrasyon yenilenir; parmak seviyeleri takıştan takışa kayabilir, model buna dayanıklı olmalı
(ör. oturum başına normalizasyon ya da birden çok takıştan veri).

## Açık konular

- Yeni eldivenin fiziksel yapısı (kumaş, sensör dikişi, bağlantılar) belgelenmedi; şema/PCB dosyaları repoda yok.
- Başparmak ADC sınırına yakın (yukarıda).
- Yüzüğün ayrım payı tam eşikte (%50); orta parmağın yumruk seviyesi tekrardan tekrara ~127 mV oynuyor.
- hand_twin'de "Uyarlamalı aralık" varsayılan kapalı (açılırsa uçlar yalnızca parmak sabitken kayar).
