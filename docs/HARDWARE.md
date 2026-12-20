# Donanım

Bu dosya projede bilinen tüm donanım bilgisini toplar. Kaynaklar: firmware kodu (`firmware/GloveStream`),
`tools/flex_ohm.py` devre notları, kartın açılış çıktısı (`INFO`/`CHIP` satırları), eski eldiven fotoğrafları
(7 Aralık) ve ölçümler. **"Bilinmiyor" yazan yerler henüz belgelenmedi.**

## Kart

- Mikrodenetleyici: **ESP32-S3-MINI-1** modülü, özel siyah PCB üzerinde, USB-C. Windows'ta **COM6**.
  - Çip: ESP32-S3 (QFN56, rev v0.1), çift çekirdek + LP çekirdek, **240 MHz**, Wi-Fi + BT 5 (LE), 40 MHz kristal.
  - Flash: **8 MB** gömülü quad flash (GigaDevice, `c8/4017`, 3,3 V). PSRAM: **yok** (ESP32-S3FN8 profili;
    firmware'de PSRAM kapalı). SRAM: 512 KB dahili.
  - USB: yerel USB-Serial/JTAG (CDC). Kaynak: yükleme sırasında esptool çıktısı + eski oturum notu.
- ADC:
  - **0x48 = ADS1015 (12 bit)**: işaret, orta, yüzük, serçe.
  - **0x49 = ADS1115 (16 bit)**: başparmak.
  - Ölçümle doğrulandı (19 Aralık, ayrı bir çip testi): 0x48 dönüşüm süresi 8,3 ms @DR=000, alt 4 bit hep 0 → ADS1015; 0x49 123,8 ms, alt bitler dolu → ADS1115. 1 mV adım gürültüden (~2 mV) küçük, parmak farkları 100–260 mV: yeniden lehimlemeye gerek yok.
- IMU: **BNO055** (mavi breakout), adres **0x29** (firmware önce 0x28'i dener).
- I2C: SDA = **GPIO7**, SCL = **GPIO6**. Açılış testlerinde 100 kHz, akışta 400 kHz, zaman aşımı 50 ms.
- Eldiven kabloları kartın kenarındaki **6'lı dişi konnektöre** takılır: 5 parmak sinyali + 1 ortak 3V3.
- Besleme USB'den.
- Şema / PCB dosyaları: **bu repoda yok** (projede dosya olarak bulunamadı).

## Parmak devresi (her parmak aynı)

```
+3V3 ──[ R_flex (iplik sensör) ]──┬──[ R_alt: R9 / R11 / R13 / R15 / R17 ]── GND
                         (INx-1)  │
                                  └──[ R_seri: R8 / R10 / R12 / R14 / R16 ]──┬── ADC girişi (INx)  
                                                                             └──[ 1 µF ]── GND
```

- ADC'nin gördüğü gerilim: `V = Vcc · R_alt / (R_flex + R_alt)` → `R_flex = R_alt · (Vcc − V) / V`.
  R_seri ve 1 µF yalnızca RC filtre (gecikme/yumuşatma); DC değeri değiştirmez.
- Bükülünce iplik gerilir, R_flex artar, **gerilim düşer.**
- R_alt bir parmakta **214 Ω** ölçüldü (`tools/flex_ohm_config.json`, `rb`). Diğer parmakların R_alt'ı
  ayrı ayrı ölçülmedi; parça değerleri (R8–R17) bilinmiyor.
- Eski eldivende ADC'den hesaplanan direnç multimetreyle ölçülenden ~100–300 Ω fazla çıktı (yolda ek
  direnç: bağlantılar, ortak 3V3). Doğrulanmadı.

## Parmak → ADC girişi

| Parmak | Giriş | Çip | Çözünürlük | Okuma |
|---|---|---|---|---|
| Başparmak | B0 | 0x49 AIN0, ADS1115 | 125 µV (±4,096 V, v4) | sürekli mod, 860 SPS, her karede en yeni örnek |
| İşaret | A1 | 0x48 AIN1, ADS1015 | 1 mV (±2,048 V) | tek çekim, sırayla |
| Orta | A0 | 0x48 AIN0, ADS1015 | 1 mV | tek çekim, sırayla |
| Yüzük | A2 | 0x48 AIN2, ADS1015 | 1 mV | tek çekim, sırayla |
| Serçe | A3 | 0x48 AIN3, ADS1015 | 1 mV | tek çekim, sırayla |

Kodda `glove_io.DEFAULT_MAP = [4, 1, 0, 2, 3]`. 0x49'un B1–B3 girişleri okunmaz (boşta).
Yeni eldivende aynı eşleme kullanıldı ve test sonuçları parmaklarla tutarlıydı.

**Orta parmak: eldiven tarafında temas arızası** (20 Aralık takas testi: orta kablosu başparmak girişinde de aynı
sıçramaları verdi; kart sağlam). Şüpheliler: jumper kablosu ucu, jumper–kumaş bağlantısı, kumaş. Ayrıntı FINDINGS.md.
**Orta parmak sensörü güvenilir değil.** Tüm işaretlerde orta ve yüzük parmağı aynı şeyi yaptığı için
**orta değeri olarak orta + yüzük ortalaması kullanılır** (proje kararı). Ham orta kanalı kayda yine girer;
ortalama ham değerlerden hesaplanır.

## Kare içeriği

Kare başına 12 kanal: 5 flex + BNO055'ten 3× doğrusal ivme (`m/s²`, sensör ekseni) ve 4× birim kuaterniyon
(`w, x, y, z`).

## Firmware (GloveStream v4)

- ADC aralığı: **0x48 ±2,048 V** (ADS1015, 1 mV/adım), **0x49 ±4,096 V** (ADS1115, 125 µV/adım; v3'te
  ±2,048 V / 62,5 µV idi). `INFO` satırında `fsV` (0x48) ve `fsVB` (0x49). Tam skalaya ulaşınca `flags` bit5.
- Kare süresi **8 ms → 125 Hz**. 0x48'in 4 kanalı sırayla, kanal başına ~1350 µs dönüşüm beklemesi
  (ADS1015 için gereğinden uzun ama zararsız; hız 125 Hz kalır). Açılışta her ADC adresine yanıt vermeli; yanıt yoksa `flags` bit0/bit1.
- BNO055: Adafruit kütüphanesi, varsayılan füzyon modu, harici kristal açık. Her 10 ms'de bir küçük okuma:
  quaternion ve lineer ivme sırayla (her biri 50 Hz), kalibrasyon durumu saniyede bir.
- Filtre / normalizasyon yok: ham mikrovolt akar. Satır formatı ve flags: [AGENTS.md](../AGENTS.md).
- Karelerin çoğunda "geç başladı" (bit3) bayrağı set, ama kare kaybı yok; incelenmedi.

## Derleme ortamı

- Arduino IDE 2 içindeki arduino-cli:
  `%LOCALAPPDATA%\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe`
- FQBN: `esp32:esp32:esp32s3:CDCOnBoot=cdc,FlashSize=8M,PSRAM=disabled` (esp32 core 3.3.12)
- Kütüphaneler (`Documents\Arduino\libraries`): Adafruit BNO055 1.6.4, Adafruit BusIO 1.17.4,
  Adafruit Unified Sensor 1.1.15.
- Program 327 KB (%24), RAM 24 KB (%7).

## Ölçülen gerilim aralıkları

| | Açık el | Yumruk |
|---|---|---|
| Eski eldiven | ~0,85–1,3 V (başparmak ~1,25 V) | ~0,75–1,15 V |
| **Yeni eldiven** | 1,53–2,01 V | 1,39–1,86 V |

Yeni eldivende başparmak açık elde **2,014 V**'a çıktı; o zamanki ADC sınırı 2,048 V idi. Çözüm (v4):
başparmağın çipi (0x49) ±4,096 V'a alındı, adım 125 µV (gürültü ~2 mV, fark ~106 mV: yeterli). Diğer dört
parmak ~1,70 V'u geçmediği için ±2,048 V'ta kaldı. v4 eldivenle henüz denenmedi.

## Yeni eldiven (18 Aralık'tan itibaren kullanılan)

- Fiziksel yapı (kumaş, iplik sensörün dikiliş şekli, kablo bağlantıları, ortak 3V3 hattı): **bilinmiyor,
  belgelenmeli.**
- Elektriksel davranış: 5/5 parmak güvenilir, ayrıntı [FINDINGS.md](FINDINGS.md).

## Eski eldiven (artık kullanılmıyor, fotoğraflardan)

- Örme pamuk eldiven. Her parmağın sırtında, boğumdan parmak ucuna uzanan **U şeklinde iletken iplik**.
- Ortak 3V3: boğumların üstünden geçen **beyaz örgülü kablo**, her U'nun bir ucuna dikişle bağlı; gri kablo
  bu hattı karttan besliyordu.
- Her U'nun diğer ucu kabloyla karta gidiyordu: başparmak kahverengi/mor (mavi sıkma uçla), işaret sarı,
  orta yeşil, yüzük beyaz (çıplak sıkma uç), serçe siyah. Bağlantılar boğum hizasındaydı.
- Sorunları: kumaş gerildikten sonra geri toplanmıyordu, parmak üzerinde kayıyordu, serçede aralıklı kısa
  devre vardı. Ayrıntı FINDINGS.md'de.

## Eski / kullanılmayan

- `bitirme/GloveScope`: farklı bir eski firmware (`G,...` satır formatı, 50/100/200 Hz) ve görselleştirici.
  Repoya alınmadı.
- Eski oturum notundaki ilk firmware: Adafruit ADS1X15 kütüphanesi, `GAIN_ONE` (±4,096 V); kare başına
  12 kanal ve flex değerleri kartta [0, 1]'e kalibre ediliyordu. Şimdiki GloveStream v4 ham mikrovolt
  gönderir.
