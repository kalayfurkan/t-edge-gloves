# Sensör değerlendirmesi — bulgular (6–18 Aralık 2026)

## Özet

- **Ölçüm elektroniği sağlam.** Masada hareketsiz elde gürültü 1,7–2,8 mV std; parmaklar arası korelasyon
  düşük (besleme kaynaklı değil); 125 Hz'de kare kaybı yok, ADC okuma hatası yok.
- **Eski eldiven kullanılamaz durumdaydı:** 5 parmaktan sadece 2'si (yüzük, serçe) açık el ile yumruğu
  her tekrarda ayırt edebildi. Sebep kumaş: gerildikten sonra geri toplanmıyor ve parmak üzerinde kayıyor.
- **Yeni eldiven (18 Aralık): 5/5 parmak güvenilir.** Aynı kart, aynı test, aynı analizle; 15 tekrarın
  hiçbirinde, hiçbir parmakta açık–yumruk farkı 30 mV'un altına inmedi.
- Dikkat: yeni eldivende başparmak ADC sınırına yakın (2,01 V / 2,048 V), yüzük eşikte (%50 ayrım payı),
  orta parmağın yumruk seviyesi tekrardan tekrara 127 mV oynuyor.

## Testler

| Test | Araç | Ne ölçer |
|---|---|---|
| Stres testi | `tools/noise_probe.py` | 12 s el masada düz (gürültü), sonra 4× 5 s yumruk / 5 s masada düz |
| Butonla aç-kapa | `tools/flex_diag.py`, "Open/Fist by button (no timer)" | Ekran "aç"/"kapat" der, poz alınınca butona basılır, 3 s kayıt; 15 tekrar |
| Multimetre | elle | İplik sensörün açık el ve yumruk direnci, art arda tekrar |

Ölçü tanımları:
- **Fark (adım):** yumruk eksi hemen önceki açık el (medyanlar; her tutuşun ilk 1,5 s'si atılır).
- **Ayrım payı:** en kötü açık el ile en kötü yumruk arasındaki boşluğun ortalama farka oranı (100 ms
  ortalamalarla). %50+ güvenilir, 0–50 sınırda, <0 açık ve yumruk çakışıyor.
- **Geri tepme:** yumrukta en derin noktadan sonra, el hâlâ kapalıyken geri verilen kısmın oranı.
- **Zayıf tekrar:** farkın mutlak değeri 30 mV'dan küçük olan tekrar.

## Yeni eldiven — butonla aç-kapa, 15 tekrar (18 Aralık, `data/diagnostics/20261218_154407`)

| Parmak | Ort. fark | Ayrım payı | Zayıf tekrar | Açık seviyesi oynaması | Yumruk seviyesi oynaması | Açık drift (ilk→son) | Sonuç |
|---|---|---|---|---|---|---|---|
| Başparmak | −106 mV | %56 | 0 | 85 mV | 46 mV | −77 mV | Güvenilir |
| İşaret | −147 mV | %81 | 0 | 47 mV | 18 mV | −41 mV | Güvenilir |
| Orta | −260 mV | %55 | 0 | 45 mV | **127 mV** | −7 mV | Güvenilir |
| Yüzük | −166 mV | **%50** | 0 | 62 mV | 19 mV | −18 mV | Güvenilir (eşikte) |
| Serçe | −125 mV | %75 | 0 | 26 mV | 21 mV | −6 mV | Güvenilir |

- Gerilim seviyeleri eski eldivenden yüksek: açık el 1,53–2,01 V, yumruk 1,39–1,86 V.
- Başparmak en yüksek 2014 mV ölçüldü; ADC aralığı ±2,048 V. Bu testte tam skala bayrağı hiç yanmadı.
- hand_twin'de orta parmak yumrukta 0,6–0,7'de kalabiliyor: yumruk seviyesi her seferinde farklı (127 mV
  oynama ≈ farkın yarısı). Bu sensörün gerçek davranışı; gösterim için "Orta = orta + yüzük ortalaması"
  seçeneği var, kayda giden veri değişmez.

## Eski eldiven

### Stres testi (7 Aralık, `noise_20261207_155941.csv`)

| Parmak | Fark | Geri tepme | Ayrım payı | Masada gürültü | Sonuç |
|---|---|---|---|---|---|
| Başparmak | −114 mV | %24 | %0 | 2,8 mV | Sınırda |
| İşaret | −54 mV | %61 | −%10 | 2,0 mV | Ayırt edemiyor |
| Orta | −80 mV | %53 | %24 | 13,5 mV | Sınırda |
| Yüzük | −169 mV | %9 | %86 | 2,2 mV | Güvenilir |
| Serçe | −186 mV | %15 | %87 | 1,7 mV | Güvenilir |

### Butonla aç-kapa, 15 tekrar (9 Aralık, `20261209_143748`)

| Parmak | Ort. fark | Ayrım payı | Zayıf tekrar | Sonuç |
|---|---|---|---|---|
| Başparmak | −72 mV | −%62 | 5/15 | Ayırt edemiyor |
| İşaret | −57 mV | %23 | 1/15 | Sınırda |
| Orta | −30 mV | −%169 | 8/15 | Ayırt edemiyor (3. tekrardan sonra tepkisiz) |
| Yüzük | −159 mV | %71 | 0/15 | Güvenilir |
| Serçe | −196 mV | %64 | 0/15 | Güvenilir |

### Sorunlar ve kanıtları

- **Kumaş geri toplanmıyor (ratchet):** multimetrede açık el direnci her tekrarda yükseldi, yumruk direnci
  sabit kaldı; fark eridi.

  | Ölçüm | Başparmak açık→yumruk (Ω) | Orta açık→yumruk (Ω) | Başka bir eldiven, orta (Ω) |
  |---|---|---|---|
  | 1 | 232→280 (%21) | 332→370 (%11) | 194→253 (%30) |
  | 2 | 227→270 (%19) | 350→400 (%14) | 190→258 (%36) |
  | 3 | 235→271 (%15) | 366→400 (%9) | 186→261 (%40) |
  | 4 | 240→267 (%11) | 378→415 (%10) | 184→253 (%37) |

- **Geri tepme:** işaret ve orta kapanış anında derin inip, el hâlâ kapalıyken farkın yarısından fazlasını
  geri veriyordu (kumaş parmak üzerinde kayıyor). Yüzükte bu %9–14.
- **Histerezis / sünme:** açık seviyesi tekrarlar arasında 30–60 mV farklı yere oturuyor, hareketten sonra
  değer 1,5–3 s kaymaya devam ediyordu.
- **Serçe kısa devresi (6 Aralık, `noise_20261206_213703.csv`):** hareket sırasında 8 ms içinde +514 mV
  sıçrayıp ~1610 mV'ta düz plato (60 ms–1,3 s), tek adımda dönüş; değer hiç düşmediği için kopma değil
  değme (sensörün bir kısmı by-pass). 7 Aralık testinde görülmedi: aralıklı.
- Kablo–iplik bağlantıları boğum hizasındaydı (yumrukta bükülüyor), serbest kablolar bağlantıyı çekiyordu.

## Takma ve kalibrasyon

- Eldiven her seferinde aynı şekilde, parmak uçları sonuna kadar oturacak şekilde takılır.
- Kalibrasyondan önce birkaç kez aç-kapa yapılır (kumaş oturur).
- Açık el: el masada dümdüz. Yumruk: başparmak işaret ve orta parmağın üstünde, hep aynı şekilde.
- hand_twin kalibrasyonu açık el + yumruk çiftini 3 tur ister, değerler turların medyanıdır; sonuç ekranı
  "Turlar arası oynama"yı gösterir (aynı pozun tutarlılığı = sensör sağlığı).

## Veri (`data/diagnostics/`)

| Dosya | Eldiven | İçerik |
|---|---|---|
| `noise_20261206_201952.csv` | eski | ilk stres testi (açık el havada, 2 tekrar) |
| `noise_20261206_213703.csv` | eski | stres testi, serçe kısa devre sıçramaları |
| `noise_20261207_155941.csv` | eski | stres testi (yeni takış, el masada, 4 tekrar) |
| `20261209_143748/` | eski | flex_diag butonla aç-kapa, 15 tekrar (raw.csv + report) |
| `20261218_154407/` | **yeni** | flex_diag butonla aç-kapa, 15 tekrar (raw.csv + report) |

CSV'ler mV/µV cinsinden ham değerdir; `python tools\flex_diag.py --analyze <raw.csv>` ve
`python tools\noise_probe.py --analyze <csv>` analizleri yeniden üretir.

## Raporlar (claude.ai, sahibine özel)

- Eski eldiven değerlendirmesi: https://claude.ai/artifact/FzcRc1StN3PKFpVMKKf1Ns
- Eski eldiven, butonla aç-kapa testi: https://claude.ai/artifact/TBxj436ky85QGzuoLEReBL
- Yeni eldiven, butonla aç-kapa testi + karşılaştırma: https://claude.ai/artifact/AoGTZSHrsVPmsj968pk8DJ

Rapor verileri `python tools\report_data.py` ile `data/report/` altına üretilir.
