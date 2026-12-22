# AGENTS.md — T-Edge sensörlü eldiven

İşaret dili (ASL) için sensörlü eldiven, bitirme projesi. Parmak bükülmesi (5 iletken iplik sensör) ve el
yönelimi (BNO055) ölçülür, **Bluetooth ya da USB** ile PC'ye akar. Eldiven pille çalışabilir.

**Şu anki hedef: PC'de yaklaşık 50 kelime,** sonra aynı model ESP32'de. Yöntem, denenen fikirler, aşamalar ve
test kuralları: [docs/50 word target.md](<docs/50 word target.md>). **Model işine başlamadan önce oku.**
Donanım: [docs/HARDWARE.md](docs/HARDWARE.md). Sensör testleri: [docs/FINDINGS.md](docs/FINDINGS.md).

## Durum (22 Aralık 2026)

- 40 kayıt, 10 kelime: Furkan 3'er, Fuat 1'er kayıt. DTW modeli çalışıyor; kayıt sayfası her kayıttan sonra tahmin verir.
- Kişi kendi kayıtlarıyla test edilince %100; başkasının kayıtlarıyla DTW 35/40, konvolüsyon modeli yaklaşık 39/40
  (`tools/model_lab.py`). Bu sayılar yeni kayıtlarla doğrulanmadı.
- **Sıradaki iş:** plandaki aşama 0 (araçlar), sonra Fuat'ın 2. ve 3. kayıtları yeni bir takışta.

## Çalışma kuralları

- Kullanıcıyla **Türkçe** konuş. Donanım terimlerini sade anlat.
- Kullanıcıya "şunu yap" diye talimat listesi verme: **iş bir araçla çözülebiliyorsa aracı kur ve çalıştır.**
  Kullanıcının elle yapması gereken tek şey eldiveni takmak ve hareket etmek olmalı.
- Kayıt sayfasının arayüzü **İngilizce**; yeni metinler de İngilizce, kısa ve tek net komut olsun.
- **Görselleştirmenin amacı sensörün gerçekte ne ölçtüğünü görmek.** Ham davranışı gizleyen düzeltme (eşikleme,
  kendi kendine kayan kalibrasyon) koyma; kayda her zaman ham kanallar girer.
- **Model ham voltajla (ya da kırpılmamış u ile) eğitilir**, ekrandaki 0–1 gösterim değerleriyle değil.
- `recordings/` ve `data/diagnostics/` ham ölçümdür: değiştirme, üzerine yazma.
- COM6'yı aynı anda tek program tutabilir, Bluetooth'a da tek istemci bağlanabilir. Meşgulse kullanıcıya söyle,
  **process öldürme** (kendi başlattığın hariç).
- Değişiklikten sonra eldivensiz doğrula: Python için `py_compile` + `dtw_sign.py eval`; sayfa için "Demo (no glove)".
  Eldivenle denenmediyse bunu açıkça söyle.

## Donanım özeti

- ESP32-S3-MINI-1. ADC: 0x48 = ADS1015 (1 mV/adım): işaret, orta, yüzük, serçe; 0x49 = ADS1115 (125 µV/adım):
  başparmak. BNO055 @0x29. I2C SDA=7, SCL=6. USB'de **COM6**, Bluetooth'ta **TEdge-Glove**.
- Bükülünce **gerilim düşer**. Parmak → giriş: başparmak **B0**, işaret **A1**, orta **A0**, yüzük **A2**, serçe **A3**
  (`glove_io.DEFAULT_MAP = [4, 1, 0, 2, 3]`).
- Model beş parmağı ayrı ayrı kullanır. Eldiven **sol ele** takılır.

## Repo düzeni

```
firmware/GloveStream/       ESP32 firmware v6: ham akış, USB + Bluetooth, filtre yok
firmware/flash.bat          derle + yükle (COM6) + ilk 8 s çıktıyı flash_log.txt'ye yaz
firmware/DTWFitCheck/       ESP32 için eski C++ DTW denemesi (bellek/hız testi); aşama 5'te başlangıç noktası
tools/sign_server.py        kayıt sayfasını açar, recordings/ altına yazar, DTW tahminini verir
tools/dtw_core.py           DTW modeli: özellikler, kırpma, DTW, şablonlar; saf Python
tools/dtw_sign.py           DTW testleri: eval, test, templates, split, compare, search, classify
tools/model_lab.py          DTW / konvolüsyon / stil çevirici karşılaştırması (numpy + scikit-learn gerekir)
tools/flex_diag.py          sensör sağlığı: canlı grafik + yönlendirmeli testler (USB)
tools/flex_ohm.py           parmak direncini (Ω) canlı gösterir (USB)
tools/glove_io.py           bu iki aracın USB bağlantısı ve satır ayrıştırması
web/sign_recorder.html      kayıt sayfası: bağlan, kalibre et, kaydet, izle, sil (three.min.js kullanır)
recordings/<kelime>/        MODEL VERİSİ: <kelime>_<kişi>_YYYYMMDD_HHMMSS.csv + .json
data/diagnostics/           flex_diag ve eski stres testi kayıtları (bkz. FINDINGS.md)
docs/                       plan, donanım, sensör bulguları
```

## Komutlar (Windows, PowerShell)

```powershell
python tools\sign_server.py                    # kayıt sayfası: http://127.0.0.1:8770 (Chrome ya da Edge)
python tools\dtw_sign.py eval                  # her kayıt, diğer bütün kayıtlara karşı
python tools\dtw_sign.py templates --holdout person --who-default furkan   # yeni kişi testi (session: yeni takış)
#   --who-default: ilk "you" kaydında isim yok; yazılmazsa şablonlara sızar ve sonuç olduğundan iyi görünür
python tools\dtw_sign.py split --templates "who!=fuat" --queries "who=fuat"   # şablon ve test kayıtlarını elle seç
python tools\model_lab.py                      # bütün aday modeller, ~30 s
python tools\flex_diag.py --port COM6          # sensör testleri; kayıt: data\diagnostics\<zaman>\
firmware\flash.bat                             # firmware derle + yükle (Bluetooth yüzünden ilk derleme ~10 dk)
```

## Veri akışı (125 Hz)

USB satırı (115200 baud):
`D,seq,t_ms,a0,a1,a2,a3,b0,b1,b2,b3,ax,ay,az,qw,qx,qy,qz,SGAM,flags,busy_us`
— a*/b* mikrovolt (−999999 = okunmadı; B1..B3 hep −999999). flags: bit0/1 ADC yok, bit2 BNO yok, bit3 kare geç
başladı, bit4 okuma hatası, bit5 tam skala. Quaternion ve ivme 50 Hz'de yenilenir, arada tekrar eder.
`INFO` / `CHIP` satırları açılışta gelir; `i` komutu yeniden basar.

Bluetooth aynı değerleri 4 karelik ikili paketlerle gönderir (karşılaştırıldı: birebir aynı). UUID'ler ve paket
düzeni: `GloveStream.ino` başlığı.

## Model verisi

- **Kayıt planı:** kişi başına kelime başına 3 kayıt, en az 2 ayrı takışta (eldiven çıkarılıp yeniden kalibre edilir).
  "Use last calibration" yalnızca eldiven elde kaldıysa kullanılır; aynı kalibrasyon testlerde aynı takış sayılır.
- **Kelime seçimi:** sabit liste yok, kelimeler kayıt sırasında seçiliyor. Eldiven elin vücudun neresinde olduğunu ve
  parmakların açık / çapraz olduğunu ölçemez. Yeni kelime, en yakın kelimeden aynı kelimenin iki kaydı arasındaki tipik
  uzaklığın en az 2,5 katı kadar uzak olmalı.
- **Şablonlar kişiye göre ayrılır;** iki kişinin kayıtları tek ortalamada birleştirilmez.
- **Başarı görülmemiş takışta ve görülmemiş kişide ölçülür.** Ayarlar yeni kayıtlara bakılmadan önce dondurulur.
- Her kayıt avuç aşağı dinlenme pozunda, el sabitken başlar ve biter: model başlangıç yönünü buradan çıkarır.

CSV sütunları: `t_ms,f0..f4,uv0..uv4,v0..v4,m0..m4,mr_avg,mr_ring,mr_mid,ax,ay,az,qw,qx,qy,qz,sgam,flags`.
Sıra: başparmak, işaret, orta, yüzük, serçe. `v` = ham volt (model girdisi), `m` = `v`'nin 170 ms ortalanmış medyanı,
`f` = yalnızca gösterim. `.json`: kişi, `v_open` / `v_closed` kalibrasyonu, eşleme; 22 Aralık'tan sonra ayrıca
`cal_time`, `cal_reused`, `link` (bluetooth / usb), `lost_frames`.

## Açık konular

- `dtw_core.py`'deki aykırı kayıt kuralı iki kişinin verisi karışınca hatalı: 10 kelimenin 4'ünde Fuat'ın kaydını
  atıyor. Şablonlar kişiye göre kurulana kadar `dba*` / `medoid*` sonuçlarını iki kişilik veride kullanma.
- Fuat ve Furkan *you* işaretini farklı yapıyor (el 83° farklı dönük); tek biçimde anlaşılmalı.
- **Orta parmak temas arızası** (eldiven tarafı): hareketsiz elde 20–100 mV aşağı sıçramalar. 40 kayıtta sonucu bozmadı.
- Pil: tipi, süresi ve pildeki gürültü belgelenmedi. Firmware pil gerilimini ölçmez.
