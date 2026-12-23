# AGENTS.md — T-Edge sensörlü eldiven

İşaret dili (ASL) için sensörlü eldiven, bitirme projesi. Parmak bükülmesi (5 iletken iplik sensör) ve el
yönelimi (BNO055) ölçülür, **Bluetooth ya da USB** ile PC'ye akar. Eldiven pille çalışabilir.

**Şu anki hedef: PC'de yaklaşık 50 kelime,** sonra aynı model ESP32'de. Yöntem, denenen fikirler, aşamalar ve
test kuralları: [docs/50 word target.md](<docs/50 word target.md>). **Model işine başlamadan önce oku;** plan yol gösterir,
sınır koymaz. DTW'ye eklenebilecek yeni modeller: [docs/model ideas.md](<docs/model ideas.md>).
Donanım: [docs/HARDWARE.md](docs/HARDWARE.md). Sensör testleri: [docs/FINDINGS.md](docs/FINDINGS.md).

## Durum (23 Aralık 2026)

- **Veri:** yalnızca Fuat, 20 kelime × 4 tur = 80 kayıt, hepsi tek akşamda, her turda yeniden kalibre.
- İlk 40 kayıt (10 kelime, Furkan 3'er, Fuat 1'er) `old_recordings/` altında arşivde: eldiven sonradan değişti (pil vb.).
  **Eğitimde, şablonda ve testte kullanma, silme.**
- O kayıtlarla: kişi kendi kayıtlarıyla test edilince %100; başkasının kayıtlarıyla DTW 35/40, konvolüsyon modeli
  yaklaşık 39/40. Yeni kayıtlarla doğrulanmadı.
- **En iyi model: kaynaşık DTW** (`tools/fusion_lab/excuse.py`). Karşılaştırmadan önce parmak ölçeğini kendisi düzeltir: masadaki düz
  elden, elin dönüşünden ve her kelimenin bedelini ödediği küçük "mazeretten". Her tur diğer üçüne karşı 80/80; ilk üç turla eğitilip
  4. turda bir kez sınanan (mazeretsiz) sürüm 20/20. O turun kalibrasyonu silinince kayıt sayfasındaki DTW 67/80, bu model 80/80.
- Bu model **kayıt sayfasında yok ve eldivenle canlı denenmedi**; sayfa hâlâ `dtw_core.py` kullanıyor.
- Sonuçlar: `docs/model ideas.md`. Kısa rapor: `docs/report/index.html`.
- Kaynaşık modelin DTW + konvolüsyon ortalamasından iyi olduğu **gerçek kayıtlarla kanıtlanmadı** (ikisi de 80/80); fark yalnızca
  uydurma kelimelerde. Uydurma kelime sonuçlarını doğruluk diye sunma.
- **5. tur yalnızca test:** model ve ayarlar kayıttan önce dondurulur, bir kez denenir, eğitime girmez.
- **Sıradaki iş:** kaynaşık modeli kayıt sayfasına koymak; 5. tur (yalnızca test, başka bir gün); yeni ve birbirine benzeyen kelimeler;
  işaret başına 50 yerine başka nokta sayıları denemek. Ayrıntı: `docs/model ideas.md`, "Next".

## Çalışma kuralları

- Kullanıcıyla **Türkçe** konuş. Donanım terimlerini sade anlat.
- Kullanıcıya "şunu yap" diye talimat listesi verme: **iş bir araçla çözülebiliyorsa aracı kur ve çalıştır.**
  Kullanıcının elle yapması gereken tek şey eldiveni takmak ve hareket etmek olmalı.
- Kayıt sayfasının arayüzü **İngilizce**; yeni metinler de İngilizce, kısa ve tek net komut olsun.
- **Görselleştirmenin amacı sensörün gerçekte ne ölçtüğünü görmek.** Ham davranışı gizleyen düzeltme (eşikleme,
  kendi kendine kayan kalibrasyon) koyma; kayda her zaman ham kanallar girer. Kaynaşık modelin parmak düzeltmesi yalnızca
  modelin içinde kalır.
- **Model ham voltajla (ya da kırpılmamış u ile) eğitilir**, ekrandaki 0–1 gösterim değerleriyle değil.
- **Raporlar** teknik ve kısa olsun: animasyon, süs ve satış dili yok; yalnızca gerçek kayıtların sonuçları; her test ve sütun adı kısa bir
  örnekle açıklansın; rapor tek başına anlaşılsın. DTW, ağaç ve konvolüsyonu benzetmeyle anlatma.
- `recordings/`, `old_recordings/` ve `data/diagnostics/` ham ölçümdür: değiştirme, üzerine yazma.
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
tools/model_sweep/          89 model denemesi, sınav ve en yakın kelimeler (numba da gerekir; 1.–3. tura sabitlenmiş)
tools/fusion_lab/           kaynaşık modeller ve zor testler (numba da gerekir; 1.–4. tura sabitlenmiş; rehber: core.py başı)
tools/flex_diag.py          sensör sağlığı: canlı grafik + yönlendirmeli testler (USB)
tools/flex_ohm.py           parmak direncini (Ω) canlı gösterir (USB)
tools/glove_io.py           bu iki aracın USB bağlantısı ve satır ayrıştırması
web/sign_recorder.html      kayıt sayfası: bağlan, kalibre et, kaydet, izle, sil (three.min.js kullanır)
recordings/<kelime>/        MODEL VERİSİ: <kelime>_<kişi>_YYYYMMDD_HHMMSS.csv + .json
old_recordings/             arşiv: ilk 40 kayıt, hiçbir yerde kullanılmaz
data/diagnostics/           flex_diag ve eski stres testi kayıtları (bkz. FINDINGS.md)
docs/                       plan, donanım, sensör bulguları, model sonuçları
docs/report/                model raporu: 80 gerçek kayıtta denenenler ve sonuçları (index.html)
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
- Her kayıt avuç masada düz ve sabitken başlar: model başlangıç yönünü ve parmak düzeltmesini buradan çıkarır. Eldeki kayıtlar masaya
  dönmeden, işaretin son pozunda biter.

CSV sütunları: `t_ms,f0..f4,uv0..uv4,v0..v4,m0..m4,mr_avg,mr_ring,mr_mid,ax,ay,az,qw,qx,qy,qz,sgam,flags`.
Sıra: başparmak, işaret, orta, yüzük, serçe. `v` = ham volt (model girdisi), `m` = `v`'nin 170 ms ortalanmış medyanı,
`f` = yalnızca gösterim. `.json`: kişi, `v_open` / `v_closed` kalibrasyonu, eşleme; 22 Aralık'tan sonra ayrıca
`cal_time`, `cal_reused`, `link` (bluetooth / usb), `lost_frames`.

## Açık konular

- `dtw_core.py`'deki aykırı kayıt kuralı iki kişinin verisi karışınca hatalı: 10 kelimenin 4'ünde Fuat'ın kaydını
  atıyor. Şablonlar kişiye göre kurulana kadar `dba*` / `medoid*` sonuçlarını iki kişilik veride kullanma.
- Fuat ve Furkan *you* işaretini farklı yapıyor (el 83° farklı dönük); tek biçimde anlaşılmalı.
- **Açık el + yumruk kalibrasyonu**, parmakların işaretlerde kullandığı aralığın yalnızca yarısını kapsıyor (en kötüsü üçte bir).
- **Yapılacak:** üç tuhaf kaydı incele (parmak mı, sensör mü?): *deaf_1* 1. tur başparmak, *milk* 3. tur başparmak, *must* 3. tur
  işaret. Silme; model üçünü de tanıyor.
- **Orta parmak temas arızası** (eldiven tarafı): hareketsiz elde 20–100 mV aşağı sıçramalar. 40 kayıtta sonucu bozmadı.
- Pil: tipi, süresi ve pildeki gürültü belgelenmedi. Firmware pil gerilimini ölçmez.
