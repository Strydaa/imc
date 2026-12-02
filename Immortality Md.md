# imc: kayıpsız ve sorgulanabilir konektom codec'i — ayrıntılı MVP planı (v2)

## 0. Tek cümle
Bir bağlantı tablosunu kayıpsız küçülten ve tamamını açmadan tek bir nöronun
çıkışlarını okuyan Python kütüphanesi ve komut satırı aracı.

## 1. Kapsam
**Var:** sıkıştır, aç, doğrula, dosya bilgisi, çıkış sorgusu, karşılaştırma ölçümü.
**Yok:** EM görüntüleri, segmentasyon, simülasyon, gelen (input) sorgusu, web arayüzü,
sinir ağı modelleri, GPU, insan ölçeği, dosyayı yerinde güncelleme.

**Kullanıcı:** konektom tablolarını indiren, saklayan, sorgulayan araştırmacı.
Bu bir varsayım; 7. günden sonra 3-5 kişiyle sınanacak.

## 2. Ölçülmüş başlangıç (FlyWire 783)
| Ne | Değer |
|---|---|
| Nöron / bağlantı / sinaps | 138.639 / 15.091.983 / 54.492.922 |
| Kaynak Parquet (fazladan sütunlarla) | 100,8 MB |
| scipy CSR npz (kimliksiz) | 48,5 MB |
| Tek parça codec, orijinal sıra | 27,3 MB |
| Tek parça, RCM sırası | 23,09 MB (önceki ortam, sürümler kaydedilmemiş); 22,85 MB (scipy 1.18.1, numpy 2.5.5) |
| Tek parça, uzamsal (Morton) sıra | 21,9 MB |
| Tek parça, hücre tipi sırası | 20,1 MB |
| Tek parça, taraf>sınıf>tip sırası | 19,6 MB |

RCM sonucu ortama göre değişti; nedeni doğrulanmadı (scipy sürümü olabilir).
RESULTS.md'ye sürümler yazılır. Diğer dört sıralama iki ortamda aynı çıktı.

Bloklu biçim ölçüldü (ayrıntı: bench/RESULTS.md). Taraf>sınıf>tip sırasında lzma ile B=256: 19,87 MB, B=1024: 19,66 MB,
B=4096: 19,62 MB, B=16384: 19,61 MB; zstd ile 20,10-20,13 MB. Bloklar sıkıştırmayı en fazla 0,26 MB kötüleştirdi.

## 3. Gereksinimler
1. Girdi: Parquet. Sütunlar: Presynaptic_ID, Postsynaptic_ID, Presynaptic_Index,
   Postsynaptic_Index, Connectivity, Excitatory (+1/-1), "Excitatory x Connectivity".
2. Nöron listesi: CSV; ilk sütun root_id; satır numarası = indeks.
3. Çıktı: tek `.imc` dosyası. Açmak için annotation gerekmez.
4. Kayıpsızlık: kanonik sırada (Presynaptic_Index, Postsynaptic_Index) 7 sütunun hepsi birebir.
   Orijinal satır sırası, Parquet üst verisi, pandas indeksi ve nöron CSV'sinin
   diğer sütunları KORUNMAZ; README bunu söyler.
5. Deterministik: aynı girdi + aynı ayar + aynı kütüphane sürümleri = aynı bayt.

## 4. Girdi doğrulamaları (biri bozulursa açık hata ver, dur)
- Eksik sütun, boş değer, tam sayı olmayan tip
- İndeks aralık dışı
- ID sütunları indeks + nöron listesiyle uyuşmuyor
- Aynı (pre, post) çifti iki kez
- Connectivity < 1
- İşaret +1/-1 dışında veya bir pre nöronda karışık
- Çarpım sütunu tutmuyor
- Nöron listesinde yinelenen root_id

## 5. Mimari
```
Parquet + CSV  -> io.py      oku, doğrula
annotation.tsv -> order.py   permütasyon
                  codec.py   satır -> fark -> varint
                  format.py  başlık, akışlar, bloklar, indeks, CRC -> fly.imc
fly.imc        -> reader.py  tek blok aç -> cli.py
```

```
imc/
  pyproject.toml  README.md  CLAUDE.md  MVP_PLAN.md  LICENSE  .gitignore
  src/imc/{__init__,io,order,varint,format,codec,reader,cli,errors}.py
  tests/{conftest,test_varint,test_io,test_order,test_roundtrip,
         test_reader,test_corruption,test_cli}.py
  bench/{run_bench.py,RESULTS.md}
  reference/{immortal_codec.py,l2_experiment.py}
  data/            (gitignore)
```
Not: `bench/run_bench.py` açılmadı; ölçümü `imc bench` komutu yapar (kod: `src/imc/bench.py`).
Ham sonuçlar `bench/results.jsonl`, rapor `bench/RESULTS.md`.

Bağımlılıklar: numpy, pandas, pyarrow, scipy, zstandard; geliştirme: pytest, hypothesis.
CLI için standart `argparse`.

## 6. Dosya biçimi v1 (little-endian)
**Başlık (64 bayt)**
| Konum | Tip | Alan |
|---|---|---|
| 0 | 4 bayt | sihirli sayı `IMC1` |
| 4 | u16 | sürüm = 1 |
| 6 | u8 | sıkıştırıcı: 1 = lzma, 2 = zstd |
| 7 | u8 | sıralama: 0 original, 1 rcm, 2 spatial, 3 celltype, 4 side-class-type |
| 8 | u64 | nöron sayısı N |
| 16 | u64 | bağlantı sayısı E |
| 24 | u32 | blok boyutu B |
| 28 | u32 | blok sayısı = ceil(N/B) |
| 32 | u64 | blok indeksinin dosyadaki konumu |
| 40 | u32 | genel akışların CRC32'si |
| 44 | u32 | blok indeksinin CRC32'si |
| 48 | 12 bayt | ayrılmış, sıfır |
| 60 | u32 | başlığın ilk 60 baytının CRC32'si |

**Genel akışlar** (her biri: u64 uzunluk + sıkıştırılmış veri)
1. ids: int64[N], orijinal sırada
2. perm: varint[N], yeni numara -> eski indeks
3. degree: varint[N], yeni numara sırasında çıkış sayısı
4. sign: N bit, 1 = negatif (çıkışı olmayan nöron için 0)

**Blok k** (satırlar k*B ... min((k+1)*B, N)-1):
u64 uzunluk + gap akışı, u64 uzunluk + count akışı
- gap: satırın ilk hedefi olduğu gibi; sonrakiler `t[i] - t[i-1] - 1`
- count: `Connectivity - 1`
- Hedefler YENİ numaralardır ve satır içinde artan sıradadır.

**Blok indeksi:** her blok için u64 konum, u64 uzunluk, u32 CRC32.

## 7. Algoritmalar
**compress:** doğrula -> perm hesapla -> rank[perm] = 0..N-1 -> r = rank[pre], c = rank[post]
-> (r, c) sırala -> degree, sign -> blok blok gap + count -> yaz -> indeksi yaz
-> başlığı tamamla. Önce geçici dosyaya yaz, bitince adını değiştir.

**query(root_id):**
1. i = id -> eski indeks (açılışta sözlük)
2. r = rank[i]; k = r // B
3. blok k'yi oku, CRC kontrol et, aç
4. satırın başlangıcı = blok içindeki önceki derecelerin toplamı
5. farkları topla: c = cumsum(gap + 1) - 1
6. hedef ID = ids[perm[c]]; sayı = count + 1; işaret = sign[r]
7. hedefleri orijinal indekse göre sırala

**Sıralamalar**
- original: arange(N)
- rcm: scipy reverse_cuthill_mckee, A + A^T üzerinde
- spatial: soma (yoksa pos) koordinatından 3B Morton kodu
- celltype: (super_class, cell_class, cell_type|hemibrain_type, side, morton)
- side-class-type: (side, super_class, cell_class, tip, morton)
Annotation'da olmayan nöron "?" grubuna gider; eşitlikte eski indeks belirler.
Referans: reference/l2_experiment.py

## 8. API ve CLI
```python
imc.compress(conn_path, neurons_path, out, order="side-class-type",
             annotations=None, block_size=1024, compressor="lzma")
imc.decompress(path) -> pandas.DataFrame
with imc.open(path) as g:
    g.n_neurons, g.n_connections
    g.neighbors(root_id) -> DataFrame[post_id, count, sign]
```
```
imc compress CONN NEURONS -o OUT [--order X] [--annotations F] [--block-size N] [--compressor lzma|zstd]
imc decompress FILE -o out.parquet
imc verify FILE CONN NEURONS
imc info FILE
imc query FILE ROOT_ID [--top 20] [--json]
imc bench CONN NEURONS [--annotations F]
```
annotations verilmezse ve sıralama onu istiyorsa açık hata ver.
Çıkış kodu: 0 başarılı, 1 doğrulama başarısız, 2 kullanım veya girdi hatası.

## 9. Testler
- varint: 0, 127, 128, 16383, 16384, 2^40, boş dizi, kesik veri
- io: 4. bölümdeki her hata için bir test
- round-trip: sentetik graf; çıkışsız nöron; tek nöron; sıfır bağlantı;
  tüm nöronlara bağlı satır; B=1; B>N; her sıralama; iki sıkıştırıcı
- hypothesis ile rastgele graflar
- reader: neighbors sonucu == pandas filtresi (rastgele 1000 nöron)
- corruption: her bölümde bir bayt boz; kesik dosya; yanlış sürüm -> hata
- bilinmeyen root_id -> açık hata
- aynı girdi iki kez -> aynı bayt

## 10. Ölçüm planı
- Boyut (MB, bit/bağlantı, bit/sinaps), sıkıştırma ve açma süresi, tepe bellek
- Sorgu: açılış süresi ayrı; sonra 1000 rastgele nöron, medyan ve p95
- Izgara: B = 256, 1024, 4096, 16384 x lzma, zstd
- Rakipler (AYNI bilgi: kimlik listesi + pre, post, count, sign):
  Parquet+zstd, gzip CSV, scipy npz, imc
- İleri: WebGraph (yalnız topoloji, ayrı tabloda)
- Makine ve kütüphane sürümleri RESULTS.md'ye yazılır.

**Hedefler:** dosya <= 21 MB; medyan sorgu < 50 ms. Ölçüldü (bench/RESULTS.md): dosya hedefi ızgaradaki 8 hücrenin hepsinde
tutuyor; sorgu hedefi B=256 ve B=1024'te (iki sıkıştırıcıyla) ve B=4096 zstd'de tutuyor, B=4096 lzma'da (73,5 ms) ve
B=16384'te (259,8 ms lzma, 148,3 ms zstd) tutmuyor.
Tutmazsa gerçek sayı yazılır, hedef sessizce gevşetilmez; hedef gevşetilmedi.

## 11. Gün gün
Her gün: önce oku (1 saat), sonra testi yaz, kodu yaz, ölç, commit at.

| Gün | İş | Bitti sayılır | Önce oku |
|---|---|---|---|
| 1 | İskelet, io.py, sentetik veri, doğrulamalar | testler geçiyor, gerçek veri okunuyor | fly-brain, veri eğitimi |
| 2 | varint, order.py, tek parça codec | 19,6 MB civarı yeniden üretildi | referans kod, flywire_annotations |
| 3 | format.py, bloklar, CRC | round-trip birebir | crackle akış biçimi, zstd |
| 4 | reader.py, query | pandas ile 1000/1000 aynı | compressed_segmentation notu |
| 5 | bozulma testleri, CLI | bozuk dosyada hep hata | hypothesis |
| 6 | bench | RESULTS.md dolu | WebGraph |
| 7 | README, temiz kurulum, demo | yeni sanal ortamda çalışıyor | - |

Yetişmezse atılacaklar sırayla: WebGraph, zstd seçeneği, spatial sıralama.
Round-trip testleri atılmaz.

## 12. Öğrenme yolu ve linkler
(GitHub depolarının açıldığı 28.11.2026'da kontrol edildi.)

**Veri ve biyoloji**
- https://github.com/sjcabs/fly_connectome_data_tutorial  (buradan başla: python/ 01 ve 03)
- https://github.com/flyconnectome/flywire_annotations  (hücre tipleri)
- https://github.com/murthylab/codex  (codex/data/connections.py)
- https://codex.flywire.ai/
- https://github.com/CAVEconnectome/CAVEclient  (konektom veri servisine istemci)
- https://github.com/navis-org/navis  (nöron analizi)
- https://github.com/navis-org/fafbseg-py  (FlyWire verisine Python erişimi)
- https://github.com/connectome-neuprint/neuprint-python
- Makale: https://www.nature.com/articles/s41586-024-07558-y

**Simülasyon (MVP sonrası)**
- https://github.com/eonsystemspbc/fly-brain  (code/run_pytorch.py)
- https://github.com/eonsystemspbc/drosophila_brain_model_lif  (model.py)
- https://github.com/philshiu/Drosophila_brain_model
- https://github.com/brian-team/brian2
- https://github.com/genn-team/genn
- https://github.com/nest/nest-gpu
- https://github.com/NeLy-EPFL/flygym  (sanal sinek gövdesi)
- https://github.com/TuragaLab/flyvis  (konektom kısıtlı görme modeli)

**Sıkıştırma**
- https://github.com/vigna/webgraph
- https://github.com/vigna/webgraph-rs  (graf sıkıştırmada temel rakip)
- https://github.com/seung-lab/crackle
- https://github.com/seung-lab/compresso
- https://github.com/google/neuroglancer  (src/sliceview/compressed_segmentation)
- https://github.com/seung-lab/cloud-volume
- https://github.com/facebook/zstd
- https://github.com/indygreg/python-zstandard
- https://github.com/lemire/streamvbyte  (hızlı tam sayı kodlama)
- https://github.com/fast-pack/FastPFOR
- https://github.com/rygorous/ryg_rans  (rANS entropi kodlama)

**Graf sıralama ve bölümleme**
- https://github.com/KarypisLab/METIS
- https://github.com/KaHIP/KaHIP
- Makale (recursive graph bisection): https://arxiv.org/pdf/1602.08820

**Araçlar**
- https://github.com/numpy/numpy
- https://github.com/scipy/scipy
- https://github.com/apache/arrow
- https://github.com/pytest-dev/pytest
- https://github.com/HypothesisWorks/hypothesis

**Önceki çalışmalar (yenilik iddiasından önce oku)**
- Konektom sıkıştırılabilirliği ve motifler: https://arxiv.org/pdf/2311.16308
- Öğrenerek kayıpsız graf sıkıştırma:
  https://proceedings.neurips.cc/paper/2021/file/9a4d6e8685bd057e4f68930bd7c8ecc0-Paper.pdf

**Kavram sırası:** CSR -> fark kodlama -> varint -> entropi -> LZ77, LZMA, zstd
-> graf yeniden sıralama -> blok indeksleme -> aritmetik kodlama, rANS -> blok modelleri.

## 13. Riskler
| Risk | Ne yapılacak |
|---|---|
| Kimse 100 MB'lık tabloyu sorun görmüyor | görüşmelerde daha büyük tabloları (sinaps düzeyi) sor |
| WebGraph benzer veya daha iyi | dürüstçe raporla |
| Kazanç yalnız bu veri setinde | 2. hafta BANC veya Male CNS |
| Veri lisansı | yayımlamadan önce kullanım ve atıf koşullarını oku; veriyi dağıtma |
| Kod lisansı | başka depodan kod kopyalarsan lisansını kontrol et |

## 14. CLAUDE.md'ye koy
- Kayıpsızlık her şeyden önce gelir.
- Ölçülmemiş sayı yazma.
- Test geçsin diye testi veya hedefi değiştirme.
- data/ asla commit edilmez.
- Biçim değişirse sürüm numarası artar ve MVP_PLAN.md güncellenir.

## 15. MVP sonrası
İkinci veri seti -> gelen bağlantı indeksi -> rANS + hücre tipi ve mesafe modeli
-> simülatörün sıkıştırılmış bloklardan okuması.

## 16. Araştırmacıya sorulacaklar
1. En büyük bağlantı veya sinaps tablonuz kaç GB?
2. Depolama, indirme veya belleğe yükleme sizi en son ne zaman yavaşlattı?
3. Bugün bunun için ne kullanıyorsunuz?
4. En sık hangi sorguyu yapıyorsunuz?
