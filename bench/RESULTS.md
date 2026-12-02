# imc ölçüm sonuçları

Bu dosya `imc bench --report` ile `bench/results.jsonl` kaydından üretilir, elle düzenlenmez. Her sayı bir ölçüm kaydından gelir; kayıt yoksa "ölçülmedi" yazılır.

## Ortam

| Alan | Değer |
|---|---|
| CPU | AMD Ryzen 5 5500U with Radeon Graphics |
| Mantıksal çekirdek | 12 |
| RAM (toplam) | 7.3 GiB |
| İşletim sistemi | Windows-11-10.0.26300-SP0 |
| Python | 3.12.10 |
| numpy | 2.5.5 |
| pandas | 3.1.1 |
| pyarrow | 26.0.1 |
| scipy | 1.18.1 |
| zstandard | 0.25.0 |
| imc | 0.1.0 |
| git commit | 1cbf773d95f8bfc4c25f3e9b607f0409ccca5358 |
| ortam imzası | 212d3d51ef72 |

## Veri

138,639 nöron, 15,091,983 bağlantı, 54,492,922 sinaps.

| Dosya | Boyut (MB) | SHA-256 (ilk 12) |
|---|---|---|
| conn | 100.80 | efeb23fb9909 |
| neurons | 3.47 | 52b0ac6094cd |
| annotations | 31.72 | b214970b55d2 |

## Rakiplerle karşılaştırma

Aynı bilgi: nöron kimlik listesi + pre, post, count, sign. Yazma süresi yüklemeyi içermez; imc için sıralama + yazma süresidir. imc satırı, ölçülen en küçük dosyadır.

| Biçim | Boyut (MB) | bit/bağlantı | bit/sinaps | yazma (s) | okuma (s) | tepe bellek (MB) | birebir geri okundu |
|---|---|---|---|---|---|---|---|
| Parquet+zstd (seviye 19) | 44.39 | 23.53 | 6.52 | 9.8 | 0.3 | 1390 | evet |
| gzip CSV (seviye 9) | 65.15 | 34.53 | 9.56 | 57.7 | 2.4 | 1338 | evet |
| scipy npz (CSR + kimlik listesi) | 49.11 | 26.03 | 7.21 | 9.8 | 0.6 | 1313 | evet |
| imc (B=16384, lzma) | 19.61 | 10.40 | 2.88 | 24.7 | 10.5 | 1351 | evet |

## Izgara (side-class-type sırası)

| B | sıkıştırıcı | boyut (MB) | bit/sinaps | ≤ 21 MB | açılış (ms) | medyan (ms) | p95 (ms) | < 50 ms | tepe bellek açılış (MB) | tepe bellek sorgu (MB) | tepe bellek sıkıştırma (MB) | açma (s) | doğrulandı |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256 | lzma | 19.87 | 2.92 | ✓ | 91 | 3.9 | 8.8 | ✓ | 125 | 145 | 1277 | 11.5 | evet |
| 256 | zstd | 20.12 | 2.95 | ✓ | 52 | 2.0 | 5.4 | ✓ | 124 | 146 | 1350 | 9.4 | evet |
| 1024 | lzma | 19.66 | 2.89 | ✓ | 144 | 27.9 | 58.7 | ✓ | 124 | 145 | 1330 | 11.6 | evet |
| 1024 | zstd | 20.10 | 2.95 | ✓ | 90 | 15.4 | 37.4 | ✓ | 124 | 146 | 1351 | 9.7 | evet |
| 4096 | lzma | 19.62 | 2.88 | ✓ | 87 | 73.5 | 127.2 | ✗ | 125 | 184 | 1350 | 10.6 | evet |
| 4096 | zstd | 20.11 | 2.95 | ✓ | 47 | 40.8 | 71.1 | ✓ | 124 | 182 | 1352 | 9.7 | evet |
| 16384 | lzma | 19.61 | 2.88 | ✓ | 89 | 259.8 | 405.8 | ✗ | 125 | 294 | 1351 | 10.5 | evet |
| 16384 | zstd | 20.13 | 2.96 | ✓ | 57 | 148.3 | 230.9 | ✗ | 125 | 295 | 1352 | 9.3 | evet |

## Hedefler

- Dosya ≤ 21 MB (21.000.000 bayt) tutan: B=256 lzma, B=256 zstd, B=1024 lzma, B=1024 zstd, B=4096 lzma, B=4096 zstd, B=16384 lzma, B=16384 zstd
- Dosya ≤ 21 MB tutmayan: yok
- Medyan sorgu < 50 ms tutan: B=256 lzma, B=256 zstd, B=1024 lzma, B=1024 zstd, B=4096 zstd
- Medyan sorgu < 50 ms tutmayan: B=4096 lzma, B=16384 lzma, B=16384 zstd
- Dosya hedefi için ölçülmedi: yok
- Sorgu hedefi için ölçülmedi: yok

## Doğrulama (dosya ↔ kaynak tablolar)

| B | sıkıştırıcı | birebir aynı | okuma (s) | kaynak yükleme (s) | tepe bellek (MB) | sorun |
|---|---|---|---|---|---|---|
| 1024 | lzma | evet | 11.6 | 8.8 | 2045 | - |
| 256 | lzma | evet | 11.5 | 8.1 | 1992 | - |
| 256 | zstd | evet | 9.4 | 8.2 | 1992 | - |
| 1024 | zstd | evet | 9.7 | 7.9 | 2079 | - |
| 4096 | lzma | evet | 10.6 | 8.3 | 2018 | - |
| 4096 | zstd | evet | 9.7 | 7.6 | 2098 | - |
| 16384 | lzma | evet | 10.5 | 8.0 | 2117 | - |
| 16384 | zstd | evet | 9.3 | 7.7 | 2126 | - |

## Gerçek veri testleri (pytest -m real)

Kod sürümü: `a22a11449a742d8e7c03e7c224b6b21009bba4bd`. Her test ayrı bir `pytest` çalıştırmasıyla, ön planda ve tek tek çalıştırıldı. Bu satırlar test çıktılarından alınmış tek çalıştırma kayıtlarıdır; imc bench ölçümü değildir ve yukarıdaki tablolarla aynı yöntemle üretilmedi.

| Test | Sonuç | Test çıktısı |
|---|---|---|
| `tests/test_io.py::test_real_flywire_data` | geçti | load: 10.9 s, N=138639, E=15091983 |
| `tests/test_format.py::test_real_flywire_file[lzma]` | geçti | lzma: 19.66 MB  10.42 bit/connection  2.89 bit/synapse  compress 32s (incl. loading)  decompress 16s |
| `tests/test_format.py::test_real_flywire_file[zstd]` | geçti | zstd: 20.10 MB  10.66 bit/connection  2.95 bit/synapse  compress 33s (incl. loading)  decompress 15s |
| `tests/test_roundtrip.py::test_real_flywire_roundtrip[original]` | geçti | original         total  27.28 MB  14.46 bit/connection   4.00 bit/synapse  encode 38s decode 15s  ids=0.20 perm=0.05 degree=0.14 sign=0.02 gap=21.34 count=5.53 |
| `tests/test_roundtrip.py::test_real_flywire_roundtrip[rcm]` | geçti | rcm              total  22.85 MB  12.11 bit/connection   3.35 bit/synapse  encode 37s decode 15s  ids=0.20 perm=0.33 degree=0.12 sign=0.01 gap=16.75 count=5.43 |
| `tests/test_roundtrip.py::test_real_flywire_roundtrip[spatial]` | geçti | spatial          total  21.94 MB  11.63 bit/connection   3.22 bit/synapse  encode 38s decode 16s  ids=0.20 perm=0.33 degree=0.13 sign=0.01 gap=15.80 count=5.46 |
| `tests/test_roundtrip.py::test_real_flywire_roundtrip[celltype]` | geçti | celltype         total  20.08 MB  10.64 bit/connection   2.95 bit/synapse  encode 36s decode 14s  ids=0.20 perm=0.33 degree=0.12 sign=0.01 gap=14.13 count=5.29 |
| `tests/test_roundtrip.py::test_real_flywire_roundtrip[side-class-type]` | geçti | side-class-type  total  19.61 MB  10.39 bit/connection   2.88 bit/synapse  encode 37s decode 15s  ids=0.20 perm=0.33 degree=0.12 sign=0.01 gap=13.64 count=5.31 |
| `tests/test_reader.py::test_real_neighbors_match_pandas[lzma]` | geçti | lzma: identical to the pandas filter: random 1000/1000, top-degree 5/5, no-outgoing 200/200 |
| `tests/test_reader.py::test_real_query_time_meets_the_target[lzma]` | geçti | lzma: file 19.66 MB  open first 99 ms, then 102 / 103 ms  query median 18.7 ms  p95 39.5 ms  max 56.0 ms  (1000 random neurons) |
| `tests/test_reader.py::test_real_reader_peak_memory[lzma]` | geçti | lzma: peak working set  after imports 101 MB, after open 124 MB (+24), after 1000 queries 144 MB (+43) |
| `tests/test_reader.py::test_real_neighbors_match_pandas[zstd]` | geçti | zstd: identical to the pandas filter: random 1000/1000, top-degree 5/5, no-outgoing 200/200 |
| `tests/test_reader.py::test_real_query_time_meets_the_target[zstd]` | geçti | zstd: file 20.10 MB  open first 56 ms, then 48 / 48 ms  query median 10.1 ms  p95 24.4 ms  max 38.1 ms  (1000 random neurons) |
| `tests/test_reader.py::test_real_reader_peak_memory[zstd]` | geçti | zstd: peak working set  after imports 101 MB, after open 125 MB (+24), after 1000 queries 143 MB (+42) |

## Yöntem notları

- Her ölçüm ayrı bir süreçte, ön planda ve tek tek çalıştırıldı; tepe bellek o sürecin işletim sistemi tepe çalışma kümesidir (Windows: `PeakWorkingSetSize`).
- Sorgu ölçümü: açılış süresi ayrı (ilk açılış ve sonraki iki açılış); sonra tohum 0 ile seçilen rastgele nöronlar için `neighbors` çağrılarının her biri ayrı zamanlanır. Medyan ve p95 `numpy.percentile` (doğrusal) ile hesaplanır.
- Dosya önbelleğinin durumu denetlenmedi; ölçümler sıcak ya da soğuk önbellekle yapılmış olabilir. Soğuk önbellek ölçümü ayrıca yapılmadı.
- Rakip ölçümleri tasarımı: kenarlar (pre, post) sıralı; pre/post/count int32, sign int8. Parquet için zstd seviye 19, gzip CSV için seviye 9, scipy npz için `save_npz(compressed=True)` (zlib varsayılanı). Bir rakip ölçüldüğünde geri okunup kaynakla birebir karşılaştırılır ve sonuç tabloda "birebir geri okundu" sütununda görünür.
- "ölçülmedi": bu ortamda o ölçüm yapılmadı ya da yapılamadı; tahmin yazılmadı.
- Ağır aşamalar (compress, competitors, verify) boş bellek yetersizse hiç başlatılmaz ve kayıt bırakmaz; ilgili hücreler bu yüzden "ölçülmedi" kalır.
- Izgara tablosunda boyut, `compress` kaydı yoksa sorgu kaydındaki ölçülmüş dosya boyutundan alınır; bit/sinaps için sinaps sayısı gerektiğinden o hücre `compress` kaydı olmadan boş kalır.
