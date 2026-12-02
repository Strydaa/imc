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
| git commit | 68749f76f9668ec92cb0271f95801dca93ddc34f |
| ortam imzası | 212d3d51ef72 |

## Veri

138,639 nöron, 15,091,983 bağlantı, ölçülmedi sinaps.

## Rakiplerle karşılaştırma

Aynı bilgi: nöron kimlik listesi + pre, post, count, sign. Yazma süresi yüklemeyi içermez; imc için sıralama + yazma süresidir. imc satırı, ölçülen en küçük dosyadır.

| Biçim | Boyut (MB) | bit/bağlantı | bit/sinaps | yazma (s) | okuma (s) | tepe bellek (MB) | birebir geri okundu |
|---|---|---|---|---|---|---|---|
| Parquet+zstd (seviye 19) | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| gzip CSV (seviye 9) | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| scipy npz (CSR + kimlik listesi) | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| imc | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |

## Izgara (side-class-type sırası)

| B | sıkıştırıcı | boyut (MB) | bit/sinaps | ≤ 21 MB | açılış (ms) | medyan (ms) | p95 (ms) | < 50 ms | tepe bellek açılış (MB) | tepe bellek sorgu (MB) | tepe bellek sıkıştırma (MB) | açma (s) | doğrulandı |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256 | lzma | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 256 | zstd | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 1024 | lzma | 19.66 | ölçülmedi | ✓ | 144 | 27.9 | 58.7 | ✓ | 124 | 145 | ölçülmedi | ölçülmedi | ölçülmedi |
| 1024 | zstd | 20.10 | ölçülmedi | ✓ | 90 | 15.4 | 37.4 | ✓ | 124 | 146 | ölçülmedi | ölçülmedi | ölçülmedi |
| 4096 | lzma | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 4096 | zstd | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 16384 | lzma | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 16384 | zstd | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |

## Hedefler

- Dosya ≤ 21 MB (21.000.000 bayt) tutan: B=1024 lzma, B=1024 zstd
- Dosya ≤ 21 MB tutmayan: yok
- Medyan sorgu < 50 ms tutan: B=1024 lzma, B=1024 zstd
- Medyan sorgu < 50 ms tutmayan: yok
- Dosya hedefi için ölçülmedi: B=256 lzma, B=256 zstd, B=4096 lzma, B=4096 zstd, B=16384 lzma, B=16384 zstd
- Sorgu hedefi için ölçülmedi: B=256 lzma, B=256 zstd, B=4096 lzma, B=4096 zstd, B=16384 lzma, B=16384 zstd

## Doğrulama (dosya ↔ kaynak tablolar)

Doğrulama kaydı yok: ölçülmedi.

## Yöntem notları

- Her ölçüm ayrı bir süreçte, ön planda ve tek tek çalıştırıldı; tepe bellek o sürecin işletim sistemi tepe çalışma kümesidir (Windows: `PeakWorkingSetSize`).
- Sorgu ölçümü: açılış süresi ayrı (ilk açılış ve sonraki iki açılış); sonra tohum 0 ile seçilen rastgele nöronlar için `neighbors` çağrılarının her biri ayrı zamanlanır. Medyan ve p95 `numpy.percentile` (doğrusal) ile hesaplanır.
- Dosya önbelleğinin durumu denetlenmedi; ölçümler sıcak ya da soğuk önbellekle yapılmış olabilir. Soğuk önbellek ölçümü ayrıca yapılmadı.
- Rakip ölçümleri tasarımı: kenarlar (pre, post) sıralı; pre/post/count int32, sign int8. Parquet için zstd seviye 19, gzip CSV için seviye 9, scipy npz için `save_npz(compressed=True)` (zlib varsayılanı). Bir rakip ölçüldüğünde geri okunup kaynakla birebir karşılaştırılır ve sonuç tabloda "birebir geri okundu" sütununda görünür.
- "ölçülmedi": bu ortamda o ölçüm yapılmadı ya da yapılamadı; tahmin yazılmadı.
- Ağır aşamalar (compress, competitors, verify) boş bellek yetersizse hiç başlatılmaz ve kayıt bırakmaz; ilgili hücreler bu yüzden "ölçülmedi" kalır.
- Izgara tablosunda boyut, `compress` kaydı yoksa sorgu kaydındaki ölçülmüş dosya boyutundan alınır; bit/sinaps için sinaps sayısı gerektiğinden o hücre `compress` kaydı olmadan boş kalır.
