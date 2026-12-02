from pathlib import Path

MISSING = "ölçülmedi"
GIB = 1024**3
SIZE_TARGET_BYTES = 21_000_000
MEDIAN_TARGET_SECONDS = 0.050
GRID_BLOCK_SIZES = (256, 1024, 4096, 16384)
GRID_COMPRESSORS = ("lzma", "zstd")
COMPETITOR_TITLES = {
    "parquet-zstd": "Parquet+zstd (seviye 19)",
    "gzip-csv": "gzip CSV (seviye 9)",
    "scipy-npz": "scipy npz (CSR + kimlik listesi)",
}
ENVIRONMENT_FIELDS = (
    ("cpu", "CPU"),
    ("cores", "Mantıksal çekirdek"),
    ("os", "İşletim sistemi"),
    ("python", "Python"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("pyarrow", "pyarrow"),
    ("scipy", "scipy"),
    ("zstandard", "zstandard"),
    ("imc", "imc"),
)


def _ok(records, kind):
    return [r for r in records if r.get("kind") == kind and r.get("status") == "ok"]


def _latest(records, kind, **match):
    found = None
    for record in _ok(records, kind):
        if all(record.get(k) == v for k, v in match.items()):
            found = record
    return found


def _number(value, spec, scale=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return MISSING
    return format(value if scale is None else value * scale, spec)


def _text(value):
    return MISSING if value in (None, "") else str(value)


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _mark(passed):
    return MISSING if passed is None else ("✓" if passed else "✗")


def _environment_section(records):
    env = None
    for record in _ok(records, "environment"):
        env = record
    lines = ["## Ortam", ""]
    if env is None:
        return lines + [f"Ortam kaydı yok: {MISSING}.", ""]
    rows = [(label, _text(env.get(key))) for key, label in ENVIRONMENT_FIELDS]
    ram = _number(env.get("ram_total_bytes"), ".1f", 1 / GIB)
    rows.insert(2, ("RAM (toplam)", ram if ram == MISSING else f"{ram} GiB"))
    commit = _text(env.get("git_commit"))
    if env.get("git_dirty") is True:
        commit += " (commit edilmemiş değişiklik vardı)"
    rows.append(("git commit", commit))
    rows.append(("ortam imzası", _text(env.get("env_id"))))
    lines += _table(["Alan", "Değer"], [list(row) for row in rows])
    signatures = {
        r["env_id"] for r in records if r.get("env_id") and r.get("kind") != "environment"
    }
    if len(signatures) > 1:
        lines += [
            "",
            f"Uyarı: sonuçlar {len(signatures)} farklı ortam imzasından geliyor "
            f"({', '.join(sorted(signatures))}); sayıları karşılaştırmadan önce ortam farkını kontrol et.",
        ]
    return lines + [""]


def _data_section(records):
    lines = ["## Veri", ""]
    env = None
    for record in _ok(records, "environment"):
        if record.get("data"):
            env = record
    counted = _ok(records, "compress") + _ok(records, "query")

    def latest(key):
        for record in reversed(counted):
            if isinstance(record.get(key), int):
                return record[key]
        return None

    if latest("n_neurons") is not None:
        lines.append(
            f"{_number(latest('n_neurons'), ',d')} nöron, {_number(latest('n_connections'), ',d')} bağlantı, "
            f"{_number(latest('n_synapses'), ',d')} sinaps."
        )
    else:
        lines.append(f"Nöron/bağlantı/sinaps sayıları: {MISSING}.")
    if env:
        lines += [""] + _table(
            ["Dosya", "Boyut (MB)", "SHA-256 (ilk 12)"],
            [
                [name, _number(info.get("size"), ".2f", 1e-6), _text(str(info.get("sha256", ""))[:12])]
                for name, info in env["data"].items()
            ],
        )
    return lines + [""]


def _competitor_section(records):
    rows = []
    for name, title in COMPETITOR_TITLES.items():
        r = _latest(records, "competitor", name=name)
        if r is None:
            rows.append([title] + [MISSING] * 7)
            continue
        rows.append([
            title,
            _number(r.get("size_bytes"), ".2f", 1e-6),
            _number(r.get("bits_per_connection"), ".2f"),
            _number(r.get("bits_per_synapse"), ".2f"),
            _number(r.get("write_s"), ".1f"),
            _number(r.get("read_s"), ".1f"),
            _number(r.get("peak_bytes"), ".0f", 1e-6),
            "evet" if r.get("roundtrip_ok") is True else ("hayır" if r.get("roundtrip_ok") is False else MISSING),
        ])
    compress = _ok(records, "compress")
    if compress:
        best = min(compress, key=lambda r: r["size_bytes"])
        verified = _latest(records, "verify", block_size=best.get("block_size"), compressor=best.get("compressor"))
        write = None
        if isinstance(best.get("order_s"), (int, float)) and isinstance(best.get("write_s"), (int, float)):
            write = best["order_s"] + best["write_s"]
        rows.append([
            f"imc (B={best.get('block_size')}, {best.get('compressor')})",
            _number(best.get("size_bytes"), ".2f", 1e-6),
            _number(best.get("bits_per_connection"), ".2f"),
            _number(best.get("bits_per_synapse"), ".2f"),
            _number(write, ".1f"),
            _number(verified.get("read_s") if verified else None, ".1f"),
            _number(best.get("peak_bytes"), ".0f", 1e-6),
            MISSING if verified is None else ("evet" if verified.get("ok") else "hayır"),
        ])
    else:
        rows.append(["imc"] + [MISSING] * 7)
    return [
        "## Rakiplerle karşılaştırma",
        "",
        "Aynı bilgi: nöron kimlik listesi + pre, post, count, sign. Yazma süresi yüklemeyi içermez; "
        "imc için sıralama + yazma süresidir. imc satırı, ölçülen en küçük dosyadır.",
        "",
        *_table(
            ["Biçim", "Boyut (MB)", "bit/bağlantı", "bit/sinaps", "yazma (s)", "okuma (s)",
             "tepe bellek (MB)", "birebir geri okundu"],
            rows,
        ),
        "",
    ]


def _grid_rows(records):
    sizes = sorted(set(GRID_BLOCK_SIZES) | {r["block_size"] for r in records if isinstance(r.get("block_size"), int)})
    rows, verdicts = [], []
    for b in sizes:
        for comp in GRID_COMPRESSORS:
            c = _latest(records, "compress", block_size=b, compressor=comp)
            q = _latest(records, "query", block_size=b, compressor=comp)
            v = _latest(records, "verify", block_size=b, compressor=comp)
            size_bytes = c["size_bytes"] if c else (q.get("size_bytes") if q else None)
            size_ok = None if size_bytes is None else size_bytes <= SIZE_TARGET_BYTES
            median_ok = None if q is None else q["median_s"] < MEDIAN_TARGET_SECONDS
            verdicts.append((b, comp, size_ok, median_ok))
            opens = q.get("open_s") if q else None
            rows.append([
                str(b),
                comp,
                _number(size_bytes, ".2f", 1e-6),
                _number(c.get("bits_per_synapse") if c else None, ".2f"),
                _mark(size_ok),
                _number(opens[0] if opens else None, ".0f", 1e3),
                _number(q.get("median_s") if q else None, ".1f", 1e3),
                _number(q.get("p95_s") if q else None, ".1f", 1e3),
                _mark(median_ok),
                _number(q.get("peak_after_open_bytes") if q else None, ".0f", 1e-6),
                _number(q.get("peak_bytes") if q else None, ".0f", 1e-6),
                _number(c.get("peak_bytes") if c else None, ".0f", 1e-6),
                _number(v.get("read_s") if v else None, ".1f"),
                MISSING if v is None else ("evet" if v.get("ok") else "hayır"),
            ])
    return rows, verdicts


def _grid_section(records):
    rows, verdicts = _grid_rows(records)
    lines = [
        "## Izgara (side-class-type sırası)",
        "",
        *_table(
            ["B", "sıkıştırıcı", "boyut (MB)", "bit/sinaps", "≤ 21 MB", "açılış (ms)", "medyan (ms)",
             "p95 (ms)", "< 50 ms", "tepe bellek açılış (MB)", "tepe bellek sorgu (MB)",
             "tepe bellek sıkıştırma (MB)", "açma (s)", "doğrulandı"],
            rows,
        ),
        "",
        "## Hedefler",
        "",
    ]

    def names(select):
        found = [f"B={b} {comp}" for b, comp, s, m in verdicts if select(s, m)]
        return ", ".join(found) if found else "yok"

    lines += [
        f"- Dosya ≤ 21 MB (21.000.000 bayt) tutan: {names(lambda s, m: s is True)}",
        f"- Dosya ≤ 21 MB tutmayan: {names(lambda s, m: s is False)}",
        f"- Medyan sorgu < 50 ms tutan: {names(lambda s, m: m is True)}",
        f"- Medyan sorgu < 50 ms tutmayan: {names(lambda s, m: m is False)}",
        f"- Dosya hedefi için {MISSING}: {names(lambda s, m: s is None)}",
        f"- Sorgu hedefi için {MISSING}: {names(lambda s, m: m is None)}",
        "",
    ]
    return lines


def _verify_section(records):
    rows = []
    for r in _ok(records, "verify"):
        rows.append([
            _text(r.get("block_size")), _text(r.get("compressor")),
            "evet" if r.get("ok") else "hayır",
            _number(r.get("read_s"), ".1f"), _number(r.get("load_s"), ".1f"),
            _number(r.get("peak_bytes"), ".0f", 1e-6), _text(r.get("problem") or "-"),
        ])
    lines = ["## Doğrulama (dosya ↔ kaynak tablolar)", ""]
    if not rows:
        return lines + [f"Doğrulama kaydı yok: {MISSING}.", ""]
    return lines + _table(
        ["B", "sıkıştırıcı", "birebir aynı", "okuma (s)", "kaynak yükleme (s)", "tepe bellek (MB)", "sorun"],
        rows,
    ) + [""]


def _real_tests_section(records):
    lines = ["## Gerçek veri testleri (pytest -m real)", ""]
    runs = _ok(records, "real-tests")
    if not runs:
        return lines + [f"Gerçek veri testi kaydı yok: {MISSING}.", ""]
    run = runs[-1]
    lines += [
        f"Kod sürümü: `{_text(run.get('commit'))}`. Her test ayrı bir `pytest` çalıştırmasıyla, ön planda ve tek tek "
        "çalıştırıldı. Bu satırlar test çıktılarından alınmış tek çalıştırma kayıtlarıdır; imc bench ölçümü değildir "
        "ve yukarıdaki tablolarla aynı yöntemle üretilmedi.",
        "",
    ]
    rows = [
        [f"`{t.get('id', MISSING)}`", "geçti" if t.get("passed") else "başarısız", _text(t.get("output"))]
        for t in run.get("tests", [])
    ]
    return lines + _table(["Test", "Sonuç", "Test çıktısı"], rows) + [""]


METHOD_NOTES = [
    "## Yöntem notları",
    "",
    "- Her ölçüm ayrı bir süreçte, ön planda ve tek tek çalıştırıldı; tepe bellek o sürecin işletim sistemi "
    "tepe çalışma kümesidir (Windows: `PeakWorkingSetSize`).",
    "- Sorgu ölçümü: açılış süresi ayrı (ilk açılış ve sonraki iki açılış); sonra tohum 0 ile seçilen "
    "rastgele nöronlar için `neighbors` çağrılarının her biri ayrı zamanlanır. Medyan ve p95 `numpy.percentile` "
    "(doğrusal) ile hesaplanır.",
    "- Dosya önbelleğinin durumu denetlenmedi; ölçümler sıcak ya da soğuk önbellekle yapılmış olabilir. "
    "Soğuk önbellek ölçümü ayrıca yapılmadı.",
    "- Rakip ölçümleri tasarımı: kenarlar (pre, post) sıralı; pre/post/count int32, sign int8. Parquet için "
    "zstd seviye 19, gzip CSV için seviye 9, scipy npz için `save_npz(compressed=True)` (zlib varsayılanı). "
    "Bir rakip ölçüldüğünde geri okunup kaynakla birebir karşılaştırılır ve sonuç tabloda "
    "\"birebir geri okundu\" sütununda görünür.",
    f"- \"{MISSING}\": bu ortamda o ölçüm yapılmadı ya da yapılamadı; tahmin yazılmadı.",
    "- Ağır aşamalar (compress, competitors, verify) boş bellek yetersizse hiç başlatılmaz ve kayıt "
    "bırakmaz; ilgili hücreler bu yüzden \"" + MISSING + "\" kalır.",
    "- Izgara tablosunda boyut, `compress` kaydı yoksa sorgu kaydındaki ölçülmüş dosya boyutundan alınır; "
    "bit/sinaps için sinaps sayısı gerektiğinden o hücre `compress` kaydı olmadan boş kalır.",
    "",
]


def render(records) -> str:
    lines = [
        "# imc ölçüm sonuçları",
        "",
        "Bu dosya `imc bench --report` ile `bench/results.jsonl` kaydından üretilir, elle düzenlenmez. "
        f"Her sayı bir ölçüm kaydından gelir; kayıt yoksa \"{MISSING}\" yazılır.",
        "",
    ]
    for section in (
        _environment_section, _data_section, _competitor_section, _grid_section,
        _verify_section, _real_tests_section,
    ):
        lines += section(records)
    lines += METHOD_NOTES
    return "\n".join(lines).rstrip() + "\n"


def write(results_path, out_path) -> None:
    from imc.bench import ResultStore

    text = render(ResultStore(results_path).records())
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
