# imc

Kayıpsız ve sorgulanabilir konektom codec'i. Ayrıntılı plan: `Immortality Md.md`.

## Kurallar
- Kayıpsızlık her şeyden önce gelir.
- Ölçülmemiş sayı yazma.
- Test geçsin diye testi veya hedefi değiştirme.
- data/ asla commit edilmez.
- Biçim değişirse sürüm numarası artar ve `Immortality Md.md` (MVP planı) güncellenir.

## Komutlar
- Kurulum: `uv venv && uv pip install -e ".[dev]"`
- Test: `uv run pytest`
- Gerçek veri testi: `uv run pytest -m real -s` (`data/` içinde FlyWire Parquet + nöron CSV gerekir; yoksa atlanır)
- Ölçüm: `uv run imc bench CONN NEURONS --annotations TSV` yalnız planı ve görev durumunu basar; `--stage info-query|compress|query|competitors|verify` ile tek aşama çalışır, `--report` ile `bench/RESULTS.md` üretilir. Ağır aşamalar (compress, competitors, verify) bellek ister ve gerçek veriyle önce kullanıcıya sorulmadan çalıştırılmaz.
