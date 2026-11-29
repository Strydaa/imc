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
