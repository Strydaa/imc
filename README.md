# imc

A Python library and command-line tool that losslessly shrinks a connectome connection table and reads
the outputs of a single neuron without decompressing the whole file.

**Status: MVP.** Developed, tested and benchmarked on Windows 11 with Python 3.12.10 (see [Limits](#limits)).
On Python 3.14.6 a clean install, the toy walkthrough below and the synthetic test suite (367 tests) were checked;
the real-data tests and all measurements were run on 3.12 only.
Not published on PyPI; install from source.

Tested with: numpy 2.5.5, pandas 3.1.1, pyarrow 26.0.1, scipy 1.18.1, zstandard 0.25.0.

## Review in five minutes

- **What it is:** a data tool. It losslessly compresses the connection table of an already-mapped connectome and
  answers "what does this neuron connect to?" from the compressed file without loading the rest.
- **What it is not:** imc does not transfer, scan or emulate neurons. It only works on connection tables that already
  exist (here the FlyWire fly brain). It is a data-infrastructure step, nothing more.
- **The result to look at:** the [benchmark table](#benchmarks). The same information takes 19.66 MB with imc
  (default settings) against 44.39 MB as Parquet+zstd, and every file was read back and verified identical.
- **Try it in two minutes:** the [toy walkthrough](#quick-start-on-a-toy-table) needs no data. A clean install and
  every command in it were checked.
- **Check it on the real data:** [reproduce the FlyWire measurements](#reproduce-the-flywire-measurements) with three
  public files (about 136 MB to download, about 2 GB of free memory).
- **Input format caveat:** imc reads the seven-column layout of the `fly-brain` repository's
  `2025_Connectivity_783.parquet`. Tables with other column names, for example other FlyWire export formats, must be
  converted first; there is no importer yet.
- **Known gaps:** see [Limits](#limits).

## Install

```
pip install .
```

For development (adds pytest and hypothesis):

```
uv venv
uv pip install -e ".[dev]"
```

This installs the `imc` command and the `imc` Python package.

## Input

- **Connections**: a Parquet file with the columns `Presynaptic_ID`, `Postsynaptic_ID`, `Presynaptic_Index`,
  `Postsynaptic_Index`, `Connectivity`, `Excitatory` (+1 or -1) and `Excitatory x Connectivity`.
  Other columns are ignored.
- **Neurons**: a CSV whose first column is the `root_id`. The row number is the neuron index.
- **Annotations** (only for the orders `spatial`, `celltype` and `side-class-type`): a TSV such as the FlyWire
  neuron annotations (`root_id`, `side`, `super_class`, `cell_class`, `cell_type`, `hemibrain_type`, soma and
  position coordinates).

Every input is validated and a clear error stops the run: missing columns, nulls, non-integer types,
indices out of range, ids that disagree with the indices and the neuron list, a (pre, post) pair that
occurs twice, `Connectivity < 1`, a sign other than +1/-1 or mixed signs on one presynaptic neuron, a
product column that does not match, and duplicate `root_id` values.

## Quick start on a toy table

Create a small table (no real data is needed):

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
n = 200
ids = 720575940600000000 + rng.permutation(10_000)[:n].astype("int64")
pairs = np.unique(rng.integers(0, n * n, 3_000))  # unique (pre, post) pairs
pre, post = pairs // n, pairs % n
count = rng.integers(1, 30, len(pairs))
sign = rng.choice([-1, 1], n)[pre]  # one sign per presynaptic neuron
pd.DataFrame({
    "Presynaptic_ID": ids[pre], "Postsynaptic_ID": ids[post],
    "Presynaptic_Index": pre, "Postsynaptic_Index": post,
    "Connectivity": count, "Excitatory": sign,
    "Excitatory x Connectivity": sign * count,
}).to_parquet("toy_connections.parquet", index=False)
pd.DataFrame({"root_id": ids}).to_csv("toy_neurons.csv", index=False)
print("example root_id:", ids[pre[0]])
```

Then:

```
$ imc compress toy_connections.parquet toy_neurons.csv -o toy.imc --order rcm
wrote toy.imc: 0.01 MB, 200 neurons, 2878 connections, order rcm, block size 1024, lzma

$ imc info toy.imc
file: toy.imc
format version: 1
compressor: lzma
order: rcm
neurons: 200
connections: 2878
block size: 1024
blocks: 1
file size: 5212 bytes (0.01 MB)
bits per connection: 14.49
note: block CRCs are not checked by 'imc info'; run 'imc verify' to check every block against the source.

$ imc query toy.imc 720575940600003577 --top 5
root_id 720575940600003577: 14 outputs, 193 synapses, sign -1 (showing top 5)
             post_id    count  sign
  720575940600000595       29    -1
  720575940600000927       26    -1
  720575940600002085       25    -1
  720575940600008377       24    -1
  720575940600006728       19    -1

$ imc verify toy.imc toy_connections.parquet toy_neurons.csv
verified: toy.imc is identical to the source (200 neurons, 2878 connections)

$ imc decompress toy.imc -o toy_roundtrip.parquet
wrote toy_roundtrip.parquet: 2878 connections
```

`imc query` accepts `--json` for one JSON object. `imc info` checks only the header, the block index and the
global streams; `imc verify` reads every block, checks its CRC and compares the result with the source tables.

### Commands

| Command | Purpose |
|---|---|
| `imc compress CONN NEURONS -o OUT [--order X] [--annotations F] [--block-size N] [--compressor lzma\|zstd]` | write an `.imc` file (default order `side-class-type`, block size 1024, `lzma`) |
| `imc decompress FILE -o out.parquet` | write the connection table back as Parquet |
| `imc verify FILE CONN NEURONS` | check every block and compare with the source |
| `imc info FILE` | show the header |
| `imc query FILE ROOT_ID [--top 20] [--json]` | list the outputs of one neuron |
| `imc bench CONN NEURONS [--annotations F] [--stage S]` | measure size, speed and memory (see [Benchmarks](#benchmarks)) |

Orders: `original`, `rcm`, `spatial`, `celltype`, `side-class-type`. The default `side-class-type` needs
`--annotations`; without it the command stops with an error.

Exit codes: `0` success; `1` the file is damaged (bad magic, truncated, CRC mismatch) or `imc verify` found
a difference; `2` usage or input error (including an unknown `root_id` or a missing file). Errors print one
line, `imc: error: ...`, and no traceback (set `IMC_DEBUG=1` to get one).

### Python API

```python
import imc

imc.compress("toy_connections.parquet", "toy_neurons.csv", "toy.imc",
             order="rcm", block_size=1024, compressor="lzma")

with imc.open("toy.imc") as g:
    print(g.n_neurons, g.n_connections)
    print(g.neighbors(720575940600003577))   # DataFrame[post_id, count, sign]

table = imc.decompress("toy.imc")            # DataFrame with the seven columns
```

`neighbors` reads only the block that holds the neuron and checks that block's CRC. An unknown id raises
`imc.UnknownIdError`; a damaged file raises `imc.FormatError`.

## What "lossless" means

For every neuron and every connection the seven input columns come back exactly, in the canonical order
(`Presynaptic_Index`, `Postsynaptic_Index`). The following are **not** preserved:

- the original row order,
- Parquet file metadata,
- the pandas index,
- other columns of the neuron CSV (only the `root_id` column is stored).

Writes go to a temporary file that replaces the target only when complete. The same input, settings and
library versions give the same bytes.

## File format (version 1)

A 64-byte header (magic `IMC1`, version, compressor, order, counts, block size, CRC32), global streams (ids,
permutation, out-degrees, signs), independently compressed blocks of `block size` rows (targets as
delta-coded varints, counts), and a block index. Every region has a CRC32. In the test suite, flipping any single
bit of any byte of small files was always detected, and so was every truncation. See section 6 of [Immortality Md.md](Immortality%20Md.md) (the project plan, in Turkish) for the byte layout.

## Benchmarks

Measured on the FlyWire connectome release 783 (138,639 neurons, 15,091,983 connections, 54,492,922
synapses; the source Parquet is 100.80 MB). Full tables, environment and method are in
[bench/RESULTS.md](bench/RESULTS.md); the raw records are in `bench/results.jsonl`.

Same information in every row (neuron id list + pre, post, count, sign), every format read back and
compared with the source:

| Format | Size | bits / synapse |
|---|---|---|
| gzip CSV (level 9) | 65.15 MB | 9.56 |
| scipy npz (CSR + id list) | 49.11 MB | 7.21 |
| Parquet + zstd (level 19) | 44.39 MB | 6.52 |
| **imc** (smallest measured: block size 16384, lzma) | **19.61 MB** | **2.88** |

Default imc settings (block size 1024, lzma): 19.66 MB, 2.89 bits per synapse. One neuron query: median
27.9 ms, p95 58.7 ms; opening the file 144 ms; the reader's peak memory after 1000 queries is 145 MB.
The block size barely changes the file size (19.61 to 19.87 MB with lzma) but strongly changes query speed:

| Block size | median query (lzma / zstd) |
|---|---|
| 256 | 3.9 / 2.0 ms |
| 1024 | 27.9 / 15.4 ms |
| 4096 | 73.5 / 40.8 ms |
| 16384 | 259.8 / 148.3 ms |

The project targets were a file of at most 21 MB and a median query under 50 ms. The size target holds for
all eight settings measured. The query target holds for block sizes 256 and 1024 and for 4096 with zstd; it
does not hold for 4096 with lzma or for 16384. All eight files were verified identical to the source.
Compressing needed a peak of 1277 to 1352 MB and verifying 1992 to 2126 MB of process memory.

Real example of `imc info` (the compressed FlyWire file; no neuron-level data is shown):

```
$ imc info fly_783.imc
file: fly_783.imc
format version: 1
compressor: lzma
order: side-class-type
neurons: 138639
connections: 15091983
block size: 1024
blocks: 136
file size: 19662872 bytes (19.66 MB)
bits per connection: 10.42
note: block CRCs are not checked by 'imc info'; run 'imc verify' to check every block against the source.
```

## Reproduce the FlyWire measurements

You need the three public files below (about 136 MB, not included in this repository), a few minutes, and free memory:
the measured peak was about 1.3 GB for `compress` and about 2.1 GB for `verify`.

```
mkdir data
curl -L -o data/2025_Connectivity_783.parquet https://raw.githubusercontent.com/eonsystemspbc/fly-brain/main/data/2025_Connectivity_783.parquet
curl -L -o data/2025_Completeness_783.csv https://raw.githubusercontent.com/eonsystemspbc/fly-brain/main/data/2025_Completeness_783.csv
curl -L -o data/Supplemental_file1_neuron_annotations.tsv https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv

imc compress data/2025_Connectivity_783.parquet data/2025_Completeness_783.csv -o fly_783.imc --annotations data/Supplemental_file1_neuron_annotations.tsv
imc info fly_783.imc
imc verify fly_783.imc data/2025_Connectivity_783.parquet data/2025_Completeness_783.csv
imc query fly_783.imc ROOT_ID --top 5
```

Use any value from the first column of `2025_Completeness_783.csv` as `ROOT_ID`. `imc info` should print what the
real example above shows, with a file size of 19,662,872 bytes. In our run (the versions listed at the top) the
file's SHA-256 was `6a50a32bedc3816860ac1751cc098f7b90eceb64d4629d97d3c514597fbabf47`. Other library versions may give
different bytes, so `imc verify` is the actual check that the file is identical to the source.

The numbers in this README were measured with `imc bench`, which runs the same compress, query and verify code
as the commands above. To rerun the whole grid, `imc bench` with only the three paths prints the plan and what is done;
`--stage compress`, `query`, `competitors` and `verify` run one stage each, one process per task, and refuse to start
a heavy task when too little memory is free. Results are appended to `bench/results.jsonl`; `imc bench --report` rewrites
`bench/RESULTS.md`.

## Limits

- All measurements and the real-data tests ran on Windows 11 with Python 3.12.10. Python 3.14.6 was tried for a
  clean install, the toy walkthrough and the synthetic test suite. Other systems were not tried.
- Each benchmark value is one run. Repeated runs of the same query benchmark outside `imc bench` gave different
  medians for the same file, and that variation was not measured systematically. The measurements were taken under memory pressure on a machine with 7.3 GiB of
  RAM, so the peak memory figures may understate what is needed. File-cache state was not checked; cold-cache
  timing was not measured. The minimum RAM needed was not determined.
- Only one data set was measured. There is no comparison with WebGraph, no incoming-connection query and no
  in-place update.
- Query speed falls as the block size grows, because a query decompresses one whole block.

## Data and licences

imc does not distribute connectome data and none is included in this repository. Run it on files you have
obtained yourself.

- The [FlyWire guidelines page](https://flywire.ai/guidelines) (read on 2026-12-02) states that FlyWire's public
  release data is made available under licence CC BY-NC 4.0 (non-commercial use), that the latest public release is
  version 783 (a snapshot from October 2023), and points to a citation guide for crediting the data. The
  Dorkenwald et al. 2024 paper is Nature, DOI 10.1038/s41586-024-07558-y. The licence of imc does not change the
  licence of the data: using imc on CC BY-NC data for commercial purposes is your responsibility.
- The measurements used `2025_Connectivity_783.parquet` and `2025_Completeness_783.csv` from the `fly-brain`
  repository (Eon Systems) and `Supplemental_file1_neuron_annotations.tsv` from the `flywire_annotations`
  repository. The `fly-brain` repository declares GPL-2.0-or-later "except where otherwise noted"; whether and how
  that covers its data files, which derive from FlyWire, was not determined here. The `flywire_annotations`
  repository has no licence file; its README asks to cite Schlegel et al. 2024 and Dorkenwald et al. 2024 (and
  further papers for some annotation columns).
- Check all of this yourself before publishing results or redistributing any data.

## Development

```
uv run pytest -m "not real"     # synthetic tests only; two to three minutes in our runs
uv run pytest -m real -s        # needs the real FlyWire files in data/ and a few GB of free memory
```

`data/` is git-ignored and must never be committed. `imc bench` runs each measurement in its own process and
appends each result to `bench/results.jsonl` as soon as it finishes, so an interrupted run resumes where it
stopped; heavy stages refuse to start when too little memory is free (run `imc bench --help`).

Layout: `src/imc` (library and CLI), `tests/`, `bench/` (results), `reference/` (two scripts from the
research prototype, kept for reproducibility; the test suite compares the codec's streams with them; their
authorship and licence are not documented here), `Immortality Md.md` (the plan).

## License

[MIT](LICENSE).
