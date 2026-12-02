import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import imc
from imc import format as imc_format
from imc.compare import first_array_difference, first_difference
from imc.errors import FormatError, ImcError, InputError
from imc.io import load
from imc.order import ANNOTATION_ORDERS, ORDERS, compute_order, read_annotations

MISSING = "ölçülmedi"
STAGES = ("info-query", "compress", "query", "competitors", "verify")
DEFAULT_BLOCK_SIZES = (256, 1024, 4096, 16384)
COMPRESSORS = tuple(imc_format.COMPRESSORS)
COMPRESSOR_NAMES = {code: name for name, code in imc_format.COMPRESSORS.items()}
COMPETITORS = ("parquet-zstd", "gzip-csv", "scipy-npz")
BENCH_ORDER = "side-class-type"
DEFAULT_QUERIES = 1000
QUERY_SEED = 0
GIB = 1024**3
GUESS_FREE_GB = {"compress": 2.0, "competitor": 3.5, "verify": 4.5}
SAFETY_FACTOR = 1.3
HEAVY_KINDS = tuple(GUESS_FREE_GB)
DEFAULT_TIMEOUT = 1800


class BenchError(ImcError):
    pass


class WorkerError(BenchError):
    pass


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


class ResultStore:
    def __init__(self, path):
        self.path = Path(path)

    def append(self, record):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, default=_json_default) + "\n"
        prefix = b""
        if self.path.exists() and self.path.stat().st_size:
            with open(self.path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    prefix = b"\n"
        with open(self.path, "ab") as f:
            f.write(prefix + line.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())

    def records(self):
        if not self.path.exists():
            return []
        found = []
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                found.append(record)
        return found

    def latest_ok(self, key):
        for record in reversed(self.records()):
            if record.get("key") == key and record.get("status") == "ok":
                return record
        return None


def memory_status():
    if sys.platform == "win32":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("total_phys", ctypes.c_ulonglong),
                ("avail_phys", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong),
                ("avail_page", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("avail_virtual", ctypes.c_ulonglong),
                ("avail_extended", ctypes.c_ulonglong),
            ]

        status = Status()
        status.length = ctypes.sizeof(status)
        if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed")
        return {"total": int(status.total_phys), "available": int(status.avail_phys)}
    try:
        values = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            name, _, rest = line.partition(":")
            values[name] = int(rest.split()[0]) * 1024
        return {"total": values["MemTotal"], "available": values["MemAvailable"]}
    except (OSError, KeyError, ValueError):
        return None


def peak_memory():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32")
        psapi = ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(Counters),
            wintypes.DWORD,
        ]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            raise OSError("GetProcessMemoryInfo failed")
        return int(counters.PeakWorkingSetSize)
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _cpu_name():
    if sys.platform == "win32":
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        )
        with key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor()


def _git(*args):
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, timeout=15, check=True
    )
    return done.stdout.strip()


def environment():
    def probe(function):
        try:
            value = function()
        except Exception:
            return MISSING
        return MISSING if value in (None, "") else value

    import pyarrow
    import scipy
    import zstandard

    env = {
        "cpu": probe(_cpu_name),
        "cores": probe(os.cpu_count),
        "ram_total_bytes": probe(lambda: memory_status()["total"]),
        "os": probe(platform.platform),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__,
        "scipy": scipy.__version__,
        "zstandard": zstandard.__version__,
        "imc": imc.__version__,
        "git_commit": probe(lambda: _git("rev-parse", "HEAD")),
        "git_dirty": probe(lambda: bool(_git("status", "--porcelain"))),
    }
    stable = {k: v for k, v in env.items() if k not in ("git_commit", "git_dirty")}
    env["env_id"] = hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()[:12]
    return env


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(paths):
    files = {}
    for name, path in paths.items():
        if path is not None:
            files[name] = {"size": Path(path).stat().st_size, "sha256": sha256_file(path)}
    combined = json.dumps(files, sort_keys=True).encode()
    return {"id": hashlib.sha256(combined).hexdigest()[:12], "files": files}


def required_free_bytes(kind, records, override_gb):
    if override_gb is not None:
        return int(override_gb * GIB)
    peaks = [
        r["peak_bytes"]
        for r in records
        if r.get("kind") == kind
        and r.get("status") == "ok"
        and isinstance(r.get("peak_bytes"), (int, float))
    ]
    if peaks:
        return int(SAFETY_FACTOR * max(peaks))
    return int(GUESS_FREE_GB[kind] * GIB)


def _requirement_text(kind, records, override_gb):
    if override_gb is not None:
        return "set by --min-free-gb"
    if any(
        r.get("kind") == kind and r.get("status") == "ok" and "peak_bytes" in r for r in records
    ):
        return f"{SAFETY_FACTOR} x measured peak of earlier {kind} runs"
    return "estimate, not measured"


def _check_memory(kind, records, override_gb):
    required = required_free_bytes(kind, records, override_gb)
    try:
        status = memory_status()
    except Exception as exc:
        status = None
        reason = f" ({exc})"
    else:
        reason = ""
    how = _requirement_text(kind, records, override_gb)
    if status is None:
        if override_gb is None:
            raise BenchError(
                f"cannot read the system memory{reason}; pass --min-free-gb 0 to run anyway"
            )
        return
    if status["available"] < required:
        raise BenchError(
            f"not enough free memory for {kind}: {status['available'] / GIB:.1f} GiB available, "
            f"{required / GIB:.1f} GiB required ({how}); close other programs and run again"
        )
    print(
        f"memory: {status['available'] / GIB:.1f} GiB available, "
        f"{required / GIB:.1f} GiB required ({how})"
    )


def summarize(times):
    values = np.asarray(times, dtype=float)
    return {
        "median_s": float(np.percentile(values, 50)),
        "p95_s": float(np.percentile(values, 95)),
        "max_s": float(values.max()),
    }


def _parse_block_sizes(text):
    try:
        sizes = tuple(int(part) for part in text.split(","))
    except ValueError:
        raise InputError(f"--block-sizes expects comma-separated integers, got {text!r}") from None
    if not sizes or any(size < 1 for size in sizes):
        raise InputError(f"--block-sizes values must be at least 1, got {text!r}")
    return sizes


def _parse_only(text):
    if text is None:
        return None
    selected = set()
    for part in text.split(","):
        if part in COMPETITORS:
            selected.add(part)
            continue
        size, _, compressor = part.partition(":")
        if not size.isdigit() or compressor not in COMPRESSORS:
            raise InputError(
                f"--only expects B:COMPRESSOR pairs such as 1024:lzma or competitor names "
                f"{COMPETITORS}, got {part!r}"
            )
        selected.add((int(size), compressor))
    return selected


def _grid_files(work_dir, block_sizes):
    return {
        (b, c): Path(work_dir) / f"imc_B{b}_{c}.imc" for b in block_sizes for c in COMPRESSORS
    }


def _file_info(path):
    sha = sha256_file(path)
    try:
        with open(path, "rb") as f:
            header = imc_format.read_header(f)
        return sha, header.block_size, COMPRESSOR_NAMES[header.compressor]
    except FormatError:
        return sha, None, None


def _measured_files(work_dir, block_sizes, files, only):
    """(label, path, block_size, compressor, sha256 or None) for every file to measure."""
    entries, seen = [], set()
    for (b, c), path in _grid_files(work_dir, block_sizes).items():
        if only is not None and (b, c) not in only:
            continue
        if path.exists():
            sha, _, _ = _file_info(path)
            if sha not in seen:
                seen.add(sha)
                entries.append((f"B={b} {c}", path, b, c, sha))
        else:
            entries.append((f"B={b} {c}", path, b, c, None))
    for extra in files:
        path = Path(extra)
        if not path.exists():
            raise InputError(f"--file {extra}: no such file")
        sha, b, c = _file_info(path)
        if only is not None and (b, c) not in only:
            continue
        if sha not in seen:
            seen.add(sha)
            entries.append((f"B={b} {c} ({path.name})", path, b, c, sha))
    return entries


def build_tasks(
    stage,
    *,
    conn,
    neurons,
    annotations,
    work_dir,
    block_sizes,
    files,
    fp_id,
    n_queries,
    only,
    order=BENCH_ORDER,
):
    work_dir = Path(work_dir)
    pairs = {o for o in only if isinstance(o, tuple)} or None if only is not None else None
    names = {o for o in only if isinstance(o, str)} or None if only is not None else None
    only = pairs
    tasks = []

    if stage == "compress":
        for b in block_sizes:
            for c in COMPRESSORS:
                if only is not None and (b, c) not in only:
                    continue
                name = f"imc_B{b}_{c}.imc"
                tasks.append({
                    "kind": "compress", "heavy": True, "label": f"B={b} {c}",
                    "key": f"compress|{order}|B={b}|{c}|src={fp_id}",
                    "conn": str(conn), "neurons": str(neurons),
                    "annotations": None if annotations is None else str(annotations),
                    "order": order, "block_size": b, "compressor": c,
                    "out": str(work_dir / name), "file": name,
                })
    elif stage == "competitors":
        for name in COMPETITORS:
            if names is not None and name not in names:
                continue
            tasks.append({
                "kind": "competitor", "heavy": True, "label": name, "name": name,
                "key": f"competitor|{name}|src={fp_id}",
                "conn": str(conn), "neurons": str(neurons),
                "folder_path": str(work_dir / "competitors" / name),
                "folder": f"competitors/{name}",
            })
    elif stage in ("query", "verify", "info-query"):
        if stage == "info-query":
            if not files:
                raise InputError("stage info-query needs at least one --file")
            entries = _measured_files(work_dir, (), files, only)
        else:
            entries = _measured_files(work_dir, block_sizes, files, only)
        for label, path, b, c, sha in entries:
            if sha is None:
                tasks.append({
                    "kind": stage if stage != "info-query" else "query", "heavy": stage == "verify",
                    "label": label, "key": None, "blocked": "needs compress",
                })
                continue
            common = {"label": label, "path": str(path), "block_size": b, "compressor": c,
                      "sha256": sha}
            if stage == "info-query":
                tasks.append({"kind": "smoke", "heavy": False, "key": f"smoke|file={sha[:16]}",
                              **common})
            if stage in ("query", "info-query"):
                tasks.append({"kind": "query", "heavy": False, "n_queries": n_queries,
                              "key": f"query|file={sha[:16]}|n={n_queries}", **common})
            else:
                tasks.append({"kind": "verify", "heavy": True, "conn": str(conn),
                              "neurons": str(neurons),
                              "key": f"verify|file={sha[:16]}|src={fp_id}", **common})
    else:
        raise InputError(f"unknown stage {stage!r}")
    return tasks


def _edge_arrays(df):
    return {
        "pre": df["Presynaptic_Index"].to_numpy(),
        "post": df["Postsynaptic_Index"].to_numpy(),
        "count": df["Connectivity"].to_numpy(),
        "sign": df["Excitatory"].to_numpy(),
    }


def _compress_worker(task):
    baseline = peak_memory()
    start = time.perf_counter()
    ids, df = load(task["conn"], task["neurons"])
    load_s = time.perf_counter() - start
    after_load = peak_memory()
    connections = len(df)
    synapses = int(df["Connectivity"].sum())
    df = df[["Presynaptic_Index", "Postsynaptic_Index", "Connectivity", "Excitatory"]]

    start = time.perf_counter()
    table = None
    if task["order"] in ANNOTATION_ORDERS:
        table = read_annotations(task["annotations"], ids)
    perm = compute_order(
        task["order"],
        df["Presynaptic_Index"].to_numpy(),
        df["Postsynaptic_Index"].to_numpy(),
        len(ids),
        table,
    )
    order_s = time.perf_counter() - start

    out = Path(task["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    imc_format.write(
        out, ids, df, perm, ORDERS.index(task["order"]), task["block_size"], task["compressor"]
    )
    write_s = time.perf_counter() - start
    peak = peak_memory()

    size = out.stat().st_size
    return {
        "file": task["file"], "block_size": task["block_size"], "compressor": task["compressor"],
        "order": task["order"], "size_bytes": size, "sha256": sha256_file(out),
        "n_neurons": len(ids), "n_connections": connections, "n_synapses": synapses,
        "bits_per_connection": 8 * size / connections if connections else None,
        "bits_per_synapse": 8 * size / synapses if synapses else None,
        "load_s": load_s, "order_s": order_s, "write_s": write_s,
        "baseline_bytes": baseline, "peak_after_load_bytes": after_load, "peak_bytes": peak,
    }


def _write_parquet_zstd(folder, ids, edges, n):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table(edges), folder / "edges.parquet", compression="zstd", compression_level=19)
    pq.write_table(
        pa.table({"root_id": ids}), folder / "ids.parquet", compression="zstd", compression_level=19
    )


def _read_parquet_zstd(folder, n):
    import pyarrow.parquet as pq

    table = pq.read_table(folder / "edges.parquet")
    edges = {name: table.column(name).to_numpy() for name in ("pre", "post", "count", "sign")}
    ids = pq.read_table(folder / "ids.parquet").column("root_id").to_numpy()
    return ids, edges


def _write_gzip_csv(folder, ids, edges, n):
    gzip9 = {"method": "gzip", "compresslevel": 9}
    pd.DataFrame(edges).to_csv(folder / "edges.csv.gz", index=False, compression=gzip9)
    pd.DataFrame({"root_id": ids}).to_csv(folder / "ids.csv.gz", index=False, compression=gzip9)


def _read_gzip_csv(folder, n):
    table = pd.read_csv(folder / "edges.csv.gz")
    edges = {name: table[name].to_numpy() for name in ("pre", "post", "count", "sign")}
    ids = pd.read_csv(folder / "ids.csv.gz")["root_id"].to_numpy()
    return ids, edges


def _write_scipy_npz(folder, ids, edges, n):
    import scipy.sparse as sp

    indptr = np.r_[0, np.cumsum(np.bincount(edges["pre"], minlength=n))].astype(np.int64)
    data = (edges["sign"].astype(np.int32) * edges["count"]).astype(np.int32)
    matrix = sp.csr_matrix((data, edges["post"], indptr), shape=(n, n))
    sp.save_npz(folder / "matrix.npz", matrix, compressed=True)
    np.savez_compressed(folder / "ids.npz", root_id=ids)


def _read_scipy_npz(folder, n):
    import scipy.sparse as sp

    matrix = sp.load_npz(folder / "matrix.npz")
    ids = np.load(folder / "ids.npz")["root_id"]
    edges = {
        "pre": np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr)),
        "post": matrix.indices,
        "count": np.abs(matrix.data),
        "sign": np.sign(matrix.data),
    }
    return ids, edges


COMPETITOR_IO = {
    "parquet-zstd": (_write_parquet_zstd, _read_parquet_zstd),
    "gzip-csv": (_write_gzip_csv, _read_gzip_csv),
    "scipy-npz": (_write_scipy_npz, _read_scipy_npz),
}


def _competitor_worker(task):
    baseline = peak_memory()
    start = time.perf_counter()
    ids, df = load(task["conn"], task["neurons"])
    load_s = time.perf_counter() - start
    after_load = peak_memory()

    source = _edge_arrays(df)
    edges = {
        "pre": source["pre"].astype(np.int32),
        "post": source["post"].astype(np.int32),
        "count": source["count"].astype(np.int32),
        "sign": source["sign"].astype(np.int8),
    }
    folder = Path(task["folder_path"])
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.iterdir():
        old.unlink()
    write, read = COMPETITOR_IO[task["name"]]

    start = time.perf_counter()
    write(folder, ids, edges, len(ids))
    write_s = time.perf_counter() - start
    del edges
    start = time.perf_counter()
    back_ids, back_edges = read(folder, len(ids))
    read_s = time.perf_counter() - start
    peak = peak_memory()

    problem = first_array_difference(
        {"ids": ids, **source}, {"ids": back_ids, **back_edges}
    )
    files = {p.name: p.stat().st_size for p in sorted(folder.iterdir())}
    size = sum(files.values())
    connections = len(df)
    synapses = int(df["Connectivity"].sum())
    return {
        "name": task["name"], "folder": task["folder"], "files": files, "size_bytes": size,
        "n_neurons": len(ids), "n_connections": connections, "n_synapses": synapses,
        "bits_per_connection": 8 * size / connections if connections else None,
        "bits_per_synapse": 8 * size / synapses if synapses else None,
        "load_s": load_s, "write_s": write_s, "read_s": read_s,
        "roundtrip_ok": problem is None, "problem": problem,
        "baseline_bytes": baseline, "peak_after_load_bytes": after_load, "peak_bytes": peak,
    }


def _query_worker(task):
    path = task["path"]
    baseline = peak_memory()
    open_s = []
    start = time.perf_counter()
    graph = imc.open(path)
    open_s.append(time.perf_counter() - start)
    after_open = peak_memory()
    graph.close()
    for _ in range(2):
        start = time.perf_counter()
        graph = imc.open(path)
        open_s.append(time.perf_counter() - start)
        graph.close()

    with imc.open(path) as graph:
        ids = graph._container.ids
        header = graph._container.header
        rng = np.random.default_rng(QUERY_SEED)
        count = min(task["n_queries"], len(ids))
        sample = ids[rng.choice(len(ids), size=count, replace=False)]
        times = []
        for root_id in sample:
            start = time.perf_counter()
            graph.neighbors(int(root_id))
            times.append(time.perf_counter() - start)
    peak = peak_memory()
    return {
        "sha256": task["sha256"], "size_bytes": Path(path).stat().st_size,
        "block_size": header.block_size,
        "compressor": COMPRESSOR_NAMES[header.compressor],
        "order": ORDERS[header.order], "n_neurons": header.n, "n_connections": header.e,
        "open_s": open_s, "n_queries": count, "seed": QUERY_SEED, **summarize(times),
        "baseline_bytes": baseline, "peak_after_open_bytes": after_open, "peak_bytes": peak,
    }


def _verify_worker(task):
    baseline = peak_memory()
    common = {"sha256": task["sha256"], "block_size": task["block_size"],
              "compressor": task["compressor"]}
    start = time.perf_counter()
    try:
        _, file_ids, file_df = imc_format.read(task["path"])
    except FormatError as exc:
        return {
            **common, "ok": False, "problem": f"file is damaged: {exc}",
            "read_s": time.perf_counter() - start, "load_s": None, "compare_s": None,
            "baseline_bytes": baseline, "peak_after_read_bytes": peak_memory(),
            "peak_bytes": peak_memory(),
        }
    read_s = time.perf_counter() - start
    after_read = peak_memory()

    start = time.perf_counter()
    ids, df = load(task["conn"], task["neurons"])
    load_s = time.perf_counter() - start
    start = time.perf_counter()
    problem = first_difference(file_ids, file_df, ids, df)
    compare_s = time.perf_counter() - start
    return {
        **common, "ok": problem is None, "problem": problem, "read_s": read_s,
        "load_s": load_s, "compare_s": compare_s, "baseline_bytes": baseline,
        "peak_after_read_bytes": after_read, "peak_bytes": peak_memory(),
    }


def _smoke_worker(task):
    path = task["path"]
    with open(path, "rb") as f:
        container = imc_format.read_container(f)
    root_id = int(container.ids[int(np.argmax(container.degree))])

    def cli(*args):
        start = time.perf_counter()
        done = subprocess.run(
            [sys.executable, "-m", "imc.cli", *args], capture_output=True, text=True
        )
        return done.returncode, time.perf_counter() - start

    info_exit, info_s = cli("info", path)
    query_exit, query_s = cli("query", path, str(root_id), "--top", "5")
    return {
        "sha256": task["sha256"], "root_id": root_id, "info_exit": info_exit, "info_s": info_s,
        "query_exit": query_exit, "query_s": query_s,
    }


WORKERS = {
    "compress": _compress_worker,
    "competitor": _competitor_worker,
    "query": _query_worker,
    "verify": _verify_worker,
    "smoke": _smoke_worker,
}


def run_task(task):
    result = WORKERS[task["kind"]](task)
    result["pid"] = os.getpid()
    return result


def spawn_worker(task, timeout):
    try:
        done = subprocess.run(
            [sys.executable, "-m", "imc.bench", "worker", json.dumps(task)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise WorkerError(f"worker timed out after {timeout} s") from exc
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    tail = " ".join(done.stderr.split())[-300:]
    if not lines:
        raise WorkerError(f"worker exited with code {done.returncode} without a result: {tail}")
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError:
        raise WorkerError(f"worker exited with code {done.returncode}, unreadable output: {tail}") from None
    if "error" in payload:
        raise WorkerError(payload["error"])
    if done.returncode != 0:
        raise WorkerError(f"worker exited with code {done.returncode}: {tail}")
    return payload["result"]


def worker_main(argv):
    try:
        result = run_task(json.loads(argv[0]))
        print(json.dumps({"result": result}, default=_json_default))
        return 0
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1


def _is_done(task, store):
    record = store.latest_ok(task["key"])
    if record is None:
        return False
    if task["kind"] == "compress":
        out = Path(task["out"])
        return out.exists() and sha256_file(out) == record.get("sha256")
    return True


def _task_summary(task, result):
    kind = task["kind"]
    mb = lambda value: f"{value / 1e6:.0f} MB"  # noqa: E731
    if kind in ("compress", "competitor"):
        text = (
            f"{result['size_bytes'] / 1e6:.2f} MB, {result['bits_per_synapse']:.2f} bit/synapse, "
            f"load {result['load_s']:.0f} s, peak {mb(result['peak_bytes'])}"
        )
        if kind == "competitor":
            text += f", round trip {'identical' if result['roundtrip_ok'] else 'DIFFERS'}"
        return text
    if kind == "query":
        return (
            f"open {result['open_s'][0] * 1e3:.0f} ms, median {result['median_s'] * 1e3:.1f} ms, "
            f"p95 {result['p95_s'] * 1e3:.1f} ms, peak {mb(result['peak_bytes'])}"
        )
    if kind == "verify":
        return (
            ("identical" if result["ok"] else f"NOT identical: {result['problem']}")
            + f", peak {mb(result['peak_bytes'])}"
        )
    return f"info exit {result['info_exit']}, query exit {result['query_exit']}"


def _plan_lines(stage_tasks, store):
    lines = []
    for tasks in stage_tasks:
        for task in tasks:
            if task.get("blocked"):
                status = f"blocked: {task['blocked']}"
            else:
                status = "done" if _is_done(task, store) else "pending"
            weight = "heavy" if task["heavy"] else "light"
            lines.append(f"{task['kind']:<10} {task['label']:<28} {weight:<6} {status}")
    return lines


def _resolve(args):
    options = {
        "block_sizes": _parse_block_sizes(args.block_sizes),
        "only": _parse_only(args.only),
        "work_dir": Path(args.work_dir) if args.work_dir else Path(tempfile.gettempdir()) / "imc-bench",
        "results": Path(args.results),
    }
    return options


def _source_fingerprint(args, needs_sources):
    if not needs_sources:
        return {"id": "none", "files": {}}
    if args.conn is None or args.neurons is None:
        raise InputError("CONN and NEURONS are required for this stage")
    return fingerprint(
        {"conn": args.conn, "neurons": args.neurons, "annotations": args.annotations}
    )


def run(args):
    from imc import report

    if args.report:
        report.write(args.results, args.report_out)
        print(f"wrote {args.report_out}")
        return 0

    options = _resolve(args)
    stage = args.stage
    if stage == "compress" and args.annotations is None:
        raise InputError(f"stage compress needs --annotations (order {BENCH_ORDER})")
    needs_sources = stage in (None, "compress", "competitors", "verify")
    fp = _source_fingerprint(args, needs_sources)
    store = ResultStore(options["results"])

    def tasks_for(name):
        return build_tasks(
            name, conn=args.conn, neurons=args.neurons, annotations=args.annotations,
            work_dir=options["work_dir"], block_sizes=options["block_sizes"], files=args.file,
            fp_id=fp["id"], n_queries=args.n_queries, only=options["only"],
        )

    if stage is None:
        names = (["info-query"] if args.file else []) + ["compress", "query", "competitors", "verify"]
        try:
            status = memory_status()
        except Exception:
            status = None
        if status:
            print(
                f"memory: {status['available'] / GIB:.1f} GiB available of {status['total'] / GIB:.1f} GiB"
            )
        for line in _plan_lines([tasks_for(n) for n in names], store):
            print(line)
        return 0

    tasks = tasks_for(stage)
    ready = [t for t in tasks if not t.get("blocked")]
    if not ready:
        raise InputError(
            f"nothing to measure for stage {stage}: no .imc files in {options['work_dir']}; "
            "run --stage compress first"
        )
    pending = [t for t in ready if not _is_done(t, store)]
    print(f"stage {stage}: {len(pending)} pending, {len(ready) - len(pending)} done")

    env = None
    verify_failed = False
    for task in pending:
        if task["heavy"]:
            _check_memory(task["kind"], store.records(), args.min_free_gb)
        if env is None:
            env = environment()
            if not any(
                r.get("kind") == "environment" and r.get("env_id") == env["env_id"]
                and r.get("data_id") == fp["id"]
                for r in store.records()
            ):
                store.append({
                    "kind": "environment", "status": "ok", "time": _now(), **env,
                    "data_id": fp["id"], "data": fp["files"],
                })
        print(f"{task['kind']} {task['label']}: running ...", flush=True)
        base = {
            "kind": task["kind"], "key": task["key"], "label": task["label"], "time": _now(),
            "env_id": env["env_id"], "commit": env["git_commit"],
        }
        try:
            result = spawn_worker(task, args.task_timeout)
        except WorkerError as exc:
            store.append({**base, "status": "failed", "error": str(exc)})
            raise BenchError(f"{task['kind']} {task['label']}: {exc}") from exc
        store.append({**base, "status": "ok", **result})
        print(f"{task['kind']} {task['label']}: {_task_summary(task, result)}", flush=True)
        if task["kind"] in HEAVY_KINDS:
            needed = required_free_bytes(task["kind"], store.records(), args.min_free_gb)
            print(
                f"next required free memory for {task['kind']}: {needed / GIB:.1f} GiB "
                f"({_requirement_text(task['kind'], store.records(), args.min_free_gb)})"
            )
        if task["kind"] == "verify" and not result["ok"]:
            verify_failed = True
    return 1 if verify_failed else 0


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "worker":
        sys.exit(worker_main(sys.argv[2:]))
    sys.exit("usage: python -m imc.bench worker <task-json>")
