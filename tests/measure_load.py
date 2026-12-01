"""Peak memory of loading (and compressing) a connection table, in a fresh process.

Usage: python measure_load.py MODE FOLDER   with MODE in
  load-original  the frozen pre-optimisation loader (tests/oracle.py)
  load-new       imc.io.read_connections
  compress       the bench compress worker (load + order + write), order "original"
FOLDER holds conn.parquet and neurons.csv. Prints JSON with the process peak working
set increase over the state after imports and reading the neuron list.
"""
import json
import sys
from pathlib import Path


def main(mode, folder):
    from imc.bench import peak_memory, run_task
    from imc.io import read_connections, read_neurons

    folder = Path(folder)
    conn, neurons = folder / "conn.parquet", folder / "neurons.csv"
    if mode == "compress":
        result = run_task({
            "kind": "compress", "conn": str(conn), "neurons": str(neurons), "annotations": None,
            "order": "original", "block_size": 1024, "compressor": "lzma",
            "out": str(folder / "measure.imc"), "file": "measure.imc",
        })
        baseline, peak, edges = result["baseline_bytes"], result["peak_bytes"], result["n_connections"]
    else:
        ids = read_neurons(neurons)
        baseline = peak_memory()
        if mode == "load-original":
            import oracle

            df = oracle.original_read_connections(conn, ids)
        else:
            df = read_connections(conn, ids)
        peak, edges = peak_memory(), len(df)
    print(json.dumps({"mode": mode, "edges": edges, "increment_bytes": peak - baseline}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
