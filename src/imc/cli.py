import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

import imc
from imc import compare
from imc import format as imc_format
from imc.errors import FormatError, ImcError
from imc.io import load
from imc.order import ORDERS

COMPRESSOR_NAMES = {code: name for name, code in imc_format.COMPRESSORS.items()}
DEFAULT_TOP = 20

INFO_DESCRIPTION = (
    "Show the header of an .imc file.\n\n"
    "Only the header, the block index and the global streams are checked against their\n"
    "CRCs; block CRCs are not checked here. Run 'imc verify' to check every block and\n"
    "compare the file with the source tables."
)
VERIFY_DESCRIPTION = (
    "Read every block of an .imc file (checking each block CRC) and compare the result\n"
    "with the source tables, neuron ids and all seven columns. Exit code 0 if identical,\n"
    "1 if the file is damaged or differs from the source."
)


BENCH_DESCRIPTION = (
    "Measure file size, speed and memory. Every task runs in its own process, in the\n"
    "foreground, one after another, and its result is appended to the results file as soon\n"
    "as it finishes, so an interrupted run resumes where it stopped.\n\n"
    "Without --stage only the plan and the status of every task are printed.\n"
    "Heavy tasks (compress, competitors, verify) refuse to start when too little memory is free.\n"
    "Stages: info-query, compress, query, competitors, verify. --report writes the report."
)


class _Mismatch(Exception):
    pass


def _positive_int(text):
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _fail(message, code):
    if isinstance(message, OSError) and message.filename is not None and message.strerror:
        message = f"{message.strerror}: {message.filename}"
    print(f"imc: error: {' '.join(str(message).split())}", file=sys.stderr)
    return code


def cmd_compress(args):
    imc_format.compress(
        args.conn,
        args.neurons,
        args.output,
        order=args.order,
        annotations=args.annotations,
        block_size=args.block_size,
        compressor=args.compressor,
    )
    with open(args.output, "rb") as f:
        header = imc_format.read_header(f)
    size = Path(args.output).stat().st_size
    print(
        f"wrote {args.output}: {size / 1e6:.2f} MB, {header.n} neurons, {header.e} connections, "
        f"order {ORDERS[header.order]}, block size {header.block_size}, "
        f"{COMPRESSOR_NAMES[header.compressor]}"
    )
    return 0


def cmd_decompress(args):
    df = imc_format.read(args.file)[2]
    out = Path(args.output)
    tmp = Path(str(out) + ".tmp")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    print(f"wrote {out}: {len(df)} connections")
    return 0


def cmd_verify(args):
    _, file_ids, file_df = imc_format.read(args.file)
    ids, df = load(args.conn, args.neurons)
    problem = compare.first_difference(file_ids, file_df, ids, df)
    if problem:
        raise _Mismatch(f"file is intact but does not match the source: {problem}")
    print(
        f"verified: {args.file} is identical to the source "
        f"({len(ids)} neurons, {len(df)} connections)"
    )
    return 0


def cmd_info(args):
    with open(args.file, "rb") as f:
        container = imc_format.read_container(f)
    header = container.header
    size = Path(args.file).stat().st_size
    print(f"file: {args.file}")
    print(f"format version: {imc_format.VERSION}")
    print(f"compressor: {COMPRESSOR_NAMES[header.compressor]}")
    print(f"order: {ORDERS[header.order]}")
    print(f"neurons: {header.n}")
    print(f"connections: {header.e}")
    print(f"block size: {header.block_size}")
    print(f"blocks: {header.n_blocks}")
    print(f"file size: {size} bytes ({size / 1e6:.2f} MB)")
    if header.e:
        print(f"bits per connection: {8 * size / header.e:.2f}")
    print(
        "note: block CRCs are not checked by 'imc info'; "
        "run 'imc verify' to check every block against the source."
    )
    return 0


def cmd_query(args):
    with imc.open(args.file) as graph:
        result = graph.neighbors(args.root_id)
    n_outputs = len(result)
    n_synapses = int(result["count"].sum())
    order = np.argsort(-result["count"].to_numpy(), kind="stable")[: args.top]
    top = result.iloc[order].reset_index(drop=True)
    post_ids = top["post_id"].tolist()
    counts = top["count"].tolist()
    signs = top["sign"].tolist()

    if args.json:
        print(
            json.dumps(
                {
                    "root_id": args.root_id,
                    "n_outputs": n_outputs,
                    "n_synapses": n_synapses,
                    "neighbors": [
                        {"post_id": p, "count": c, "sign": s}
                        for p, c, s in zip(post_ids, counts, signs)
                    ],
                }
            )
        )
        return 0

    line = f"root_id {args.root_id}: {n_outputs} outputs, {n_synapses} synapses"
    if n_outputs:
        line += f", sign {int(result['sign'].iloc[0]):+d}"
    if len(top) < n_outputs:
        line += f" (showing top {len(top)})"
    print(line)
    if n_outputs:
        print(f"{'post_id':>20} {'count':>8} {'sign':>5}")
        for p, c, s in zip(post_ids, counts, signs):
            print(f"{p:>20d} {c:>8d} {s:>+5d}")
    return 0


def cmd_bench(args):
    from imc import bench

    return bench.run(args)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="imc", description="Lossless, queryable connectome codec."
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = commands.add_parser("compress", help="compress a connection table into an .imc file")
    p.add_argument("conn", metavar="CONN", help="connections, Parquet")
    p.add_argument("neurons", metavar="NEURONS", help="neuron list, CSV (first column = root_id)")
    p.add_argument("-o", "--output", required=True, metavar="OUT", help="output .imc file")
    p.add_argument("--order", choices=ORDERS, default="side-class-type")
    p.add_argument("--annotations", help="annotation TSV, required by spatial/celltype/side-class-type")
    p.add_argument("--block-size", type=int, default=1024, metavar="N")
    p.add_argument("--compressor", choices=tuple(imc_format.COMPRESSORS), default="lzma")
    p.set_defaults(func=cmd_compress)

    p = commands.add_parser("decompress", help="write the connection table back as Parquet")
    p.add_argument("file", metavar="FILE")
    p.add_argument("-o", "--output", required=True, metavar="OUT", help="output .parquet file")
    p.set_defaults(func=cmd_decompress)

    p = commands.add_parser(
        "verify",
        help="check every block and compare with the source tables",
        description=VERIFY_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("file", metavar="FILE")
    p.add_argument("conn", metavar="CONN")
    p.add_argument("neurons", metavar="NEURONS")
    p.set_defaults(func=cmd_verify)

    p = commands.add_parser(
        "info",
        help="show the header (block CRCs are not checked; use verify)",
        description=INFO_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("file", metavar="FILE")
    p.set_defaults(func=cmd_info)

    p = commands.add_parser("query", help="list the outputs of one neuron")
    p.add_argument("file", metavar="FILE")
    p.add_argument("root_id", metavar="ROOT_ID", type=int)
    p.add_argument("--top", type=_positive_int, default=DEFAULT_TOP, metavar="N")
    p.add_argument("--json", action="store_true", help="print one JSON object")
    p.set_defaults(func=cmd_query)

    p = commands.add_parser(
        "bench",
        help="measure size, speed and memory, one task per process",
        description=BENCH_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("conn", nargs="?", metavar="CONN")
    p.add_argument("neurons", nargs="?", metavar="NEURONS")
    p.add_argument("--annotations", help="annotation TSV (needed by --stage compress)")
    p.add_argument("--stage", choices=("info-query", "compress", "query", "competitors", "verify"))
    p.add_argument("--report", action="store_true", help="write the report from the results file")
    p.add_argument("--only", metavar="B:COMPRESSOR[,...]", help="restrict grid tasks, e.g. 1024:lzma")
    p.add_argument("--file", action="append", default=[], metavar="IMC", help="extra .imc file to measure")
    p.add_argument("--block-sizes", default="256,1024,4096,16384", metavar="LIST")
    p.add_argument("--work-dir", metavar="DIR", help="where grid files are written (default: temp dir)")
    p.add_argument("--results", default="bench/results.jsonl", metavar="FILE")
    p.add_argument("--report-out", default="bench/RESULTS.md", metavar="FILE")
    p.add_argument("--min-free-gb", type=float, metavar="GIB", help="free memory required before a heavy task")
    p.add_argument("--task-timeout", type=int, default=1800, metavar="SECONDS")
    p.add_argument("--n-queries", type=_positive_int, default=1000, metavar="N")
    p.set_defaults(func=cmd_bench)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2
    try:
        return args.func(args)
    except (FormatError, _Mismatch) as exc:
        return _fail(exc, 1)
    except (ImcError, OSError) as exc:
        return _fail(exc, 2)
    except Exception as exc:
        if os.environ.get("IMC_DEBUG"):
            raise
        return _fail(f"unexpected error ({type(exc).__name__}): {exc}", 2)


if __name__ == "__main__":
    sys.exit(main())
