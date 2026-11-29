"""Peak memory of the reader in a fresh process.

Usage: python measure_reader.py FILE.imc IDS.npy
Prints JSON with the process peak working set (bytes) at three points:
after imports, after imc.open, after querying every id in IDS.npy.
"""
import json
import sys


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


def main(path, ids_path):
    import numpy as np

    import imc

    ids = np.load(ids_path)
    baseline = peak_memory()
    with imc.open(path) as graph:
        after_open = peak_memory()
        for root_id in ids:
            graph.neighbors(int(root_id))
        after_queries = peak_memory()
    print(
        json.dumps(
            {
                "baseline": baseline,
                "after_open": after_open,
                "after_queries": after_queries,
                "queries": len(ids),
            }
        )
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
