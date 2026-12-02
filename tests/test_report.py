from imc import report

GIB = 1024**3


def environment(env_id="e1", **overrides):
    record = {
        "kind": "environment", "status": "ok", "env_id": env_id, "cpu": "TestCPU 9000",
        "cores": 12, "ram_total_bytes": 8 * GIB, "os": "TestOS 1", "python": "3.12.0",
        "numpy": "2.0.0", "pandas": "3.0.0", "pyarrow": "20.0.0", "scipy": "1.18.1",
        "zstandard": "0.25.0", "imc": "0.1.0", "git_commit": "deadbeefcafe", "git_dirty": False,
    }
    record.update(overrides)
    return record


def compress(block_size, compressor, size_bytes, env_id="e1"):
    return {
        "kind": "compress", "status": "ok", "env_id": env_id, "block_size": block_size,
        "compressor": compressor, "size_bytes": size_bytes, "n_connections": 1000,
        "n_synapses": 4000, "bits_per_connection": 8 * size_bytes / 1000,
        "bits_per_synapse": 8 * size_bytes / 4000, "order_s": 1.5, "write_s": 20.0,
        "load_s": 40.0, "peak_bytes": 2_500_000_000, "sha256": f"{block_size}{compressor}" * 8,
    }


def query(block_size, compressor, median_s, env_id="e1"):
    return {
        "kind": "query", "status": "ok", "env_id": env_id, "block_size": block_size,
        "compressor": compressor, "open_s": [0.10, 0.11, 0.09], "median_s": median_s,
        "p95_s": median_s * 2.2, "max_s": median_s * 4, "n_queries": 1000,
        "baseline_bytes": 100_000_000, "peak_after_open_bytes": 124_000_000,
        "peak_bytes": 144_000_000, "sha256": f"{block_size}{compressor}" * 8,
    }


def competitor(name, size_bytes, ok=True):
    return {
        "kind": "competitor", "status": "ok", "env_id": "e1", "name": name,
        "size_bytes": size_bytes, "bits_per_connection": 8 * size_bytes / 1000,
        "bits_per_synapse": 8 * size_bytes / 4000, "write_s": 30.0, "read_s": 12.0,
        "peak_bytes": 3_000_000_000, "roundtrip_ok": ok, "problem": None,
    }


def verify(block_size, compressor, ok=True):
    return {
        "kind": "verify", "status": "ok", "env_id": "e1", "block_size": block_size,
        "compressor": compressor, "ok": ok, "problem": None if ok else "column 'x' differs",
        "read_s": 22.0, "load_s": 46.0, "peak_bytes": 3_900_000_000,
    }


def test_report_contains_environment_and_measured_values():
    records = [
        environment(),
        compress(1024, "lzma", 19_662_872), query(1024, "lzma", 0.0228),
        competitor("parquet-zstd", 40_000_000), verify(1024, "lzma"),
    ]
    text = report.render(records)
    for fragment in ("TestCPU 9000", "12", "8.0 GiB", "TestOS 1", "scipy", "1.18.1", "deadbeefcafe"):
        assert fragment in text
    assert "19.66" in text and "22.8" in text
    assert "Parquet+zstd" in text and "40.00" in text


def test_missing_measurements_say_olculmedi():
    text = report.render([environment(), compress(1024, "lzma", 19_662_872)])
    grid = [line for line in text.splitlines() if line.startswith("| 256 |")]
    assert grid and "ölçülmedi" in grid[0]
    row = [line for line in text.splitlines() if line.startswith("| 1024 | lzma")][0]
    assert "ölçülmedi" in row
    assert "ölçülmedi" in report.render([])


def test_targets_are_computed_from_the_records():
    records = [
        environment(),
        compress(1024, "lzma", 19_662_872), query(1024, "lzma", 0.0228),
        compress(16384, "lzma", 22_500_000), query(16384, "lzma", 0.080),
    ]
    text = report.render(records)
    lines = text.splitlines()
    ok_size = [l for l in lines if l.startswith("| 1024 | lzma") and "✓" in l]
    bad_size = [l for l in lines if l.startswith("| 16384 | lzma") and "✗" in l]
    assert ok_size and bad_size


def test_mixed_environments_are_flagged():
    records = [
        environment("e1"), environment("e2", scipy="1.17.0"),
        compress(1024, "lzma", 19_662_872, env_id="e1"),
        compress(4096, "lzma", 20_000_000, env_id="e2"),
    ]
    text = report.render(records)
    assert "Uyarı" in text and "2 farklı ortam" in text


def test_failed_roundtrip_and_failed_verification_are_visible():
    records = [
        environment(), competitor("gzip-csv", 90_000_000, ok=False), verify(1024, "lzma", ok=False),
    ]
    text = report.render(records)
    assert "hayır" in text and "column 'x' differs" in text


def test_write_report_reads_results_file(tmp_path):
    from imc import bench

    results = tmp_path / "r.jsonl"
    bench.ResultStore(results).append(environment())
    out = tmp_path / "RESULTS.md"
    report.write(results, out)
    assert "TestCPU 9000" in out.read_text(encoding="utf-8")


def test_grid_size_falls_back_to_the_measured_file_size_of_a_query_record():
    q = query(1024, "lzma", 0.0228)
    q["size_bytes"] = 19_662_872
    row = [l for l in report.render([environment(), q]).splitlines() if l.startswith("| 1024 | lzma")][0]
    assert "19.66" in row and "✓" in row
    assert "ölçülmedi" in row


def test_report_explains_why_heavy_stages_can_be_missing():
    text = report.render([environment()])
    assert "bellek yetersizse" in text


def test_data_section_uses_the_counts_from_a_query_record_header():
    q = query(1024, "lzma", 0.0228)
    q.update({"n_neurons": 138_639, "n_connections": 15_091_983})
    text = report.render([environment(), q])
    assert "138,639 nöron" in text and "15,091,983 bağlantı" in text
    assert "ölçülmedi sinaps" in text


def test_method_notes_do_not_claim_measurements_that_were_not_made():
    text = report.render([environment()])
    assert "geri okunup kaynakla birebir karşılaştırıldı" not in text
    assert "Dosyalar yazıldıktan sonra okundu" not in text


def test_data_counts_come_from_the_latest_record_that_has_each_value():
    c = compress(1024, "lzma", 19_662_872)
    c.update({"n_neurons": 138_639, "n_connections": 15_091_983, "n_synapses": 54_492_922})
    q = query(1024, "lzma", 0.0228)
    q.update({"n_neurons": 138_639, "n_connections": 15_091_983})
    text = report.render([environment(), c, q])
    assert "138,639 nöron, 15,091,983 bağlantı, 54,492,922 sinaps" in text


def real_tests_record(**overrides):
    record = {
        "kind": "real-tests", "status": "ok", "env_id": "e1", "commit": "a22a114cafe",
        "tests": [
            {"id": "tests/test_io.py::test_real_flywire_data", "passed": True,
             "output": "load: 10.9 s, N=138639, E=15091983"},
            {"id": "tests/test_reader.py::test_real_query_time_meets_the_target[lzma]", "passed": False,
             "output": "median 80.0 ms"},
        ],
    }
    record.update(overrides)
    return record


def test_real_test_runs_are_listed_with_their_printed_output():
    text = report.render([environment(), real_tests_record()])
    assert "## Gerçek veri testleri" in text
    assert "test_real_flywire_data" in text and "load: 10.9 s, N=138639, E=15091983" in text
    assert "geçti" in text and "başarısız" in text
    assert "a22a114cafe" in text
    assert "imc bench ölçümü değildir" in text


def test_missing_real_test_record_says_olculmedi():
    text = report.render([environment()])
    assert "Gerçek veri testi kaydı yok: ölçülmedi" in text
