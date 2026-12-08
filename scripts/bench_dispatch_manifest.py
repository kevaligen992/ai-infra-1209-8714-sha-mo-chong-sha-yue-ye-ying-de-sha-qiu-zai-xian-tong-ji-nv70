#!/usr/bin/env python3
"""发车单引擎 10 万条读数性能对照：增量引擎 vs 朴素每批全量重算基线。

用法：
    PYTHONPATH=src python3 scripts/bench_dispatch_manifest.py [--n 100000] [--batches 20]

达标判据：
    - 增量引擎总耗时 <= 朴素基线的 80%（耗时降两成）
    - 增量引擎峰值内存 <= 朴素基线的 150%
    - 两引擎最终名次与放行结果逐位一致

测量口径：耗时不挂内存探针（避免 tracemalloc 失真）；峰值内存单独用
tracemalloc 测量（峰值形态与批次数无关，内存相位固定 4 批）。
"""

import argparse
import gc
import random
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dune_camp_rank.dispatch_manifest import (  # noqa: E402
    DispatchManifestConfig,
    DispatchManifestService,
    NaiveDispatchProcessor,
    TerrainReading,
)

MEM_PHASE_BATCHES = 4


def generate_readings(n: int, seed: int = 20261208) -> list[TerrainReading]:
    rng = random.Random(seed)
    readings: list[TerrainReading] = []
    for i in range(n):
        readings.append(
            TerrainReading(
                camp_id=f"CAMP-{i:06d}",
                slip_face_angle=rng.gauss(32.0, 4.5),
                sand_compaction=rng.gauss(320.0, 45.0),
                surface_thermal=rng.gauss(46.0, 6.0),
                calibration_id="CAL-BENCH-2026",
                observed_utc=1767225600,
            )
        )
    return readings


def split_batches(readings: list[TerrainReading], batches: int) -> list[list[TerrainReading]]:
    size = max(1, (len(readings) + batches - 1) // batches)
    return [readings[i : i + size] for i in range(0, len(readings), size)]


def run_naive_timed(batches: list[list[TerrainReading]], config: DispatchManifestConfig) -> tuple[float, list]:
    start = time.perf_counter()
    proc = NaiveDispatchProcessor(config)
    for batch in batches:
        proc.ingest_readings(batch)  # 每批到达即对全部累积读数重算并重建完整发车单
    entries = proc.last_entries
    return time.perf_counter() - start, entries


def run_incremental_timed(batches: list[list[TerrainReading]], config: DispatchManifestConfig) -> tuple[float, list]:
    start = time.perf_counter()
    svc = DispatchManifestService(config)
    for batch in batches:
        svc.ingest_readings(batch)  # 仅增量登记，O(批大小)
    manifest = svc.issue_manifest("CONVOY-BENCH", now_utc=1767225600)
    return time.perf_counter() - start, list(manifest.entries)


def peak_of(engine: str, batches: list[list[TerrainReading]], config: DispatchManifestConfig) -> int:
    gc.collect()
    tracemalloc.start()
    if engine == "naive":
        proc = NaiveDispatchProcessor(config)
        for batch in batches:
            proc.ingest_readings(batch)
        _ = proc.last_entries
    else:
        svc = DispatchManifestService(config)
        for batch in batches:
            svc.ingest_readings(batch)
        svc.issue_manifest("CONVOY-BENCH", now_utc=1767225600)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def entry_key(entries: list) -> list[tuple]:
    return [
        (e.camp_id, e.decision, e.rank, e.release_score, e.composite_load, e.entry_digest)
        for e in entries
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Dispatch manifest engine benchmark")
    parser.add_argument("--n", type=int, default=100_000, help="number of terrain readings")
    parser.add_argument("--batches", type=int, default=20, help="delivery batch count for timing")
    args = parser.parse_args()

    config = DispatchManifestConfig(config_hash="bench-config", version=1)
    readings = generate_readings(args.n)

    time_batches = split_batches(readings, args.batches)
    naive_time, naive_entries = run_naive_timed(time_batches, config)
    opt_time, opt_entries = run_incremental_timed(time_batches, config)
    identical = entry_key(naive_entries) == entry_key(opt_entries)
    del naive_entries, opt_entries

    mem_batches = split_batches(readings, MEM_PHASE_BATCHES)
    naive_peak = peak_of("naive", mem_batches, config)
    opt_peak = peak_of("incremental", mem_batches, config)

    time_ratio = opt_time / naive_time if naive_time > 0 else 0.0
    mem_ratio = opt_peak / naive_peak if naive_peak > 0 else 0.0

    print(f"readings={args.n} time_batches={len(time_batches)} mem_batches={len(mem_batches)}")
    print(f"naive_baseline : time={naive_time:.3f}s peak_mem={naive_peak / 1e6:.1f}MB")
    print(f"incremental    : time={opt_time:.3f}s peak_mem={opt_peak / 1e6:.1f}MB")
    print(f"time_ratio={time_ratio:.3f} (target <= 0.80)  mem_ratio={mem_ratio:.3f} (target <= 1.50)")
    print(f"final_manifest_identical={identical}")

    ok = identical and time_ratio <= 0.80 and mem_ratio <= 1.50
    print("BENCH_RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
