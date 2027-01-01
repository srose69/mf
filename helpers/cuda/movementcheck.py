#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""Data movement of kernels: what they load, how long, how much overlaps.

For every kernel selected by --filter (one product of --m x --k with the
tokens of the kernel) the tool runs the kernel in four builds and reports:

  loaded     the bytes and the calls (warp-level requests) of the operand
             loads, counted by the kernel itself (build with MF_PROBE=COUNT);
             against the compulsory bytes (the weights, the activations) and
             against what the structure of the kernel needs (every CTA of the
             tile loads its tiles once, every warp of a GEMV its rows and all
             the activations once);
  times      the kernel, the kernel without the memory traffic (loads return
             a hash of the address) and the kernel that only loads and stages
             (no dot products). The L2 cache is flushed before every timed
             run ("cold"), so the weights come from DRAM, and the bandwidth is
             checked against the measured DRAM ceiling of the GPU;
  overlap    (memory + compute - kernel) / min(memory, compute): the share of
             the shorter phase that runs under the longer one.

A kernel FAILS if it requests more than its structure needs (REDUNDANT), if
its bandwidth exceeds the DRAM ceiling (CACHED: the data was in a cache and
the time is not that of the kernel), or if loading and computing are serial
(SERIAL). --max-amp N also fails kernels that request more than N times the
compulsory bytes. The hardware counters of the profilers are not used: on
this GPU and driver CUPTI refuses them.

  movementcheck.py --filter REGEX [--m 14336] [--k 4096] [--tile-tokens 512]

Exit status 1 if a kernel fails.
"""
import argparse
import json
import math
import sys

import common

TILE = 64


def structure_minimum(kernel, probe: dict) -> float:
    """Returns the bytes the structure of the kernel must request."""
    weights, acts = probe["weight_bytes"], probe["act_bytes"]
    if kernel.op == "gemm":
        return weights * math.ceil(probe["n"] / TILE) + acts * math.ceil(
            probe["m"] / TILE
        )
    return weights + acts * math.ceil(probe["m"] / kernel.rows_per_warp)


def measure(build, kernel, args) -> dict:
    """Runs the four builds for `kernel` and returns the merged numbers."""
    arguments = common.probe_arguments(kernel, args.m, args.k, args.tile_tokens)
    timed = arguments + ["--reps", args.reps]
    full = common.run_probe(
        common.probe_binary(build, "full", kernel), timed, args.device
    )
    no_memory = common.run_probe(
        common.probe_binary(build, "no_memory", kernel), timed, args.device
    )
    no_compute = common.run_probe(
        common.probe_binary(build, "no_compute", kernel), timed, args.device
    )
    counted = common.run_probe(
        common.probe_binary(build, "count", kernel),
        arguments + ["--once"],
        args.device,
    )
    return {
        "full": full,
        "no_memory": no_memory,
        "no_compute": no_compute,
        "counted": counted,
    }


def analyse(kernel, runs: dict, ceiling: dict, l2_bytes: int, args) -> dict:
    full, counted = runs["full"], runs["counted"]
    compulsory = full["weight_bytes"] + full["act_bytes"]
    requested = counted["loaded_bytes"]
    minimum = structure_minimum(kernel, full)
    t_full = full["cold_med_us"]
    t_memory = runs["no_compute"]["cold_med_us"]
    t_compute = runs["no_memory"]["cold_med_us"]
    shorter = min(t_memory, t_compute)
    overlap = (t_memory + t_compute - t_full) / shorter if shorter else 1.0
    bandwidth = compulsory / t_full / 1e3  # GB/s
    problems = []
    if requested > minimum * 1.05:
        problems.append(
            f"REDUNDANT requests x{requested / minimum:.2f} "
            "of what the structure needs"
        )
    if bandwidth > ceiling["dram_gbs"] * 1.05:
        problems.append(
            f"CACHED {bandwidth:.0f} GB/s exceeds the measured "
            f"DRAM ceiling {ceiling['dram_gbs']:.0f}"
        )
    if overlap < 0.5 and shorter > 0.1 * t_full:
        problems.append(f"SERIAL overlap {overlap:.0%}")
    if args.max_amp and requested > compulsory * args.max_amp:
        problems.append(
            f"AMP requests x{requested / compulsory:.1f} of the "
            f"compulsory bytes (> {args.max_amp})"
        )
    if full["weight_bytes"] < 4 * l2_bytes:
        problems.append("SMALL weights under 4 x L2: the numbers are cached")
    return {
        "kernel": kernel.name,
        "t_full_us": t_full,
        "t_memory_us": t_memory,
        "t_compute_us": t_compute,
        "overlap": overlap,
        "compulsory": compulsory,
        "requested": requested,
        "minimum": minimum,
        "calls": counted["load_calls"],
        "bandwidth_gbs": bandwidth,
        "dram_ceiling_gbs": ceiling["dram_gbs"],
        "problems": problems,
    }


def suggestions(kernel, row: dict) -> list:
    out = []
    for problem in row["problems"]:
        if problem.startswith("REDUNDANT"):
            out.append(
                "a load is issued twice for the same bytes: find it "
                "with the counters per call site (probe.cuh) or read "
                "the loops of LoadWeights / LoadChunk"
            )
        elif problem.startswith("SERIAL"):
            if kernel.op == "gemm":
                out.append(
                    "loading and computing alternate behind barriers: "
                    "double-buffer the K tile (issue the loads of the "
                    "next tile before the dot products of this one)"
                )
            else:
                out.append(
                    "prefetch the next chunk before the dot products "
                    "of this one (LoadChunk ahead of ProcessToken)"
                )
        elif problem.startswith("AMP"):
            if kernel.op == "gemv":
                out.append(
                    "every warp re-requests all the activations: "
                    "stage them once per CTA in shared memory, or "
                    "give a warp more rows"
                )
            else:
                out.append(
                    "a larger tile or a CTA order that shares the "
                    "activation tiles in L2 (rasterization)"
                )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    common.add_common_arguments(parser)
    parser.add_argument("--m", type=int, default=14336, help="weight rows")
    parser.add_argument("--k", type=int, default=4096, help="row length")
    parser.add_argument(
        "--tile-tokens", type=int, default=512, help="tokens of a tile kernel"
    )
    parser.add_argument("--reps", type=int, default=15, help="timed runs")
    parser.add_argument(
        "--max-amp",
        type=float,
        default=0.0,
        help="fail above this x of the compulsory bytes",
    )
    parser.add_argument(
        "--detail",
        action="store_true",
        help="print the detail of the passing kernels too",
    )
    args = parser.parse_args()
    if not args.filter:
        sys.exit(
            "movementcheck: give --filter (it builds and runs 4 probes "
            "per kernel)"
        )
    build = common.build_dir(args)
    gpu = common.Gpu(args.device)
    ceiling = common.calibration(build, gpu, args.device)
    kernels = common.find_kernels(build, args.filter)
    if any(k.elementwise for k in kernels):
        print(
            "movementcheck: the elementwise kernels (silu, swiglu) are not "
            "run here: bench/bench_swiglu runs their probes",
            file=sys.stderr,
        )
        kernels = [k for k in kernels if not k.elementwise]
    rows, failing = [], 0
    for kernel in kernels:
        runs = measure(build, kernel, args)
        row = analyse(kernel, runs, ceiling, gpu.l2_bytes, args)
        failing += bool(row["problems"])
        rows.append((kernel, row))
    if args.json:
        json.dump([r for _, r in rows], sys.stdout, indent=1)
        return 1 if failing else 0
    print(
        f"{gpu.name}: DRAM ceiling {ceiling['dram_gbs']:.0f} GB/s, L2 "
        f"{gpu.l2_bytes >> 20} MB; M={args.m} K={args.k}"
    )
    for kernel, row in rows:
        mb = 1e-6
        print(f"{row['kernel']}: " f"{'FAIL' if row['problems'] else 'ok'}")
        if not row["problems"] and not args.detail:
            continue
        print(
            f"    loaded    {row['requested'] * mb:8.1f} MB in "
            f"{row['calls']} calls ({row['requested'] / row['calls']:.0f} B "
            f"per call); compulsory {row['compulsory'] * mb:.1f} MB "
            f"(x{row['requested'] / row['compulsory']:.2f}); structure "
            f"needs {row['minimum'] * mb:.1f} MB "
            f"(x{row['requested'] / row['minimum']:.2f})"
        )
        print(
            f"    time      kernel {row['t_full_us']:9.1f} us | memory "
            f"path {row['t_memory_us']:9.1f} us | compute "
            f"{row['t_compute_us']:9.1f} us | overlap "
            f"{row['overlap']:.0%} | {row['bandwidth_gbs']:.0f} GB/s of "
            f"{row['dram_ceiling_gbs']:.0f}"
        )
        for problem in row["problems"]:
            print(f"    problem   {problem}")
        for text in suggestions(kernel, row):
            print(f"    suggest   {text}")
    print(f"{len(rows)} kernels, {failing} failing")
    return 1 if failing else 0


if __name__ == "__main__":
    sys.exit(main())
