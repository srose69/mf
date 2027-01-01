#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""How much of the GPU a kernel uses: DRAM, the dp4a units, the SMs.

For every kernel selected by --filter (one product of --m x --k with the
tokens of the kernel) the tool times the kernel cold (the L2 cache is flushed
before every run), the kernel without the memory traffic and the kernel that
only loads and stages, and reports

  DRAM     the compulsory bytes (weights, activations, outputs) over the time,
           against the DRAM ceiling measured on this GPU;
  dp4a     the integer operations the format requires (one dp4a per four
           multiply-adds of every pair of weight and activation planes) over
           the time, against the dp4a ceiling measured on this GPU; and the
           same over the time of the compute-only build, which is the share
           of the compute path that dp4a itself fills (the rest is decoding,
           weighting, shifts and carries);
  SMs      the CTAs per SM, the waves of the launch and how full the last one
           is (the occupancy API of the driver).

The limiter is the larger of DRAM and dp4a; when neither reaches --min-util
the kernel is bound by latency or by the other instructions, and the time of
the two builds says which. The hardware counters of the profilers are not
used: on this GPU and driver CUPTI refuses them.

A kernel fails with one or more of these problems:

  IDLE     the busiest unit is below --min-util of its ceiling;
  LOW-CTA  fewer than --min-ctas CTAs per SM;
  TAIL     the incomplete last wave leaves more than --max-tail of the SM time
           idle;
  CACHED   the DRAM share is above 105 %: the data came from a cache.

  utilcheck.py --filter REGEX [--build DIR] [--device N] [--json]
               [--m 14336] [--k 4096] [--tile-tokens 512] [--reps 15]
               [--min-util 0.5] [--min-ctas 2] [--max-tail 0.1] [--detail]

--filter is required: the tool builds and runs three probes per kernel.
--tile-tokens is the number of tokens of a tile kernel, --reps the timed runs
of a probe, --detail prints the detail of the passing kernels too, --json prints
the rows as JSON. Exit status 1 if a kernel fails.
"""
import argparse
import json
import math
import sys

import common
import ctacheck

VARIANTS = ("full", "no_memory", "no_compute")


def dp4a_operations(kernel, m: int, n: int, k: int) -> float:
    """Returns the operations the dp4a chains of the product need.

    The planes of a weight are those of its element (Kernel.weight_planes);
    an activation of MF8-A has two planes and one of MF16-A has three. Every
    pair of planes is a multiply-add per element, two operations.
    """
    activation_planes = 2 if kernel.act_bits == 8 else 3
    return 2.0 * m * n * k * kernel.weight_planes * activation_planes


def measure(build, kernel, args) -> dict:
    """Runs the probe builds of `kernel` and returns their JSON objects."""
    arguments = common.probe_arguments(kernel, args.m, args.k, args.tile_tokens)
    timed = arguments + ["--reps", args.reps]
    return {
        variant: common.run_probe(
            common.probe_binary(build, variant, kernel), timed, args.device
        )
        for variant in VARIANTS
    }


def sm_usage(gpu, kernel, cubins: dict, shape) -> dict:
    """Returns the CTAs per SM and the waves of the launch of `kernel`."""
    if kernel.obj not in cubins:
        cubins[kernel.obj] = common.extract_cubin(kernel.obj)
    ctas = gpu.ctas_per_sm(cubins[kernel.obj], kernel.symbol, kernel.threads)
    grid, resident, waves, fill = ctacheck.waves(gpu, kernel, ctas, shape)
    return {
        "ctas_per_sm": ctas,
        "occupancy": ctas * kernel.threads / gpu.max_threads_per_sm,
        "grid": grid,
        "resident": resident,
        "waves": waves,
        "last_wave": fill,
    }


def limiter(row: dict, min_util: float) -> str:
    """Returns what bounds the kernel, from the utilisations and the times.

    A unit at or above `min_util` of its ceiling is the limiter; otherwise the
    two probe builds tell whether the other instructions, the memory latency or
    the loads and the arithmetic in series take the time.
    """
    if max(row["dram"], row["dp4a"]) >= min_util:
        return "DRAM" if row["dram"] >= row["dp4a"] else "dp4a"
    if row["t_compute_us"] >= 0.85 * row["t_full_us"]:
        return "instructions other than dp4a"
    if row["t_memory_us"] >= 0.85 * row["t_full_us"]:
        return "memory latency"
    return "loads and compute in series"


def analyse(kernel, runs: dict, ceiling: dict, gpu, cubins: dict, args) -> dict:
    full = runs["full"]
    tokens = args.tile_tokens if kernel.op == "gemm" else kernel.tokens
    shape = (args.m, tokens, args.k)
    t_full = full["cold_med_us"]
    t_memory = runs["no_compute"]["cold_med_us"]
    t_compute = runs["no_memory"]["cold_med_us"]
    compulsory = full["weight_bytes"] + full["act_bytes"] + full["out_bytes"]
    peak_ops = ceiling["dp4a_tops"] * 1e12
    ops = dp4a_operations(kernel, *shape)
    row = {
        "kernel": kernel.name,
        "t_full_us": t_full,
        "t_memory_us": t_memory,
        "t_compute_us": t_compute,
        "dram": compulsory / t_full / 1e3 / ceiling["dram_gbs"],
        "dp4a": ops / (t_full * 1e-6) / peak_ops,
        "dp4a_of_compute": ops / (t_compute * 1e-6) / peak_ops,
    }
    row.update(sm_usage(gpu, kernel, cubins, shape))
    row["limiter"] = limiter(row, args.min_util)
    row["problems"] = problems_of(row, args)
    return row


def problems_of(row: dict, args) -> list:
    problems = []
    if max(row["dram"], row["dp4a"]) < args.min_util:
        problems.append(
            f"IDLE the busiest unit is at "
            f"{max(row['dram'], row['dp4a']):.0%} "
            f"(< {args.min_util:.0%}), bound by {row['limiter']}"
        )
    if row["ctas_per_sm"] < args.min_ctas:
        problems.append(
            f"LOW-CTA {row['ctas_per_sm']} CTAs per SM "
            f"(< {args.min_ctas}): no other CTA covers the latency "
            "of its barriers and loads"
        )
    lost = (math.ceil(row["waves"]) - row["waves"]) / math.ceil(row["waves"])
    if lost > args.max_tail:
        problems.append(
            f"TAIL the last of {row['waves']:.1f} waves is "
            f"{row['last_wave']:.0%} full: {lost:.0%} of the SM "
            "time idles"
        )
    if row["dram"] > 1.05:
        problems.append(
            f"CACHED {row['dram']:.0%} of the DRAM ceiling: the "
            "data came from a cache, the time is not DRAM time"
        )
    return problems


def suggestions(row: dict) -> list:
    advice = []
    for problem in row["problems"]:
        kind = problem.split()[0]
        if kind == "IDLE":
            advice.extend(idle_advice(row))
        elif kind == "LOW-CTA":
            advice.append(
                "fewer registers or less shared memory per CTA: "
                "run regcheck --plr and ctacheck on this kernel"
            )
        elif kind == "TAIL":
            advice.append(
                "a tile split or a persistent grid that fills the " "last wave"
            )
    return advice


def idle_advice(row: dict) -> list:
    if row["limiter"] == "instructions other than dp4a":
        share = 1 - row["dp4a_of_compute"]
        return [
            f"{share:.0%} of the compute path is not dp4a: decoding, "
            "weighting, shifts and carries; apply the scales once per "
            "block sum (lazily) and decode once per CTA, not per use"
        ]
    if row["limiter"] == "memory latency":
        return [
            "more bytes in flight: wider loads, the next tile or chunk "
            "loaded before the current one is used, more CTAs per SM"
        ]
    return [
        "overlap the loads of the next step with the arithmetic of this "
        "one (double buffering); movementcheck shows the overlap"
    ]


def print_row(row: dict, detail: bool) -> None:
    print(f"{row['kernel']}: {'FAIL' if row['problems'] else 'ok'}")
    if not row["problems"] and not detail:
        return
    print(
        f"    DRAM {row['dram']:6.1%} | dp4a {row['dp4a']:6.1%} "
        f"(of the compute path {row['dp4a_of_compute']:.1%}) | "
        f"limiter: {row['limiter']}"
    )
    print(
        f"    time      kernel {row['t_full_us']:9.1f} us | memory path "
        f"{row['t_memory_us']:9.1f} us | compute "
        f"{row['t_compute_us']:9.1f} us"
    )
    print(
        f"    SMs       {row['ctas_per_sm']} CTAs per SM "
        f"({row['occupancy']:.0%} threads), grid {row['grid']} CTAs over "
        f"{row['resident']} resident: {row['waves']:.2f} waves, last "
        f"{row['last_wave']:.0%} full"
    )
    for problem in row["problems"]:
        print(f"    problem   {problem}")
    for text in suggestions(row):
        print(f"    suggest   {text}")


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
        "--min-util",
        type=float,
        default=0.5,
        help="the busiest unit must reach this share of its " "ceiling",
    )
    parser.add_argument(
        "--min-ctas",
        type=int,
        default=2,
        help="the CTAs per SM that the kernel must reach",
    )
    parser.add_argument(
        "--max-tail",
        type=float,
        default=0.1,
        help="the share of the SM time that the incomplete "
        "last wave may leave idle",
    )
    parser.add_argument(
        "--detail",
        action="store_true",
        help="print the detail of the passing kernels too",
    )
    args = parser.parse_args()
    if not args.filter:
        sys.exit(
            "utilcheck: give --filter (it builds and runs 3 probes per "
            "kernel)"
        )
    build = common.build_dir(args)
    gpu = common.Gpu(args.device)
    ceiling = common.calibration(build, gpu, args.device)
    cubins, rows = {}, []
    kernels = common.find_kernels(build, args.filter)
    if any(k.elementwise for k in kernels):
        print(
            "utilcheck: the elementwise kernels (silu, swiglu) are not run "
            "here: they use no dp4a; bench/bench_swiglu runs their probes",
            file=sys.stderr,
        )
        kernels = [k for k in kernels if not k.elementwise]
    for kernel in kernels:
        runs = measure(build, kernel, args)
        rows.append(analyse(kernel, runs, ceiling, gpu, cubins, args))
    failing = sum(bool(row["problems"]) for row in rows)
    if args.json:
        json.dump(rows, sys.stdout, indent=1)
        return 1 if failing else 0
    print(
        f"{gpu.name}: DRAM ceiling {ceiling['dram_gbs']:.0f} GB/s, dp4a "
        f"ceiling {ceiling['dp4a_tops']:.1f} Top/s; M={args.m} K={args.k}"
    )
    for row in rows:
        print_row(row, args.detail)
    print(f"{len(rows)} kernels, {failing} failing")
    return 1 if failing else 0


if __name__ == "__main__":
    sys.exit(main())
