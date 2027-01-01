#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""CTAs per SM of every kernel of a build, on the GPU in the machine.

The count is the answer of the driver's occupancy API for the compiled
kernel (registers, shared memory, threads), and the resource that limits it
is named. A kernel passes if --min-ctas CTAs fit an SM. With --shape M,N,K
the launch of that product is analysed too: the CTAs in the grid, the waves
over the resident CTAs of the GPU, and how full the last wave is.

  ctacheck.py [--build DIR] [--filter REGEX] [--min-ctas 2] [--shape M,N,K]

Exit status 1 if a kernel fails.
"""
import argparse
import json
import math
import sys

import common


def limits(gpu, kernel) -> dict:
    """Returns the CTAs per SM that each resource alone allows."""
    warps = math.ceil(kernel.threads / gpu.warp)
    regs = math.ceil(max(kernel.regs, 1) / 8) * 8 * warps * gpu.warp
    smem = math.ceil(kernel.smem / 256) * 256
    return {
        "registers": gpu.regs_per_sm // regs,
        "shared memory": gpu.smem_per_sm // smem if smem else 10**9,
        "threads": gpu.max_threads_per_sm // kernel.threads,
        "blocks": gpu.max_blocks_per_sm,
    }


def advice(gpu, kernel, limiter: str, min_ctas: int) -> str:
    """Returns what to change to fit `min_ctas` CTAs, by the limiter."""
    limiter = limiter.split(" (")[0]
    if limiter == "registers":
        need = gpu.regs_per_sm // min_ctas // kernel.threads // 8 * 8
        return (
            f"registers {kernel.regs} -> at most {need} per thread: "
            "run regcheck --plr for the lines"
        )
    if limiter == "shared memory":
        need = gpu.smem_per_sm // min_ctas
        return (
            f"shared memory {kernel.smem} B -> at most {need} B per CTA: "
            "a smaller K tile (kTileKFull) or staging tile"
        )
    if limiter == "threads":
        return (
            f"{kernel.threads} threads per CTA -> at most "
            f"{gpu.max_threads_per_sm // min_ctas}"
        )
    return (
        f"the SM holds at most {gpu.max_blocks_per_sm} resident CTAs "
        "(the hardware limit), which the kernel already reaches"
    )


def grid_of(kernel, shape) -> int:
    """Returns the CTAs the kernel launches for a product M x K, N tokens."""
    m, n, _ = shape
    if kernel.elementwise:  # n tokens of m values, 8 values per thread.
        return math.ceil(m * n / 8 / kernel.threads)
    if kernel.tile:
        rows, tokens = kernel.tile_shape
        return math.ceil(m / rows) * math.ceil(n / tokens)
    if kernel.mfw:
        return math.ceil(m / 64) * math.ceil(n / 64)
    rows = kernel.threads // 32 * kernel.rows_per_warp
    if kernel.function == "GemvCtaMf16a":
        return math.ceil(m / 32)
    return math.ceil(m / rows)


def waves(gpu, kernel, ctas: int, shape):
    """Returns (grid, resident, waves, last wave fill) of the launch."""
    grid = grid_of(kernel, shape)
    resident = ctas * gpu.sms
    if kernel.function == "GemvCtaMf16a":  # Persistent: one wave, or less.
        return grid, resident, 1.0, min(1.0, grid / resident)
    count = grid / resident
    fill = count - math.floor(count)
    return grid, resident, count, 1.0 if fill == 0 else fill


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    common.add_common_arguments(parser)
    parser.add_argument(
        "--min-ctas", type=int, default=2, help="CTAs per SM that must fit"
    )
    parser.add_argument(
        "--shape", default="", help="M,N,K of a product: analyse the launch"
    )
    parser.add_argument(
        "--all", action="store_true", help="list the passing kernels too"
    )
    args = parser.parse_args()
    gpu = common.Gpu(args.device)
    shape = tuple(int(v) for v in args.shape.split(",")) if args.shape else None
    kernels = common.find_kernels(common.build_dir(args), args.filter)
    cubins, rows, failing = {}, [], 0
    for kernel in kernels:
        if kernel.obj not in cubins:
            cubins[kernel.obj] = common.extract_cubin(kernel.obj)
        ctas = gpu.ctas_per_sm(
            cubins[kernel.obj], kernel.symbol, kernel.threads
        )
        each = limits(gpu, kernel)
        limiter = min(each, key=each.get)
        if each[limiter] != ctas:  # The driver is the truth; show the gap.
            limiter += f" (model says {each[limiter]}, driver {ctas})"
        failed = ctas < args.min_ctas
        failing += failed
        rows.append((kernel, ctas, limiter, failed))
    if args.json:
        json.dump(
            [
                {"kernel": k.name, "ctas": c, "limiter": l, "failed": f}
                for k, c, l, f in rows
            ],
            sys.stdout,
            indent=1,
        )
        return 1 if failing else 0
    print(
        f"{gpu.name}: {gpu.sms} SMs, {gpu.max_threads_per_sm} threads, "
        f"{gpu.smem_per_sm // 1024} KB shared memory per SM"
    )
    print(f"{'kernel':<58} {'thr':>4} {'CTAs':>4} {'occ':>5}  limited by")
    for kernel, ctas, limiter, failed in rows:
        if not failed and not args.all:
            continue
        occupancy = ctas * kernel.threads / gpu.max_threads_per_sm
        print(
            f"{kernel.name:<58} {kernel.threads:>4} {ctas:>4} "
            f"{occupancy:>5.0%}  {limiter}"
        )
        if failed:
            print(f"    suggest: {advice(gpu, kernel, limiter, args.min_ctas)}")
        if shape and (failed or args.all):
            grid, resident, count, fill = waves(gpu, kernel, ctas, shape)
            print(
                f"    launch {shape}: {grid} CTAs, {resident} resident, "
                f"{count:.2f} waves, last wave {fill:.0%} full"
            )
            if count > 1 and fill < 0.5:
                print(
                    "    suggest: the tail wave is under half full; a "
                    "different tile split or a persistent grid fills it"
                )
            if count < 1:
                print(
                    "    suggest: fewer CTAs than the GPU holds; split K "
                    "or use smaller tiles"
                )
    print(f"{len(rows)} kernels, {failing} below {args.min_ctas} CTAs per SM")
    return 1 if failing else 0


if __name__ == "__main__":
    sys.exit(main())
