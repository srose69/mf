#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""Registers, spills and shared memory of every kernel of a build.

A kernel passes if it spills nothing and its registers leave room for
--min-ctas CTAs on an SM. With --plr a failing kernel (or every kernel
matching --filter) is recompiled with line info and the lines and functions
where the live registers exceed the limit are listed, with a suggestion.

  regcheck.py [--build DIR] [--filter REGEX] [--min-ctas 2] [--plr] [--all]

Exit status 1 if a kernel fails.
"""
import argparse
import json
import sys

import common
import plr


def register_limit(gpu, threads: int, min_ctas: int) -> int:
    """Returns the registers per thread that leave room for `min_ctas`."""
    per_cta = gpu.regs_per_sm // min_ctas
    return min(255, per_cta // threads // 8 * 8)


def verdict(kernel, limit: int) -> list:
    problems = []
    if kernel.stack or kernel.local:
        problems.append(f"SPILL {kernel.stack} B stack")
    if kernel.regs > limit:
        problems.append(f"REGS {kernel.regs} > {limit}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    common.add_common_arguments(parser)
    parser.add_argument(
        "--min-ctas",
        type=int,
        default=2,
        help="CTAs per SM that the registers must allow",
    )
    parser.add_argument(
        "--plr",
        action="store_true",
        help="per-line report of the failing kernels",
    )
    parser.add_argument(
        "--all", action="store_true", help="list the passing kernels too"
    )
    parser.add_argument(
        "--top",
        type=int,
        default=6,
        help="lines per kernel in the per-line report",
    )
    args = parser.parse_args()
    build = common.build_dir(args)
    gpu = common.Gpu(args.device)
    kernels = common.find_kernels(build, args.filter)
    rows, failing = [], 0
    for kernel in kernels:
        limit = register_limit(gpu, kernel.threads, args.min_ctas)
        problems = verdict(kernel, limit)
        failing += bool(problems)
        rows.append((kernel, limit, problems))
    if args.json:
        json.dump(
            [
                {
                    "kernel": k.name,
                    "regs": k.regs,
                    "stack": k.stack,
                    "smem": k.smem,
                    "limit": limit,
                    "problems": p,
                }
                for k, limit, p in rows
            ],
            sys.stdout,
            indent=1,
        )
        return 1 if failing else 0
    print(
        f"{gpu.name}: {gpu.regs_per_sm} registers per SM, "
        f">= {args.min_ctas} CTAs per SM"
    )
    print(
        f"{'kernel':<58} {'thr':>4} {'regs':>4} {'max':>4} {'stack':>5} "
        f"{'smem':>6}  verdict"
    )
    for kernel, limit, problems in rows:
        if not problems and not args.all:
            continue
        print(
            f"{kernel.name:<58} {kernel.threads:>4} {kernel.regs:>4} "
            f"{limit:>4} {kernel.stack:>5} {kernel.smem:>6}  "
            f"{'; '.join(problems) or 'ok'}"
        )
        if args.plr and problems:
            print(
                plr.format_report(
                    plr.analyze(build, kernel, limit), limit, args.top
                )
            )
    print(f"{len(rows)} kernels, {failing} failing")
    return 1 if failing else 0


if __name__ == "__main__":
    sys.exit(main())
