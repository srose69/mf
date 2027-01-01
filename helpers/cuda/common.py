# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""Shared code of the CUDA helpers: kernels, resources, the device.

A kernel is found in the objects of a build tree (cuobjdump), named by its
template arguments (names.pretty), and loaded on the installed GPU through
the driver API, so that every number is that of the card in the machine.
"""
import argparse
import ctypes
import dataclasses
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
CUDA = pathlib.Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
CUOBJDUMP = str(CUDA / "bin" / "cuobjdump")
NVDISASM = str(CUDA / "bin" / "nvdisasm")

# Threads of a CTA by kernel family (the launch configuration of the kernels).
TILE_THREADS = 256
WARPS_THREADS = 128
GEMM_THREADS = 128
SWIGLU_THREADS = 256


def run(cmd, cwd=None, check=True):
    """Runs `cmd` and returns its stdout; raises with the stderr on error."""
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if check and p.returncode != 0:
        sys.exit(f"{' '.join(map(str, cmd))}\n{p.stderr.strip()}")
    return p.stdout


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Adds the options that every helper has."""
    parser.add_argument(
        "--build",
        default="build/release",
        help="the build tree with the kernel objects",
    )
    parser.add_argument(
        "--filter", default="", help="regex on the kernel names (names.pretty)"
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="the CUDA device (index among the visible)",
    )
    parser.add_argument(
        "--json", action="store_true", help="print the result as JSON"
    )


def build_dir(args) -> pathlib.Path:
    path = pathlib.Path(args.build)
    return path if path.is_absolute() else ROOT / path


@dataclasses.dataclass
class Kernel:
    """A kernel instance: its template arguments, resources and object."""

    symbol: str
    function: str  # The C++ function: GemmTile, GemvWarps, ...
    args: list  # The template arguments, as ints and bools.
    obj: pathlib.Path
    regs: int = 0
    stack: int = 0
    smem: int = 0
    local: int = 0

    # The template arguments of the kernels:
    #   GemmTile           <width, block, activation bits, profile Q, three-word
    #                       accumulators, mf16a output> (the BSMF GEMM)
    #   GemmMfwTile64x64*  <width, mf16a output, activation bits, profile Q>
    #                       (MF weights without blocks, formats/mfw.hpp)
    #   Gemv*              <width, block, tokens, rows per warp, activation
    #                       bits>

    # The elementwise kernel SwiGlu (ops/swiglu.cuh) has the arguments <bits of
    # the gate, bits of the up projection (0: SiLU), probe, peak pass>.

    @property
    def elementwise(self) -> bool:
        return self.function == "SwiGlu"

    @property
    def tile(self) -> bool:
        """True for the BSMF GEMM kernel."""
        return self.function == "GemmTile"

    @property
    def tile_shape(self) -> tuple:
        """The (weight rows, tokens) of the CTA of a GemmTile: 16 thread rows of
        4 rows (2 with two weight planes) and 8 thread columns of 4 tokens (2
        with three-word accumulators)."""
        return (
            16 * (4 if self.weight_planes == 1 else 2),
            8 * (2 if self.args[4] else 4),
        )

    @property
    def op(self) -> str:
        if self.elementwise:
            return "silu" if self.args[1] == 0 else "swiglu"
        return "gemm" if self.function.startswith("Gemm") else "gemv"

    @property
    def mfw(self) -> bool:
        """True for the tile of the MF weights without blocks."""
        return self.function.startswith("GemmMfw")

    @property
    def width(self) -> int:
        return self.args[0]

    @property
    def block(self) -> int:
        """The block of the weights; the chunk of 32 for MF weights."""
        return 32 if self.mfw else self.args[1]

    @property
    def act_bits(self) -> int:
        if self.tile or self.mfw:
            return self.args[2]
        return self.args[4]

    @property
    def profile_q(self) -> bool:
        """True for a kernel of the weights of profile Q (tiles only)."""
        return (self.tile or self.mfw) and bool(self.args[3])

    @property
    def weight_planes(self) -> int:
        """The int8 planes of a weight: three for MF16, two for MF8 and for
        MF6 of profile Q."""
        if self.width == 16:
            return 3
        if self.width == 8:
            return 2
        return 2 if self.width == 6 and self.profile_q else 1

    @property
    def mf16a_out(self) -> bool:
        if self.tile:
            return bool(self.args[5])
        if self.mfw:
            return bool(self.args[1])
        return self.function == "GemvCtaMf16a"

    @property
    def tokens(self) -> int:
        return 0 if self.op == "gemm" or self.elementwise else self.args[2]

    @property
    def rows_per_warp(self) -> int:
        return 0 if self.op == "gemm" or self.elementwise else self.args[3]

    @property
    def threads(self) -> int:
        if self.elementwise:
            return SWIGLU_THREADS
        if self.tile:
            return GEMM_THREADS
        if self.mfw:
            return TILE_THREADS
        if self.function == "GemvCtaMf16a":
            return 32 // self.rows_per_warp * 32
        return WARPS_THREADS

    @property
    def bounded(self) -> bool:
        return self.function in (
            "GemmTile",
            "GemmMfwTile64x64Bounded",
            "GemvWarps",
        )

    @property
    def name(self) -> str:
        """The readable name: <op>_<weights>_x_<acts>_<shape>_<output>.

        The weights of profile Q have the suffix q: bsmf4b16q, mf4q. The MF
        weights without blocks are mf<W>."""
        if self.mfw:
            weights = f"mf{self.width}"
        else:
            weights = f"bsmf{self.width}b{self.block}"
        weights += "q" if self.profile_q else ""
        if self.elementwise:
            probe = {0: "", 1: "_no_memory", 2: "_no_compute"}[self.args[2]]
            gate = f"mf{self.args[0]}a"
            if self.args[1] == 0:
                return f"silu_{gate}_out_mf16a{probe}"
            return f"swiglu_{gate}_x_mf{self.args[1]}a_out_mf16a{probe}"
        acts = f"mf{self.act_bits}a"
        out = "mf16a" if self.mf16a_out else "mf16"
        if self.tile:
            rows, tokens = self.tile_shape
            acc = "acc96" if self.args[4] else "acc64"
            return f"gemm_{weights}_x_{acts}_tile{rows}x{tokens}_{acc}_out_{out}"
        if self.op == "gemm":
            return f"gemm_{weights}_x_{acts}_tile64x64_out_{out}"
        if self.function == "GemvCtaMf16a":
            shape = f"t{self.tokens}_cta{self.threads}"
        else:
            shape = f"t{self.tokens}_r{self.rows_per_warp}"
        return f"gemv_{weights}_x_{acts}_{shape}_out_{out}"


_SYMBOL = re.compile(r"mf::cuda::kernels::(\w+)<([^>]*)>\(")
# The other kernels of the functions of MF-A tensors (kernels/cuda/ops).
_UNANALYZED = ("Elementwise", "Pairwise", "FromRows", "ReduceRows")


def _parse_args(text: str) -> list:
    out = []
    for token in (t.strip() for t in text.split(",")):
        out.append(
            token == "true" if token in ("true", "false") else int(token)
        )
    return out


def demangle(symbols):
    """Returns the demangled names of `symbols`, in order."""
    p = subprocess.run(
        ["c++filt"], input="\n".join(symbols), text=True, capture_output=True
    )
    return p.stdout.splitlines()


def _resources(obj: pathlib.Path):
    out = run([CUOBJDUMP, "--dump-resource-usage", str(obj)], check=False)
    found, symbol = [], None
    for line in out.splitlines():
        m = re.match(r"\s*Function (\S+):", line)
        if m:
            symbol = m.group(1)
            continue
        m = re.search(r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", line)
        if m and symbol:
            found.append((symbol, *map(int, m.groups())))
    return obj, found


def find_kernels(build: pathlib.Path, pattern: str = "") -> list:
    """Returns the kernels of the objects of `build`, matching `pattern`."""
    objs = sorted(build.glob("CMakeFiles/mf_cuda_*.dir/instances/cuda/*.cu.o"))
    if not objs:
        sys.exit(f"no kernel objects under {build}: build the project first")
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        results = list(pool.map(_resources, objs))
    symbols = [s for _, found in results for s, *_ in found]
    names = dict(zip(symbols, demangle(symbols)))
    wanted = re.compile(pattern)
    kernels = []
    for obj, found in results:
        for symbol, regs, stack, smem, local in found:
            m = _SYMBOL.search(names[symbol])
            # Of the functions of MF-A tensors the helpers analyze SwiGlu, not
            # its peak pass (the last argument).
            if (
                not m
                or m.group(1) in _UNANALYZED
                or (m.group(1) == "SwiGlu" and m.group(2).endswith("true"))
            ):
                continue
            kernel = Kernel(
                symbol,
                m.group(1),
                _parse_args(m.group(2)),
                obj,
                regs,
                stack,
                smem,
                local,
            )
            if wanted.search(kernel.name):
                kernels.append(kernel)
    return sorted(kernels, key=lambda k: k.name)


class Gpu:
    """The installed GPU through the driver API (ctypes, no CUDA toolkit)."""

    ATTRIBUTES = {
        "sms": 16,
        "max_threads_per_sm": 39,
        "clock_khz": 13,
        "mem_clock_khz": 36,
        "bus_bits": 37,
        "l2_bytes": 38,
        "smem_per_sm": 81,
        "regs_per_sm": 82,
        "max_blocks_per_sm": 106,
        "cc_major": 75,
        "cc_minor": 76,
        "warp": 10,
    }

    def __init__(self, ordinal: int = 0):
        self.cuda = ctypes.CDLL("libcuda.so.1")
        self._check(self.cuda.cuInit(0))
        device = ctypes.c_int()
        self._check(self.cuda.cuDeviceGet(ctypes.byref(device), ordinal))
        name = ctypes.create_string_buffer(128)
        self._check(self.cuda.cuDeviceGetName(name, 128, device))
        self.name = name.value.decode()
        for key, attribute in self.ATTRIBUTES.items():
            value = ctypes.c_int()
            self._check(
                self.cuda.cuDeviceGetAttribute(
                    ctypes.byref(value), attribute, device
                )
            )
            setattr(self, key, value.value)
        context = ctypes.c_void_p()
        self._check(self.cuda.cuCtxCreate_v2(ctypes.byref(context), 0, device))
        self.peak_dram_gbs = (
            2.0 * self.mem_clock_khz * 1e3 * self.bus_bits / 8 / 1e9
        )

    def _check(self, status: int) -> None:
        if status != 0:
            sys.exit(f"CUDA driver error {status}")

    def ctas_per_sm(
        self, cubin: bytes, symbol: str, threads: int, dynamic_smem: int = 0
    ) -> int:
        """Returns the CTAs that fit an SM (the occupancy API of the driver)."""
        module, function = ctypes.c_void_p(), ctypes.c_void_p()
        self._check(self.cuda.cuModuleLoadData(ctypes.byref(module), cubin))
        self._check(
            self.cuda.cuModuleGetFunction(
                ctypes.byref(function), module, symbol.encode()
            )
        )
        count = ctypes.c_int()
        self._check(
            self.cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                ctypes.byref(count), function, threads, dynamic_smem
            )
        )
        self.cuda.cuModuleUnload(module)
        return count.value


def extract_cubin(obj: pathlib.Path) -> bytes:
    """Returns the sm_61 cubin embedded in the object `obj`."""
    with tempfile.TemporaryDirectory() as tmp:
        run([CUOBJDUMP, "-xelf", "all", str(obj)], cwd=tmp, check=False)
        cubins = sorted(pathlib.Path(tmp).glob("*.cubin"))
        if not cubins:
            sys.exit(f"no cubin in {obj}")
        return cubins[0].read_bytes()


def compile_command(build: pathlib.Path, obj: pathlib.Path) -> list:
    """Returns the nvcc command that builds `obj`, as the build runs it."""
    rel = obj.relative_to(build)
    text = run(["ninja", "-C", str(build), "-t", "commands", str(rel)])
    command = [line for line in text.splitlines() if "nvcc" in line][-1]
    return shlex.split(command)


def compile_cubin(
    build: pathlib.Path,
    obj: pathlib.Path,
    out: pathlib.Path,
    lineinfo: bool = True,
) -> None:
    """Compiles the source of `obj` to a cubin with line info, same flags."""
    command = compile_command(build, obj)
    kept, skip = [], False
    for token in command:
        if skip:
            skip = False
        elif token in ("-MT", "-MF"):
            skip = True  # Keep the build's depfile.
        elif token.startswith("--generate-code="):
            arch = re.search(r"compute_(\d+)", token).group(1)
            kept.append(f"--generate-code=arch=compute_{arch},code=sm_{arch}")
        elif token not in ("-c", "-MD"):
            kept.append(token)
    kept[kept.index("-o") + 1] = str(out)
    kept += ["-cubin"] + (["-lineinfo"] if lineinfo else [])
    run(kept, cwd=build)


def _cache_value(build: pathlib.Path, key: str) -> str:
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if line.startswith(key + ":"):
            return line.split("=", 1)[1]
    return ""


def probe_binary(build: pathlib.Path, variant: str, kernel) -> pathlib.Path:
    """Returns the probe_cuda of `variant` for the formats of `kernel`.

    "full" is the probe of the build itself. The probe variants (no_memory,
    no_compute, count) are built on demand in build/probe/, one tree per
    format pair: only its kernels are compiled, a few seconds each.
    """
    if variant == "full":
        return build / "bench" / "probe_cuda"
    weights = (
        f"mfw{kernel.width}"
        if kernel.mfw
        else f"bsmf{kernel.width}b{kernel.block}"
    )
    name = f"{variant}-{weights}-mf{kernel.act_bits}a"
    tree = ROOT / "build" / "probe" / name
    if not (tree / "build.ninja").exists():
        run(
            [
                "cmake",
                "-S",
                str(ROOT),
                "-B",
                str(tree),
                "-G",
                "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DMF_CUDA=ON",
                "-DMF_BUILD_TESTS=OFF",
                "-DMF_BUILD_BENCH=ON",
                "-DMF_INSTALL=OFF",
                f"-DMF_PROBE={variant.upper()}",
                # The tree of an MF weights kernel has no BSMF kernels.
                "-DMF_WEIGHTS="
                + (
                    "none"
                    if kernel.mfw
                    else f"bsmf{kernel.width}_b{kernel.block}"
                ),
                f"-DMF_ACTS=mf{kernel.act_bits}a",
                "-DCMAKE_CXX_COMPILER="
                f"{_cache_value(build, 'CMAKE_CXX_COMPILER')}",
                "-DCMAKE_CUDA_COMPILER="
                f"{_cache_value(build, 'CMAKE_CUDA_COMPILER')}",
                "-DCMAKE_CUDA_HOST_COMPILER="
                f"{_cache_value(build, 'CMAKE_CUDA_HOST_COMPILER')}",
            ]
        )
    run(
        [
            "cmake",
            "--build",
            str(tree),
            "--target",
            "probe_cuda",
            "-j",
            str(os.cpu_count()),
        ]
    )
    return tree / "bench" / "probe_cuda"


def run_probe(binary: pathlib.Path, arguments: list, device: int) -> dict:
    """Runs a probe and returns the merged JSON objects of its output."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device))
    p = subprocess.run(
        [str(binary)] + [str(a) for a in arguments],
        capture_output=True,
        text=True,
        env=env,
    )
    if p.returncode != 0:
        sys.exit(f"{binary} {' '.join(map(str, arguments))}\n{p.stderr}")
    merged = {}
    for line in p.stdout.splitlines():
        if line.startswith("{"):
            merged.update(json.loads(line))
    return merged


def probe_arguments(kernel, m: int, k: int, tile_tokens: int) -> list:
    """Returns the probe options that run exactly `kernel` on an m x k tensor.

    The tile runs with --tile-only on tile_tokens tokens; a GEMV kernel on
    its own number of tokens, with its rows per warp.
    """
    arguments = ["--w", kernel.width]
    if kernel.mfw:
        arguments += ["--mfw"]
    else:
        arguments += ["--b", kernel.block]
    arguments += [
        "--x",
        kernel.act_bits,
        "--out",
        "a" if kernel.mf16a_out else "s",
        "--m",
        m,
        "--k",
        k,
    ]
    if kernel.profile_q:
        arguments += ["--profile", "q"]
    if kernel.op == "gemm":
        return arguments + ["--n", tile_tokens, "--tile-only"]
    arguments += ["--n", kernel.tokens]
    if kernel.function != "GemvCtaMf16a":
        arguments += ["--rows-per-warp", kernel.rows_per_warp]
    return arguments


def calibration(build: pathlib.Path, gpu, device: int) -> dict:
    """Returns the ceilings of the GPU, measured once and cached."""
    name = gpu.name.replace(" ", "_")
    path = ROOT / "build" / "probe" / f"calibration-{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    probe = build / "bench" / "probe_cuda"
    result = {}
    for what in ("dram", "dp4a"):
        result.update(run_probe(probe, ["--calibrate", what], device))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    return result
