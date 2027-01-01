# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""Per-line report of the register pressure of a kernel (nvdisasm -plr).

The kernel is compiled to a cubin with line info by the command of the build,
nvdisasm gives the live registers of every instruction (-plr) and the chain
of inlined source lines of every instruction (-gi); both are joined by the
address. The result names the lines and the functions where the registers
are, with the call chain, and what to change.
"""
import collections
import dataclasses
import functools
import pathlib
import re
import tempfile

from common import NVDISASM, ROOT, compile_cubin, run

_SECTION = re.compile(r"^//-+ \.text\.(\S+) -+")
_ADDRESS = re.compile(r"/\*([0-9a-f]+)\*/")
_LIVE = re.compile(r"/\*([0-9a-f]+)\*/.*//\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|")
_FRAME = re.compile(r'//## File "([^"]+)", line (\d+)')

# What to do about the register pressure at a function, by name.
ADVICE = {
    "LoadWeights": "decode the chunk in two halves and store each half to "
    "shared memory before the next one (the decoded planes "
    "are live twice otherwise), or keep the codes in shared "
    "memory and decode when the compute phase reads them",
    "LoadActivations": "issue the activation loads after the weights are "
    "stored (ptxas hoists them over the decode)",
    "AccumulatePart": "more parts per block (kParts), one operand plane at "
    "a time, or swizzle the shared tile so one 16-byte "
    "read gives what a dp4a chain needs",
    "ComputeChunk": "fold the sums after every part; a smaller thread tile "
    "(kThreadRows) halves the accumulators",
    "FindScaleBytes": "form the products of two columns at a time, or "
    "recompute them in RoundAndStore instead of holding "
    "BlockProducts",
    "RoundAndStore": "round and store one column at a time",
    "StoreStaticOutputs": "store row by row: the outputs of a row only",
    "Load": "decode word by word and store at once instead of holding the "
    "planes of the whole chunk",
    "ProcessToken": "fewer tokens in flight (the dependency token) or a "
    "smaller row group per warp",
    "LoadChunk": "load the weights of one row at a time",
    "ReduceOverLanes": "reduce in two steps over the halves of the outputs",
    "GemvSums": "fewer rows per warp (GemvTuning)",
    "Fold": "fold each row of sums as soon as its last part is done: the "
    "16 sums and the accumulators are live together in the fold; "
    "for MF8 the product S mu is formed in two words, so fold per "
    "part (sums stay below 2^31) instead of per block",
    "AddProduct": "this is the fold of the GEMM tile (V S in two words): the "
    "sums of the next unit are loaded while it runs, so fewer "
    "units in flight (a smaller group of units) helps",
    "StageTile": "stage the weights after the activations are stored (ptxas "
    "hoists the loads over the decode), or fewer tasks per thread",
    "DotWords": "the loads of the next part are hoisted over this chain: "
    "fewer parts in flight (kParts), or one plane per pass",
    "Dp4a": "the operands of the chain are live across the loop: see "
    "DotWords",
    "Dot": "see DotWords: fewer parts in flight",
}
DEFAULT_ADVICE = (
    "shrink what is live across the loop: process one plane "
    "or one part at a time, stage in shared memory in the "
    "order the next instruction reads it (swizzle)"
)


@dataclasses.dataclass
class Frame:
    file: str
    line: int

    def where(self) -> str:
        try:
            path = pathlib.Path(self.file).relative_to(ROOT)
        except ValueError:
            path = pathlib.Path(self.file)
        return f"{path}:{self.line}"


@functools.lru_cache(maxsize=None)
def _source(path: str):
    try:
        return pathlib.Path(path).read_text().splitlines()
    except OSError:
        return []


_DEFINITION = re.compile(r"^\s*(MF_DEVICE|MF_HOST_DEVICE|__global__)")
_NAME = re.compile(r"\b([A-Za-z_]\w*)\s*(?:<[^()]*>)?\s*\(")


def function_at(frame: Frame) -> str:
    """Returns the name of the function that contains the source line.

    Lines of the CUDA toolkit headers are named by their file.
    """
    if not frame.file.startswith(str(ROOT)):
        return f"[{pathlib.Path(frame.file).name}]"
    lines = _source(frame.file)
    for i in range(min(frame.line, len(lines)) - 1, -1, -1):
        if _DEFINITION.match(lines[i]):
            text = " ".join(lines[i : i + 3])
            names = [
                n
                for n in _NAME.findall(text)
                if n not in ("__launch_bounds__", "static_assert")
            ]
            if names:
                return names[0]
    return "?"


def _sections(text: str):
    """Yields (symbol, lines) of every kernel section of an nvdisasm dump."""
    symbol, lines = None, []
    for line in text.splitlines():
        m = _SECTION.match(line)
        if m:
            if symbol:
                yield symbol, lines
            symbol, lines = m.group(1), []
        elif symbol:
            lines.append(line)
    if symbol:
        yield symbol, lines


def parse_live(text: str, symbol: str) -> dict:
    """Returns {address: live registers} of the kernel `symbol`."""
    for name, lines in _sections(text):
        if name == symbol:
            live = {}
            for line in lines:
                m = _LIVE.search(line)
                if m:
                    live[int(m.group(1), 16)] = int(m.group(2))
            return live
    return {}


_OPCODE = re.compile(r"/\*[0-9a-f]+\*/\s+(?:\{\s+)?(?:@!?\w+\s+)?([A-Z][\w.]*)")


def parse_frames(text: str, symbol: str):
    """Returns ({address: [Frame, ...]}, {address: opcode}) of the kernel.

    The innermost source line comes first in a chain of frames.
    """
    for name, lines in _sections(text):
        if name != symbol:
            continue
        frames, opcodes, block, fresh = {}, {}, [], False
        for line in lines:
            m = _FRAME.search(line)
            if m:
                if not fresh:
                    block, fresh = [], True
                block.append(Frame(m.group(1), int(m.group(2))))
                continue
            m = _ADDRESS.search(line)
            if m:
                fresh = False
                address = int(m.group(1), 16)
                frames[address] = list(block)
                op = _OPCODE.search(line)
                opcodes[address] = op.group(1) if op else ""
        return frames, opcodes
    return {}, {}


@dataclasses.dataclass
class Spot:
    """A source line where the live registers exceed a limit."""

    frame: Frame
    function: str
    peak: int
    instructions: int
    chain: list


@dataclasses.dataclass
class Report:
    peak: int
    spills: list  # Spots of the spill stores and loads (STL, LDL).
    spots: list  # Spots at or near the register limit.


def _spots(groups: dict) -> list:
    spots = []
    for (file, line), items in groups.items():
        count, chain = max(items, key=lambda item: item[0])
        frame = Frame(file, line)
        spots.append(Spot(frame, function_at(frame), count, len(items), chain))
    spots.sort(key=lambda s: (-s.peak, -s.instructions))
    return spots


def analyze(build: pathlib.Path, kernel, limit: int) -> Report:
    """Returns where the registers of `kernel` reach `limit` and where it
    spills."""
    with tempfile.TemporaryDirectory() as tmp:
        cubin = pathlib.Path(tmp) / "kernel.cubin"
        compile_cubin(build, kernel.obj, cubin)
        live = parse_live(
            run([NVDISASM, "-plr", "-lrm", "count", "-c", str(cubin)]),
            kernel.symbol,
        )
        frames, opcodes = parse_frames(
            run([NVDISASM, "-gi", "-c", str(cubin)]), kernel.symbol
        )
    if not live:
        return Report(0, [], [])
    near, spilled = collections.defaultdict(list), collections.defaultdict(list)
    for address, count in live.items():
        chain = frames.get(address, [])
        if not chain:
            continue
        key = (chain[0].file, chain[0].line)
        if count >= limit - 2:
            near[key].append((count, chain))
        if opcodes.get(address) in ("STL", "LDL"):
            spilled[key].append((count, chain))
    return Report(max(live.values()), _spots(spilled), _spots(near))


def suggest(function: str) -> str:
    return ADVICE.get(function, DEFAULT_ADVICE)


def _lines(title: str, spots: list, top: int, noun: str) -> list:
    out = [f"    {title}"] if spots else []
    for spot in spots[:top]:
        chain = " <- ".join(
            f"{function_at(f)} ({f.where()})" for f in spot.chain[:4]
        )
        out.append(
            f"    {spot.frame.where():<44} {spot.peak:>3} live, "
            f"{spot.instructions:>3} {noun}  {spot.function}"
        )
        out.append(f"        call chain: {chain}")
    return out


def format_report(report: Report, limit: int, top: int = 6) -> str:
    """Returns the per-line report as text: lines, call chains, advice."""
    out = [f"    live registers peak at {report.peak} (limit {limit})"]
    out += _lines(
        "spill stores and loads (STL, LDL) at:",
        report.spills,
        top,
        "spill instr",
    )
    out += _lines(
        f"live registers within 2 of the limit at:", report.spots, top, "instr"
    )
    culprits = report.spills or report.spots
    if culprits:
        functions = collections.Counter(s.function for s in culprits)
        name = functions.most_common(1)[0][0]
        out.append(f"    suggest ({name}): {suggest(name)}")
    return "\n".join(out)
