# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
# Copyright 2026 Ivan K. (Simple Rose)
"""The decoder crosscheck must refuse incomplete and duplicate dumps.
Usage: python3 tests/reference/t_crosscheck.py <core_dump_codes>
"""
import pathlib
import subprocess
import sys
import tempfile

dump = subprocess.run(
    [sys.argv[1]], capture_output=True, text=True, check=True
).stdout
lines = dump.splitlines(keepends=True)
checker = pathlib.Path(__file__).with_name("crosscheck.py")
fails = 0
with tempfile.TemporaryDirectory() as tmp:
    path = pathlib.Path(tmp) / "codes.txt"
    for name, data in (
        ("empty", ""),
        ("missing", "".join(lines[:-1])),
        ("duplicate", dump + lines[0]),
        ("replaced", "".join(lines[:-1]) + lines[0]),
        ("format", "8 0 0 0 0\n"),
        ("code", "0 16 0 0 0\n"),
    ):
        path.write_text(data)
        result = subprocess.run(
            [sys.executable, str(checker), str(path)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 1:
            fails += 1
            print(f"FAIL {name}: exit {result.returncode}, expected 1")
print(f"crosscheck invalid dumps: 6 checks, {fails} failures")
sys.exit(fails != 0)
