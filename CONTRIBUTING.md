# Contributing

Bug reports, fixes and new kernels are welcome. Open an issue before a large
change, so that the design is agreed on before the code is written.

## Build and test

```
cmake --preset cpu                 # CPU kernels only; --preset release adds CUDA
cmake --build --preset cpu
ctest --preset cpu
```

Every test compares results bit for bit with a scalar reference or with exact
integers computed in Python, so a change must keep the results identical, not
close. [tests/README.md](tests/README.md) describes the tests and the mutation
presets: a mutation build must fail its tests, which shows that the tests can
see the defect they guard against.

## Style

The code follows [docs/styleguide.txt](docs/styleguide.txt), which is the Google
C++ style with 80 columns. `.clang-format` and `.clang-tidy` enforce it:

```
clang-format -i <files>
tools/lint.sh                      # strict GCC warnings, clang-tidy, cppcheck
```

Python is formatted with `black -l 80`. Every source file starts with the SPDX
identifier and the copyright line of the existing files.

## Changes

- A change does one thing, with the tests that show it.
- A kernel change comes with its numbers: the helpers in `helpers/cuda` check
  registers, occupancy and memory movement ([usage/testing.md](usage/testing.md)).
- A contribution is licensed under the AGPL-3.0-only, the license of the
  repository ([LICENSE](LICENSE)). By submitting it you confirm that you wrote it
  or have the right to submit it, and you grant the copyright holder the right to
  license it also under other terms, including the commercial license
  ([COMMERCIAL.md](COMMERCIAL.md)). You keep the copyright of your contribution.
- The result of an operation is the exact value rounded once; a patch that
  makes a result depend on the device, the kernel or the thread count is a
  bug, whatever it gains in speed (with exceptions for specific hardware optimizations).
