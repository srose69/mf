# Contributing

Bug reports, fixes, new kernels and work on [TODO.md](TODO.md) are welcome.

## Tools and automation

I DO NOT CARE whether you use coding agents, autoresearch loops, hand-written
code or any combination of tools. Use whatever helps produce a better library.
The result must follow this repository's rules and preserve its contracts,
working pipelines, numerical correctness and performance. Automation is not a
reason to weaken tests, suppress diagnostics or hide a regression. Review and
validate the patch you submit; the same standards apply regardless of who or what
wrote it.

## Before starting work

Opening or updating an issue **when you take on the work** is strongly encouraged,
not just when the patch is ready. It gives the work a visible owner, keeps design
decisions in one place and helps other contributors avoid implementing the same
thing independently.

Search existing issues and pull requests first. If the task already has an issue,
comment there that you are taking it on and describe your approach. Otherwise,
open a **Work / roadmap task** issue yourself. A short initial description is
enough; expand it as the implementation develops. For a large change, discuss
the design there before committing to an interface or algorithm.

Make the scope clear:

- **Common code:** use `noarch` for architecture-independent formats, APIs,
  reference arithmetic, documentation and shared infrastructure.
- **Architecture-specific work:** name the target architecture and relevant ISA
  or device, such as `x86-64 / AVX-VNNI`, `AArch64 / I8MM` or `CUDA / sm_80`.
  Include multiple targets if the change spans them.
- **Roadmap work:** name the exact TODO section and bullet, with a link when
  possible. Say which part you are taking on if the item covers several tasks.

Titles such as `[noarch] MF tensor Python bindings` or
`[CUDA/sm_80] MFW GEMV kernels` make the issue list easier to scan. State whether
you are starting implementation or proposing an idea. If work is paused or you
stop, leave an update so another contributor can pick it up.

Use the **Bug report** template for reproducible failures. In a pull request,
link the tracking issue and describe the implemented part; close the issue only
when that scope is complete.

## Build and test

```
cmake --preset cpu                 # CPU kernels only; --preset release adds CUDA
cmake --build --preset cpu
ctest --preset cpu
```

Products and MF-A add/mul are checked bit for bit against a scalar reference or
exact integers in Python. Kernel optimizations must preserve those results.
Nonlinear functions have integer-reference and approximation checks; quantizer
changes are evaluated by encoding error and end-to-end quality.
[tests/README.md](tests/README.md) describes the tests and the mutation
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
- A performance change identifies the affected shapes and formats and includes
  a before/after comparison on the target hardware. The CUDA helpers check
  registers, occupancy and memory movement ([usage/testing.md](usage/testing.md)).
- Update the public documentation when an interface or supported format changes.
  Keep the tracking issue and TODO item aligned with what the patch implements.
- A contribution is licensed under the AGPL-3.0-only, the license of the
  repository ([LICENSE](LICENSE)). By submitting it you confirm that you wrote it
  or have the right to submit it, and you grant the copyright holder the right to
  license it also under other terms, including the commercial license
  ([COMMERCIAL.md](COMMERCIAL.md)). You keep the copyright of your contribution.
- Products retain exact accumulation across devices,
  kernels and thread counts. Architecture-specific optimizations use the same
  format and arithmetic semantics as the reference.
