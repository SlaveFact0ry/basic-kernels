#!/usr/bin/env bash
# The machine code of a Tenstorrent compute kernel on its three TRISC processors, read from the ELF files the TT runtime
# compiled into the build's kernel cache and disassembled by the objdump of the SFPI toolchain the runtime compiles
# with. It reads files only: no device is opened, so it needs no device check. A kernel is compiled the first time a
# run uses it: on a fresh build run it once first, e.g. (a device command, through the wrapper)
#
#   uv run python scripts/with_device.py tt --wait 30 -- \
#       uv run python scripts/profile_tt.py op00_saxpy naive cases/op00_saxpy/n1x
#
# Usage: scripts/tt_disasm.sh [--build-dir DIR] KERNEL
#
#   --build-dir  the bk_tt build: DIR; without it $BK_BUILD_DIR, else build/tt (the runners' rule: tests/conftest.py,
#                runner_path; scripts/timer_check.py does the same). Its kernel cache is DIR/tt-cache, which bk_tt
#                gives the TT runtime as TT_METAL_CACHE (backends/tt/op.h).
#   KERNEL       the stem of the compute kernel's source file, e.g. op00_saxpy_naive for
#                backends/tt/kernels/compute/op00_saxpy_naive.cpp: the runtime names the kernel's cache directory
#                after it.
#
# The cache holds a kernel at DIR/tt-cache/tt-metal-cache<build key>/kernels/KERNEL/<kernel hash>/trisc<N>/. The build
# key follows the runtime's compile options for every kernel (bk_tt turns the device profiler on for timed kernel runs
# only, and the profiler is one of them), the kernel hash the kernel's own (its circular buffers' formats, its math
# fidelity and other compute settings, its defines and compile-time arguments), so a kernel may have several
# directories: every one is shown, in sorted order. trisc0 unpacks, trisc1 does the math (the FPU's and the SFPU's
# instructions), trisc2 packs: the runtime compiles the kernel source once per TRISC as chlkc_unpack.cpp, chlkc_math.cpp
# and chlkc_pack.cpp, next to the trisc<N>/ directories. Of each TRISC the script disassembles trisc<N>.elf.xip.elf, the
# ELF as the runtime loads it onto the core (execute in place: it rewrites the few instructions that form an absolute
# address to form it from the program counter, and writes this copy when it loads the kernel); trisc<N>.elf, the
# linker's output, differs from it in those instructions only.
#
# The disassembler is `riscv-tt-elf-objdump -d`, runtime/sfpi/compiler/bin/riscv-tt-elf-objdump in the TT-Metalium root
# bk_tt uses: $TT_METAL_RUNTIME_ROOT, else the checkout the build was configured with (BK_TT_METAL_HOME in
# DIR/CMakeCache.txt). It decodes the Tensix instructions (tt*, the SFPU's sfp*) with no option: the ELFs declare the
# Tensix extension in their RISC-V attributes. The root's path is never printed (it is replaced in objdump's messages).
#
# Prints a "#" line naming the cache and the number of ELF files, then for each a "## trisc<N> (<role>): <path>" line,
# the path from DIR, followed by objdump's disassembly from its first "Disassembly of section" line (its file header
# left out).
#
# Exit status: 0 printed; 1 no TRISC ELF of KERNEL in the cache (the message says how a kernel is compiled, or that
# KERNEL is a data movement kernel, which has none), the build's CMakeCache.txt or the disassembler missing, or objdump
# failed; 2 a usage error.
set -u

REPOSITORY="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OBJDUMP="runtime/sfpi/compiler/bin/riscv-tt-elf-objdump"
ROOT_SHOWN="<TT-Metalium root>"
USAGE="usage: scripts/tt_disasm.sh [--build-dir DIR] KERNEL"
FIRST_RUN="a kernel is compiled the first time a run uses it: run it once, e.g. \
uv run python scripts/with_device.py tt --wait 30 -- uv run python scripts/profile_tt.py <op> <variant> <case_dir>"

usage_error() {
  echo "$USAGE" >&2
  echo "tt_disasm.sh: error: $1" >&2
  exit 2
}
fail() {
  echo "tt_disasm.sh: $1" >&2
  exit 1
}

build_dir="" kernel="" have_kernel=0
while [ $# -gt 0 ]; do
  case "$1" in
    --build-dir) [ $# -ge 2 ] || usage_error "--build-dir needs a directory"; build_dir="$2"; shift 2 ;;
    --build-dir=*) build_dir="${1#--build-dir=}"; shift ;;
    -h|--help) echo "$USAGE"; exit 0 ;;
    -*) usage_error "unknown option $1" ;;
    *) [ "$have_kernel" -eq 0 ] || usage_error "one KERNEL only (got '$kernel' and '$1')"
       kernel="$1"; have_kernel=1; shift ;;
  esac
done
[ "$have_kernel" -eq 1 ] || usage_error "KERNEL is needed (the stem of a compute kernel's source file)"
[[ "$kernel" =~ ^[A-Za-z0-9_]+$ ]] || usage_error "'$kernel' is not a kernel name (letters, digits, _)"

if [ -n "$build_dir" ]; then
  build="$build_dir"
elif [ -n "${BK_BUILD_DIR:-}" ]; then
  build="$BK_BUILD_DIR"
else
  build="$REPOSITORY/build/tt"
fi
build="${build%/}"
shown_build="${build#"$REPOSITORY/"}"
cache="$build/tt-cache"

# The ELF files: <cache>/tt-metal-cache<build key>/kernels/KERNEL/<kernel hash>/trisc<N>/trisc<N>.elf.xip.elf.
trisc_files() {  # the files trisc<N>/trisc<N><suffix> of KERNEL's directories in the cache, sorted
  find "$cache" -mindepth 6 -maxdepth 6 -type f -path "$cache/*/kernels/$kernel/*/trisc[0-9]/trisc[0-9]$1" |
    LC_ALL=C sort
}
elfs=()
if [ -d "$cache" ]; then
  while IFS= read -r path; do
    elfs+=("$path")
  done < <(trisc_files ".elf.xip.elf")
fi
if [ ${#elfs[@]} -eq 0 ]; then
  [ -d "$cache" ] || fail "$shown_build/tt-cache is not there: no kernel has been compiled with this build; $FIRST_RUN"
  linked="$(trisc_files ".elf" | head -1)"
  others="$(find "$cache" -mindepth 5 -maxdepth 5 -type d -path "$cache/*/kernels/$kernel/*/*" -printf '%f\n' |
              LC_ALL=C sort -u | tr '\n' ' ')"
  if [ -n "$linked" ]; then
    fail "$kernel has trisc<N>.elf in $shown_build/tt-cache but no trisc<N>.elf.xip.elf, which the TT runtime writes \
when it loads the kernel (unless TT_METAL_DISABLE_XIP_DUMP is set); run it once more without that variable"
  elif [ -n "$others" ]; then
    fail "$kernel has no TRISC ELF in $shown_build/tt-cache: it is a data movement kernel (its directories: \
${others% }), which this script does not disassemble"
  fi
  fail "no TRISC ELF of $kernel in $shown_build/tt-cache; $FIRST_RUN"
fi

# The disassembler, in the root bk_tt uses; the root's path is never printed.
if [ -n "${TT_METAL_RUNTIME_ROOT:-}" ]; then
  root="$TT_METAL_RUNTIME_ROOT" root_from="\$TT_METAL_RUNTIME_ROOT"
else
  [ -f "$build/CMakeCache.txt" ] || fail "$shown_build/CMakeCache.txt is missing, so the TT-Metalium root is not known \
(configure the build, or set TT_METAL_RUNTIME_ROOT)"
  root="$(sed -n 's/^BK_TT_METAL_HOME:[A-Z]*=//p' "$build/CMakeCache.txt" | head -1)"
  root_from="BK_TT_METAL_HOME in $shown_build/CMakeCache.txt"
  [ -n "$root" ] || fail "$shown_build/CMakeCache.txt has no BK_TT_METAL_HOME (not a tt preset build?)"
fi
root="${root%/}"
objdump="$root/$OBJDUMP"
[ -x "$objdump" ] || fail "the disassembler $OBJDUMP is not in the TT-Metalium root ($root_from)"

role() {
  case "$1" in
    trisc0) echo "unpack" ;;
    trisc1) echo "math" ;;
    trisc2) echo "pack" ;;
    *) echo "unknown" ;;
  esac
}

echo "# tt_disasm: $shown_build/tt-cache: ${#elfs[@]} TRISC ELF file(s) of $kernel (riscv-tt-elf-objdump -d, the SFPI" \
     "toolchain's)"
for elf in "${elfs[@]}"; do
  relative="${elf#"$build/"}"
  processor="$(basename "$(dirname "$elf")")"
  disassembly="$("$objdump" -d "$elf" 2>&1)"
  status=$?
  if [ $status -ne 0 ]; then
    fail "riscv-tt-elf-objdump -d $relative failed (exit $status):
${disassembly//"$root"/"$ROOT_SHOWN"}"
  fi
  echo "## $processor ($(role "$processor")): $relative"
  printf '%s\n' "${disassembly//"$root"/"$ROOT_SHOWN"}" | awk 'shown || /^Disassembly of section / { shown = 1 } shown'
done
