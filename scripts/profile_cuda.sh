#!/usr/bin/env bash
# One kernel run of the CUDA runner under Nsight Compute (ncu): every kernel the run launches, profiled, and ncu's
# summary of each. A device command: start it through the wrapper, which checks the RTX 3090 first,
#
#   uv run python scripts/with_device.py cuda --wait 30 -- scripts/profile_cuda.sh op00_saxpy naive cases/op00_saxpy/n1x
#
# and the script starts ncu through the wrapper as well (scripts/with_device.py cuda -- ncu ...), so a direct start is
# checked too. Never put either in a pipeline or before `&&` (the wrapper's docstring says why: a pipeline loses its
# verdict, and a command after `&&` starts with no check of its own).
#
# Usage: scripts/profile_cuda.sh [--build-dir DIR] [--out-dir DIR] [--clock-control VALUE] OP VARIANT CASE_DIR
#
#   --build-dir  the runner is DIR/bin/bk_cuda; without it $BK_BUILD_DIR/bin/bk_cuda, else build/cuda/bin/bk_cuda
#                (the tests' rule: tests/conftest.py, runner_path)
#   --out-dir    default out/profile_cuda: everything goes to <out-dir>/OP/VARIANT/<case>/, the case being CASE_DIR's
#                last component: the report OP_VARIANT.ncu-rep, the run's own output in run/, ncu's output in
#                ncu.log, and ncu's temporary files in tmp/ (TMPDIR; removed when empty). The script marks that
#                directory as its own (MARKER) and empties only a directory with that mark before it runs again; a
#                directory that holds files and no mark, or is not a directory of its own (a symbolic link, a file),
#                is refused, exit 1, nothing deleted or made.
#   --clock-control
#                passed to ncu as its --clock-control: none (the default here) or base (CLOCK_CONTROL), the values of
#                `ncu --help` under which ncu profiles; any other is a usage error, ncu's reset ("Reset GPU clocks and
#                exit") included, since it is not a profiling mode and is not passed on. none: "Don't lock clocks".
#                base ("Lock GPU clocks to base", ncu's own default) changes the GPU's clock state for the run;
#                choosing it is the user's decision, and the output says that it changes the clock state.
#
# The run is `bk_cuda run OP --variant VARIANT --case CASE_DIR --out <dir>/run --warmup 0 --iters 1`, without
# --measure: ncu replays each kernel several times and flushes the caches between the passes, so the run's
# timing.json is not a time to compare (the output says so). Every kernel of the run is profiled (no filter by
# name: a kernel need not be named like its variant). ncu's options: --clock-control as chosen, none by default, so
# that by default no clock setting is changed (ncu's own default, base, locks the GPU clocks while it profiles);
# --cache-control all, its default, said explicitly; -o, so that the report is a file under out/ and not a temporary
# file ncu removes. ncu and uv come from PATH.
#
# Prints the command run (paths from the repository), ncu's version, the clock control used (with, for a value other
# than none, that ncu changes the GPU's clock state for the run) and the cache control, the report's path, ncu's
# output, ncu's summary of each kernel (ncu --import <report> --page details --section SpeedOfLight: one block per
# profiled kernel launch) and the line on the run's timing.json. The script writes no summary file of its own: the
# clock control used is in what it prints (and in its command line, which it prints too).
#
# Exit status: 0 profiled; 75 the device was not available (the wrapper's status, passed on: nothing ran); 1 the
# runner, the case, ncu or uv is missing, the output directory is refused, or ncu or the run failed (ncu's output is
# printed: a permission or compatibility error ends here, and no driver setting is touched); 2 a usage error.
set -u

REPOSITORY="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MARKER=".profile_cuda"
EXIT_NOT_AVAILABLE=75
USAGE="usage: scripts/profile_cuda.sh [--build-dir DIR] [--out-dir DIR] [--clock-control VALUE] OP VARIANT CASE_DIR"
# The values of ncu's --clock-control that this script passes on, each with its text in `ncu --help` (Nsight Compute
# 2024.1.1): the two under which ncu profiles. Its third, reset ("Reset GPU clocks and exit"), profiles nothing.
CLOCK_CONTROL=(none base)
clock_control_help() {
  case "$1" in
    none) printf '%s' "Don't lock clocks" ;;
    base) printf '%s' "Lock GPU clocks to base" ;;
  esac
}

usage_error() {
  echo "$USAGE" >&2
  echo "profile_cuda.sh: error: $1" >&2
  exit 2
}
fail() {
  echo "profile_cuda.sh: $1" >&2
  exit 1
}
shown() {  # a path as printed: from the repository when it is inside it
  case "$1" in
    "$REPOSITORY"/*) printf '%s' "${1#"$REPOSITORY/"}" ;;
    *) printf '%s' "$1" ;;
  esac
}
absolute() {  # an absolute path for $1, as given (not resolved: symbolic links stay as they are)
  case "$1" in
    /*) printf '%s' "$1" ;;
    *) printf '%s' "$PWD/$1" ;;
  esac
}

build_dir="" out_root="$REPOSITORY/out/profile_cuda" clock_control="none"
positional=()
while [ $# -gt 0 ]; do
  case "$1" in
    --build-dir) [ $# -ge 2 ] || usage_error "--build-dir needs a directory"; build_dir="$2"; shift 2 ;;
    --build-dir=*) build_dir="${1#--build-dir=}"; shift ;;
    --out-dir) [ $# -ge 2 ] || usage_error "--out-dir needs a directory"; out_root="$(absolute "$2")"; shift 2 ;;
    --out-dir=*) out_root="$(absolute "${1#--out-dir=}")"; shift ;;
    --clock-control) [ $# -ge 2 ] || usage_error "--clock-control needs a value"; clock_control="$2"; shift 2 ;;
    --clock-control=*) clock_control="${1#--clock-control=}"; shift ;;
    -h|--help) echo "$USAGE"; exit 0 ;;
    -*) usage_error "unknown option $1" ;;
    *) positional+=("$1"); shift ;;
  esac
done
[ -n "$(clock_control_help "$clock_control")" ] ||
  usage_error "--clock-control '$clock_control' is not one of ${CLOCK_CONTROL[*]} (ncu's values under which it \
profiles; its reset, \"Reset GPU clocks and exit\", profiles nothing)"
[ ${#positional[@]} -eq 3 ] || usage_error "OP, VARIANT and CASE_DIR are needed (got ${#positional[@]} arguments)"
op="${positional[0]}" variant="${positional[1]}" case_dir="$(absolute "${positional[2]}")"
for part in "$op" "$variant"; do
  [[ "$part" =~ ^[A-Za-z0-9_]+$ ]] || usage_error "'$part' is not an op or variant name (letters, digits, _)"
done
case_name="$(basename "$case_dir")"

if [ -n "$build_dir" ]; then
  runner="$(absolute "$build_dir")/bin/bk_cuda"
elif [ -n "${BK_BUILD_DIR:-}" ]; then
  runner="$(absolute "$BK_BUILD_DIR")/bin/bk_cuda"
else
  runner="$REPOSITORY/build/cuda/bin/bk_cuda"
fi
[ -f "$runner" ] || fail "runner $(shown "$runner") is missing (cmake --preset cuda && cmake --build --preset cuda, \
or --build-dir or \$BK_BUILD_DIR)"
[ -f "$case_dir/manifest.json" ] || fail "$(shown "$case_dir") is not a case directory (no manifest.json)"
command -v ncu > /dev/null || fail "ncu is not on PATH (Nsight Compute, with the CUDA toolkit)"
command -v uv > /dev/null || fail "uv is not on PATH (it starts scripts/with_device.py)"

# The output directory: refused before anything is deleted or made, and before the device is checked.
out_dir="$out_root/$op/$variant/$case_name"
if [ -L "$out_dir" ] || { [ -e "$out_dir" ] && [ ! -d "$out_dir" ]; }; then
  fail "$(shown "$out_dir") is not a directory of its own (a symbolic link or a file): refused, nothing deleted"
fi
if [ -d "$out_dir" ] && [ ! -f "$out_dir/$MARKER" ] && [ -n "$(ls -A "$out_dir")" ]; then
  fail "$(shown "$out_dir") holds files and no $MARKER (not this script's): refused, nothing deleted"
fi
if [ -d "$out_dir" ]; then  # this script's (marked), or empty: emptied, the mark kept
  find "$out_dir" -mindepth 1 -maxdepth 1 ! -name "$MARKER" -exec rm -rf -- {} + ||
    fail "cannot empty $(shown "$out_dir")"
fi
mkdir -p "$out_dir/tmp" || fail "cannot make $(shown "$out_dir")"
: > "$out_dir/$MARKER"

report="$out_dir/${op}_${variant}"
ncu_command=(ncu --clock-control "$clock_control" --cache-control all -o "$report"
             "$runner" run "$op" --variant "$variant" --case "$case_dir" --out "$out_dir/run" --warmup 0 --iters 1)
shown_command=""
for word in "${ncu_command[@]}"; do shown_command+=" $(shown "$word")"; done
echo "command: uv run python scripts/with_device.py cuda --${shown_command}"
echo "ncu: $(ncu --version | grep -m1 '^Version')"
if [ "$clock_control" = none ]; then
  echo "clock control: none (ncu --help: \"$(clock_control_help none)\"; the default here; ncu's own default, base," \
       "locks the GPU clocks while it profiles)"
else
  echo "clock control: $clock_control (ncu --help: \"$(clock_control_help "$clock_control")\"): chosen with" \
       "--clock-control, not the default none: ncu changes the GPU's clock state for this run"
fi
echo "cache control: all (ncu flushes the GPU caches before each replay pass)"

(cd "$REPOSITORY" && TMPDIR="$out_dir/tmp" uv run python scripts/with_device.py cuda -- "${ncu_command[@]}") \
  > "$out_dir/ncu.log" 2>&1
status=$?
rmdir "$out_dir/tmp" 2> /dev/null
echo "ncu output ($(shown "$out_dir/ncu.log")):"
sed 's/^/  /' "$out_dir/ncu.log"
if [ $status -eq $EXIT_NOT_AVAILABLE ]; then
  echo "profile_cuda.sh: the device was not available: nothing ran (the check's lines above)" >&2
  exit $EXIT_NOT_AVAILABLE
fi
[ $status -eq 0 ] || fail "ncu or the run failed (exit $status): its output is above"
[ -f "$report.ncu-rep" ] || fail "ncu wrote no report $(shown "$report.ncu-rep") (no kernel profiled?)"

echo "report: $(shown "$report.ncu-rep")"
echo "summary of each profiled kernel (ncu --import $(shown "$report.ncu-rep") --page details --section SpeedOfLight):"
summary="$(ncu --import "$report.ncu-rep" --page details --section SpeedOfLight 2>&1)" || fail "ncu --import failed:
$summary"
printf '%s\n' "$summary"
echo "the run's timing.json ($(shown "$out_dir/run/timing.json")) was taken under ncu's kernel replay, measurement" \
     "mode off: not a time to compare"
