#!/usr/bin/env bash
# The machine code (SASS) of the CUDA runner's kernels, read from the built program by `cuobjdump -sass`. It reads the
# ELF only: no device is opened, so it needs no device check.
#
# Usage: scripts/sass_dump.sh [--build-dir DIR] [NAME]
#
#   --build-dir  the runner is DIR/bin/bk_cuda; without it $BK_BUILD_DIR/bin/bk_cuda, else build/cuda/bin/bk_cuda
#                (the tests' rule: tests/conftest.py, runner_path; scripts/timer_check.py does the same)
#   NAME         only the kernels whose name (as cuobjdump prints it, mangled) contains NAME
#
# Prints a "#" line naming the runner and the number of kernels shown, then for each kernel its "Function : <name>"
# line and its SASS, as cuobjdump prints them (the fat binary's headers left out). cuobjdump comes from PATH.
#
# Exit status: 0 the SASS was printed; 1 the runner or cuobjdump is missing, cuobjdump failed, or no kernel's name
# contains NAME (the names there are listed); 2 a usage error.
set -u

REPOSITORY="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
USAGE="usage: scripts/sass_dump.sh [--build-dir DIR] [NAME]"

usage_error() {
  echo "$USAGE" >&2
  echo "sass_dump.sh: error: $1" >&2
  exit 2
}

build_dir="" name="" have_name=0
while [ $# -gt 0 ]; do
  case "$1" in
    --build-dir) [ $# -ge 2 ] || usage_error "--build-dir needs a directory"; build_dir="$2"; shift 2 ;;
    --build-dir=*) build_dir="${1#--build-dir=}"; shift ;;
    -h|--help) echo "$USAGE"; exit 0 ;;
    -*) usage_error "unknown option $1" ;;
    *) [ "$have_name" -eq 0 ] || usage_error "one NAME at most (got '$name' and '$1')"; name="$1"; have_name=1; shift ;;
  esac
done
[ "$have_name" -eq 0 ] || [ -n "$name" ] || usage_error "NAME is empty"

if [ -n "$build_dir" ]; then
  runner="$build_dir/bin/bk_cuda"
elif [ -n "${BK_BUILD_DIR:-}" ]; then
  runner="$BK_BUILD_DIR/bin/bk_cuda"
else
  runner="$REPOSITORY/build/cuda/bin/bk_cuda"
fi
shown_runner="${runner#"$REPOSITORY/"}"
if [ ! -f "$runner" ]; then
  echo "sass_dump.sh: runner $shown_runner is missing (cmake --preset cuda && cmake --build --preset cuda," \
       "or --build-dir or \$BK_BUILD_DIR)" >&2
  exit 1
fi
if ! command -v cuobjdump > /dev/null; then
  echo "sass_dump.sh: cuobjdump is not on PATH (it comes with the CUDA toolkit, in its bin/)" >&2
  exit 1
fi

sass="$(cuobjdump -sass "$runner" 2>&1)"
status=$?
if [ $status -ne 0 ]; then
  echo "sass_dump.sh: cuobjdump -sass $shown_runner failed (exit $status):" >&2
  echo "$sass" >&2
  exit 1
fi

# Each kernel: from its "Function : <name>" line to the line of dots that ends it.
shown="$(printf '%s\n' "$sass" | awk -v name="$name" '
  /^[ \t]*Function : / { function_name = $3; inside = (name == "" || index(function_name, name) > 0); count += inside }
  inside { print }
  inside && /^[ \t]*\.\.\.\.\.\.\.\.\.\.[ \t]*$/ { inside = 0 }
  END { exit(count == 0) }')"
found=$?
if [ $found -ne 0 ]; then
  if [ -z "$name" ]; then
    echo "sass_dump.sh: $shown_runner holds no kernel (no 'Function :' line in cuobjdump -sass)" >&2
  else
    echo "sass_dump.sh: no kernel of $shown_runner has '$name' in its name; its kernels:" >&2
    printf '%s\n' "$sass" | awk '/^[ \t]*Function : / { print "  " $3 }' >&2
  fi
  exit 1
fi
count="$(printf '%s\n' "$shown" | grep -c '^[[:space:]]*Function : ')"
echo "# sass_dump: $shown_runner: $count kernel(s)${name:+ whose name contains '$name'} (cuobjdump -sass)"
printf '%s\n' "$shown"
