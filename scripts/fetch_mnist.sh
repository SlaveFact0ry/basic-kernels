#!/usr/bin/env bash
# Downloads the four MNIST .gz files from the deep-learning-from-scratch repository at a fixed
# commit and checks the SHA-256 of each. This repository does not redistribute the data
# (THIRD_PARTY_NOTICES.md); dataset/ is gitignored apart from its placeholder.
#
# A file that is already present and matches its SHA-256 is not downloaded again. A present
# file that does not match is removed and downloaded again. Each download goes to a temporary
# directory inside the destination and is moved into place only after its SHA-256 matches, so
# the destination never keeps a file that failed verification.
#
# Usage: scripts/fetch_mnist.sh [DEST_DIR]
#   DEST_DIR: where the four files are written; default: dataset/ at the repository root
# Output: one line per file on stdout; failures and a failure summary on stderr.
# Exit status: 0 all four files are present and match, 1 a download or a SHA-256 check failed,
# 2 the fetch could not run (usage error, missing tool, unusable destination).
set -euo pipefail

readonly EXIT_FAILED=1
readonly EXIT_CANNOT_RUN=2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly SCRIPT_DIR
readonly DEFAULT_DEST_DIR="${SCRIPT_DIR}/../dataset"

# Raw URLs pinned to a commit: the content at a commit cannot change, unlike a branch.
readonly UPSTREAM_REPO="WegraLee/deep-learning-from-scratch"
readonly UPSTREAM_COMMIT="4fafa7151783f31c9ebc8fb24a4193dfb0e0a2ec"
readonly BASE_URL="https://raw.githubusercontent.com/${UPSTREAM_REPO}/${UPSTREAM_COMMIT}/dataset"

# SHA-256 and name of each file at UPSTREAM_COMMIT, in `sha256sum` output format.
readonly FILES=(
  "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609  train-images-idx3-ubyte.gz"
  "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c  train-labels-idx1-ubyte.gz"
  "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6  t10k-images-idx3-ubyte.gz"
  "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6  t10k-labels-idx1-ubyte.gz"
)

readonly CONNECT_TIMEOUT_S=30
readonly MAX_TIME_PER_FILE_S=600

temp_dir="" # downloads before verification; removed on exit

die() {
  printf 'fetch_mnist: %s\n' "$*" >&2
  exit "${EXIT_CANNOT_RUN}"
}

cleanup() {
  if [[ -n "${temp_dir}" ]]; then
    rm -rf -- "${temp_dir}"
  fi
}

# Prints the SHA-256 of a file.
# Arguments: $1 path
sha256_of() {
  local output
  output="$(sha256sum <"$1")" || return 1
  printf '%s\n' "${output%% *}"
}

# Makes one file present and verified in the destination.
# Arguments: $1 expected SHA-256, $2 file name, $3 destination directory
# Returns: 0 the file is in place and matches, 1 it is not (the reason is on stderr; any file
# that failed verification has been removed)
# Called as a condition, so errexit is off here and every command is checked explicitly.
fetch_file() {
  local expected="$1"
  local name="$2"
  local dest_dir="$3"
  local target="${dest_dir}/${name}"
  local download="${temp_dir}/${name}"
  local url="${BASE_URL}/${name}"
  local actual

  if [[ -e "${target}" ]]; then
    if ! actual="$(sha256_of "${target}")"; then
      printf 'fetch_mnist: %s: cannot read the present file\n' "${name}" >&2
      return 1
    fi
    if [[ "${actual}" == "${expected}" ]]; then
      printf 'fetch_mnist: %s: already present, SHA-256 matches; not downloaded\n' "${name}"
      return 0
    fi
    printf 'fetch_mnist: %s: present file has SHA-256 %s, expected %s; removing it\n' \
      "${name}" "${actual}" "${expected}" >&2
    if ! rm -f -- "${target}"; then
      printf 'fetch_mnist: %s: cannot remove the present file\n' "${name}" >&2
      return 1
    fi
  fi

  printf 'fetch_mnist: %s: downloading %s\n' "${name}" "${url}"
  if ! curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
    --connect-timeout "${CONNECT_TIMEOUT_S}" --max-time "${MAX_TIME_PER_FILE_S}" \
    --output "${download}" "${url}"; then
    rm -f -- "${download}"
    printf 'fetch_mnist: %s: download failed; nothing was written to %s\n' \
      "${name}" "${dest_dir}" >&2
    return 1
  fi

  if ! actual="$(sha256_of "${download}")"; then
    rm -f -- "${download}"
    printf 'fetch_mnist: %s: cannot read the downloaded file\n' "${name}" >&2
    return 1
  fi
  if [[ "${actual}" != "${expected}" ]]; then
    rm -f -- "${download}"
    printf 'fetch_mnist: %s: SHA-256 mismatch: expected %s, got %s; the download was discarded\n' \
      "${name}" "${expected}" "${actual}" >&2
    return 1
  fi

  if ! mv -f -- "${download}" "${target}"; then
    printf 'fetch_mnist: %s: cannot move the verified download to %s\n' "${name}" "${target}" >&2
    return 1
  fi
  printf 'fetch_mnist: %s: downloaded, SHA-256 matches\n' "${name}"
}

main() {
  local dest_dir tool entry expected name
  local failures=0

  if (($# > 1)); then
    die "usage: fetch_mnist.sh [DEST_DIR]"
  fi
  dest_dir="${1:-${DEFAULT_DEST_DIR}}"

  for tool in curl sha256sum mktemp; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
      die "${tool} is required but was not found"
    fi
  done

  mkdir -p -- "${dest_dir}" || die "cannot create ${dest_dir}"
  dest_dir="$(cd -- "${dest_dir}" && pwd)" || die "cannot enter ${dest_dir}"

  trap cleanup EXIT
  temp_dir="$(mktemp -d "${dest_dir}/.fetch_mnist.XXXXXX")" ||
    die "cannot create a temporary directory in ${dest_dir}"

  for entry in "${FILES[@]}"; do
    read -r expected name <<<"${entry}"
    if ! fetch_file "${expected}" "${name}" "${dest_dir}"; then
      failures=$((failures + 1))
    fi
  done

  if ((failures > 0)); then
    printf 'fetch_mnist: %d of %d files failed; %s keeps only files that match their SHA-256\n' \
      "${failures}" "${#FILES[@]}" "${dest_dir}" >&2
    return "${EXIT_FAILED}"
  fi
  printf 'fetch_mnist: all %d files in %s match their SHA-256\n' "${#FILES[@]}" "${dest_dir}"
}

main "$@"
