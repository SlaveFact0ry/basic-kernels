#!/usr/bin/env bash
# Checks what would be committed for machine-specific data (CONTEXT §1.11):
# absolute machine paths, the current user name, the host name and token-shaped strings.
#
# Intended use: stage what you will commit (`git add ...`), run this script, and commit only
# when it exits 0. An empty index is an error (exit 2), not a pass: nothing would be checked.
#
# Scope: every index entry (`git ls-files`, which includes staged files), in both its
# staged content and its working-tree content, so neither `git commit` nor `git commit -a`
# can carry a finding. Binary files are scanned as text; their line numbers count newline
# bytes. Not scanned: untracked files (stage them first), file names and commit messages.
#
# Machine values are read at run time and never stored here: the user name (`id -un`),
# the host name (`hostname`), and the paths $HOME, $TT_METAL_HOME and the repository root.
#
# Writes: one scratch file, `out/check_public.XXXXXXXXXX` under the repository root
# (`out/` is created if missing and is gitignored), removed on exit; $TMPDIR is not used.
# It is untracked, so it is neither scanned nor counted as an index entry.
#
# Usage: scripts/check_public.sh
# Output: one `file:line: category[, category]` line per finding on stdout, a summary on stderr.
# Exit status: 0 no findings, 1 findings, 2 the check could not run (including an empty index).
set -euo pipefail

readonly EXIT_FINDINGS=1
readonly EXIT_CANNOT_CHECK=2

# Separates path and line number in finding keys; it does not occur in either.
readonly KEY_SEPARATOR=$'\x1f'

# These directories and paths under them are machine-specific.
# Start: the leading slash must start the path. Portable forms such as `${HOME}/tmp/`,
# `../tmp/` and URL paths do not match; compiler flags such as `-I` followed directly by
# the path do.
# End: the directory name must end at a slash, the end of the line, a character that cannot
# continue a path name, or a period that ends a sentence. Longer names such as `tmpfs` or
# `homepage` do not match.
readonly MACHINE_DIRS='(home|root|tmp|var/tmp|Users|mnt|media)'
readonly PATH_START='(^|[^[:alnum:]_.~$})]|-[[:alpha:]])'
readonly PATH_END='(/|$|[^[:alnum:]_.-]|\.([^[:alnum:]_-]|$))'
readonly MACHINE_PATH_PATTERN="${PATH_START}/${MACHINE_DIRS}${PATH_END}"

# Known token prefixes only; 40-digit hexadecimal commit hashes never match.
readonly TOKEN_PATTERNS=(
  'gh[pousr]_[[:alnum:]]{36}'                                            # GitHub tokens
  'github_pat_[[:alnum:]_]{22,}'                                         # GitHub fine-grained tokens
  'glpat-[[:alnum:]_-]{20}'                                              # GitLab access tokens
  '(^|[^[:alnum:]])(AKIA|ASIA)[[:upper:][:digit:]]{16}([^[:alnum:]]|$)'  # AWS access key IDs
  'xox[abposr]-[[:alnum:]-]{10,}'                                        # Slack tokens
  '-----BEGIN[[:upper:] ]*PRIVATE KEY-----'                              # PEM private keys
)

declare -A findings=()  # "path<KEY_SEPARATOR>line" -> "category[, category]"
grep_output=""          # temporary file for NUL-separated `git grep` output

die() {
  printf 'check_public: %s\n' "$*" >&2
  exit "${EXIT_CANNOT_CHECK}"
}

cleanup() {
  if [[ -n "${grep_output}" ]]; then
    rm -f "${grep_output}"
  fi
}

# Adds a category to the finding at a file line.
# Arguments: $1 path, $2 line number, $3 category
record_finding() {
  local key="$1${KEY_SEPARATOR}$2"
  local category="$3"
  local existing="${findings[${key}]:-}"

  if [[ -z "${existing}" ]]; then
    findings[${key}]="${category}"
  elif [[ ", ${existing}, " != *", ${category}, "* ]]; then
    findings[${key}]="${existing}, ${category}"
  fi
}

# Searches the staged and the working-tree content of every index entry and records each
# matching line under the category.
# Arguments: $1 category, then `git grep` pattern options (-E or -F, -i, -w, -e PATTERN ...)
scan() {
  local category="$1"
  shift
  local content_source status path line_number
  local -a source_options

  for content_source in staged working-tree; do
    source_options=()
    if [[ "${content_source}" == staged ]]; then
      source_options=(--cached)
    fi

    # -a: binary files are searched as text instead of being skipped.
    status=0
    git grep "${source_options[@]}" -z -n -a "$@" >"${grep_output}" || status=$?
    if ((status > 1)); then
      die "git grep failed (exit ${status}) while checking ${category} in ${content_source} content"
    fi

    # With -z -n each match is: path NUL line-number NUL content newline. The content is not
    # used; `read` drops any NUL bytes a binary line contains.
    while IFS= read -r -d '' path && IFS= read -r -d '' line_number && IFS= read -r _; do
      record_finding "${path}" "${line_number}" "${category}"
    done <"${grep_output}"
  done
}

# Prints the findings sorted by path and line number as `path:line: categories`.
print_findings() {
  local key path line_number categories

  for key in "${!findings[@]}"; do
    printf '%s%s%s\n' "${key}" "${KEY_SEPARATOR}" "${findings[${key}]}"
  done |
    sort -t "${KEY_SEPARATOR}" -k1,1 -k2,2n |
    while IFS="${KEY_SEPARATOR}" read -r path line_number categories; do
      printf '%s:%s: %s\n' "${path}" "${line_number}" "${categories}"
    done
}

main() {
  local repo_root user_name host_name entry_count pattern value
  local -a path_value_options=() host_options=() token_options=()

  repo_root="$(git rev-parse --show-toplevel 2>/dev/null)" || die "not inside a git work tree"
  cd "${repo_root}"

  user_name="$(id -un)" || die "cannot read the user name (id -un)"
  host_name="$(hostname)" || die "cannot read the host name (hostname)"
  if [[ -z "${user_name}" || -z "${host_name}" ]]; then
    die "the user name or the host name is empty"
  fi

  entry_count="$(git ls-files -z | tr -cd '\0' | wc -c)"
  if ((entry_count == 0)); then
    die "the index has no entries, so nothing would be checked;" \
      "stage the files to commit (git add ...), run this script again, commit only on exit 0"
  fi

  # The scratch file stays in the repository's out/ directory whatever $TMPDIR is.
  mkdir -p "${repo_root}/out" 2>/dev/null ||
    die "cannot create the scratch directory ${repo_root}/out"
  grep_output="$(mktemp "${repo_root}/out/check_public.XXXXXXXXXX" 2>/dev/null)" ||
    die "cannot create a scratch file in ${repo_root}/out"
  trap cleanup EXIT

  # Machine paths of this run; "/" alone would match every absolute path.
  for value in "${HOME:-}" "${TT_METAL_HOME:-}" "${repo_root}"; do
    if [[ -n "${value}" && "${value}" != "/" ]]; then
      path_value_options+=(-e "${value}")
    fi
  done

  # A fully qualified host name is also checked by its first label.
  host_options=(-e "${host_name}")
  if [[ "${host_name}" == *.* ]]; then
    host_options+=(-e "${host_name%%.*}")
  fi

  for pattern in "${TOKEN_PATTERNS[@]}"; do
    token_options+=(-e "${pattern}")
  done

  scan "absolute path" -E -e "${MACHINE_PATH_PATTERN}"
  if ((${#path_value_options[@]} > 0)); then
    scan "absolute path" -F "${path_value_options[@]}"
  fi
  scan "user name" -F -i -w -e "${user_name}"
  scan "host name" -F -i -w "${host_options[@]}"
  scan "token" -E "${token_options[@]}"

  if ((${#findings[@]} == 0)); then
    printf 'check_public: no findings in %d index entries (staged and working-tree content)\n' \
      "${entry_count}" >&2
    return 0
  fi

  print_findings
  printf 'check_public: %d finding(s) in %d index entries; fix them before committing\n' \
    "${#findings[@]}" "${entry_count}" >&2
  return "${EXIT_FINDINGS}"
}

main "$@"
