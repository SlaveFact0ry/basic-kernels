"""Checks the copies in ref/dlfs/ against the book repository they were copied from (CONTEXT §4).

Usage, from the repository root:

    uv run python scripts/check_upstream.py [--upstream DIR] [--write-diff]

  --upstream DIR  a checkout of the book repository at the pinned commit; default: out/upstream/dlfs
                  (gitignored). Fetched if DIR does not exist; otherwise used as it is, unchanged.
  --write-diff    after stage 1, rewrite ref/dlfs_upstream.diff from the current copies and exit;
                  only after an approved change (see "Trust model" below).

Each stage prints one PASS or FAIL line per item. A failed checkout stops the run; the diff and the
bit comparison both run whatever the result of the other.

1. Checkout. If DIR does not exist, the pinned commit alone is fetched over HTTPS (git init, shallow
   fetch of that commit, detached checkout) into a temporary directory next to DIR, which becomes
   DIR only after it passes the checks below. git runs without the user's and the system's
   configuration, so the request carries no user or project details. An existing DIR is used only
   if it is the top of a git work tree whose HEAD is the pinned commit and which has no modified or
   untracked files (ignored files such as __pycache__/ are allowed); git reads it without refreshing
   its index, and it is never changed or replaced. In both cases each upstream file
   common/<name>.py must have the SHA-256 pinned in UPSTREAM_SHA256.
2. Diff. ref/dlfs_upstream.diff holds the approved differences as unified-diff hunks. Reverting the
   hunks of a copy must give exactly the upstream file (its pinned SHA-256), so a copy that differs
   from upstream in any way the diff file does not list fails, whitespace, line endings and the
   final newline included (.gitattributes keeps git from converting these files on any platform).
   The note after the second "@@" of each hunk names the entries of the copy's "Modifications:"
   header list that the hunk implements (separated by " | "; each must be a substring of exactly
   one entry), and every entry must be named by a hunk.
3. Bit comparison. The upstream files run from their verified bytes as the package `common`
   (nothing is written to DIR); ref.dlfs is imported from this repository.
   - float64: im2col, col2im, Pooling, BatchNormalization, Convolution and Adam give the same dtype,
     shape and bytes in the original and the copy; Adam's eps argument defaults to the original
     constant and is used.
   - float32: the same functions return float32 from the copy; the original promotes to float64.
   - Adam float32 (the lr_t cast): every ufunc call in update() computes in float32, and p, m and v
     equal an all-float32 computation with np.float32(lr_t) bit for bit; the original computes its
     update term in float64, so these items are not vacuous.
   A section that records no item fails: the check cannot pass having compared nothing.

Trust model. The upstream side is pinned here (commit and SHA-256). The diff stage checks the
copies against ref/dlfs_upstream.diff, not that file itself: any hunk it lists passes as long as its
note names a header entry, and several hunks may name the same entry. The diff file is the record
of the changes the owner approved, protected only by human review of its `git diff` together with
the copies and their headers; the bit comparison covers only the functions listed above, so it does
not close that gap. A pinned hash of the diff file would add nothing: it would live in this script,
which is reviewed the same way. So run --write-diff only after an approved change to ref/dlfs/
(CONTEXT §1.4). It rewrites the diff file from the current copies and keeps the note of every hunk
whose lines did not change; a new or changed hunk has no note, so the check fails until a note
naming its header entry is written. Then have `git diff ref/dlfs_upstream.diff` reviewed.

Without the network: tests/test_check_upstream.py runs stages 2 and 3 on the upstream files rebuilt
by reverting the approved hunks from the copies (accepted only with the pinned SHA-256). This
script is what checks those SHA-256 values against the real commit.

Exit status: 0 every item passed (or --write-diff wrote the file); 1 an item failed, including a
failed fetch and a DIR that is not a clean checkout of the pinned commit; 2 the check could not run
(usage error, git not found, no directory can be created next to DIR).
"""

import argparse
import difflib
import hashlib
import importlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

EXIT_PASSED = 0
EXIT_FAILED = 1
EXIT_CANNOT_RUN = 2

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UPSTREAM_DIR = REPO_ROOT / "out" / "upstream" / "dlfs"
APPROVED_DIFF = REPO_ROOT / "ref" / "dlfs_upstream.diff"
COPY_DIR = REPO_ROOT / "ref" / "dlfs"

UPSTREAM_URL = "https://github.com/WegraLee/deep-learning-from-scratch.git"
PINNED_COMMIT = "4fafa7151783f31c9ebc8fb24a4193dfb0e0a2ec"
# SHA-256 of common/<name>.py at PINNED_COMMIT; ref/dlfs/<name>.py is the copy of each. The order
# is the load order: layers imports functions and util.
UPSTREAM_SHA256 = {
    "functions": "2a940d73f39b7d1948fb63f60baedd55d33f91a6ec9de743d5ed6df7b2feb7ef",
    "util": "d1dbc63674b156276511c91ef507dee06d9eebf329aaf3cba4f9affd10c5b788",
    "layers": "598d5d321d221c92efefb549f92fa4991457445ec32c3041f699dece43bbe4f0",
    "optimizer": "ce5a91967bdf9b610be4ca8a5a028bd5d892edd13797a496ee4ff37724e66cdd",
    "gradient": "1b7c72062ddf1273271d851556942ed743121c17404354f91bf44d28de7aaec7",
}
NAMES = tuple(UPSTREAM_SHA256)

GIT_TIMEOUT_S = 60
FETCH_TIMEOUT_S = 600

CONTEXT_LINES = 3  # unchanged lines around each hunk written by --write-diff
NOTE_SEPARATOR = " | "
DIFF_PREAMBLE = f"""\
Approved differences between the copies in ref/dlfs/ and common/ of the book repository
{UPSTREAM_URL.removesuffix(".git")} at commit {PINNED_COMMIT}.

scripts/check_upstream.py checks the copies against this file: reverting these hunks from each copy
must give the upstream file byte for byte, so a difference not listed here fails. The note after
the second "@@" of each hunk names the entries of that copy's "Modifications:" header list that the
hunk implements, separated by " | "; every hunk must name an entry and every entry must have a hunk.

Nothing checks this file itself: a hunk listed here passes as long as its note names an entry. It is
the record of the approved changes, protected only by review of its git diff. Change it only
together with a change to ref/dlfs/ that the owner approved (CONTEXT.md §1.4): run
scripts/check_upstream.py --write-diff, write a note for each new hunk, and have the git diff of
this file reviewed with the copies and their headers.

"""


# --- Items ---------------------------------------------------------------------------------------


@dataclass
class Item:
    group: str
    name: str
    passed: bool


@dataclass
class Report:
    """PASS/FAIL items by group; prints each item as it is recorded unless echo is False."""

    echo: bool = True
    group: str = ""
    items: list[Item] = field(default_factory=list)

    def start(self, group):
        self.group = group
        if self.echo:
            print(f"\n== {group}", flush=True)

    def record(self, name, passed, detail=""):
        """Add an item; return whether it passed."""
        self.items.append(Item(self.group, name, bool(passed)))
        if self.echo:
            line = f"{'PASS' if passed else 'FAIL'}  {name}"
            if detail and not passed:
                line += f"  <-- {detail}"
            print(line, flush=True)
        return bool(passed)

    def failed(self):
        return [item for item in self.items if not item.passed]

    def counts(self):
        """(group, items, passed) in the order the groups were started."""
        groups = dict.fromkeys(item.group for item in self.items)
        return [(group, sum(item.group == group for item in self.items),
                 sum(item.group == group and item.passed for item in self.items))
                for group in groups]


def shown(path):
    """The path relative to the repository root when it is inside it, else with the home directory
    written as ~, so that output names no machine path."""
    path = Path(path).resolve()
    if path.is_relative_to(REPO_ROOT):
        return str(path.relative_to(REPO_ROOT))
    if path.is_relative_to(Path.home()):
        return str(Path("~") / path.relative_to(Path.home()))
    return str(path)


def scrubbed(text):
    """Text from elsewhere (git, an exception, a traceback) with the repository root and the home
    directory written as shown() writes them."""
    for prefix, short in ((f"{REPO_ROOT}{os.sep}", ""), (str(REPO_ROOT), "."),
                          (f"{Path.home()}{os.sep}", f"~{os.sep}")):
        text = text.replace(prefix, short)
    return text


def sha256(data):
    return hashlib.sha256(data).hexdigest()


# --- Stage 1: checkout ---------------------------------------------------------------------------


class CannotRun(Exception):
    """The check cannot run at all (exit 2)."""


def git(*args, cwd=None, timeout=GIT_TIMEOUT_S):
    """Run git without the user's and the system's configuration and without GIT_* overrides,
    never prompting and never refreshing an index (so reading a checkout does not write to it)."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0",
               GIT_OPTIONAL_LOCKS="0", LC_ALL="C")
    try:
        return subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True,
                              timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        message = f"git {args[0]} timed out after {timeout} s"
    except OSError as error:
        message = f"cannot run git in {shown(cwd or '.')}: {error.strerror}"
    return subprocess.CompletedProcess(args, 1, "", message)


def git_failure(done):
    lines = (done.stderr or done.stdout).strip().splitlines()
    return f"git exit {done.returncode}: {scrubbed(lines[-1]) if lines else 'no output'}"


def verify_checkout(report, upstream, label):
    """Record the checkout items, named after label; return {name: upstream bytes} if all pass,
    else None."""
    done = git("rev-parse", "--show-toplevel", cwd=upstream)
    top = Path(done.stdout.strip()).resolve() if done.returncode == 0 else None
    detail = (git_failure(done) if top is None
              else f"git finds the work tree at '{shown(top)}' instead")
    if not report.record(f"{label} is the top of a git work tree", top == upstream.resolve(),
                         detail):
        return None

    done = git("rev-parse", "HEAD", cwd=upstream)
    head = done.stdout.strip() if done.returncode == 0 else git_failure(done)
    ok = report.record(f"{label} HEAD is the pinned commit {PINNED_COMMIT}",
                       head == PINNED_COMMIT, f"HEAD is {head}")

    done = git("status", "--porcelain", "--untracked-files=all", cwd=upstream)
    status = done.stdout.strip() if done.returncode == 0 else git_failure(done)
    clean = done.returncode == 0 and status == ""
    ok &= report.record(f"{label} has no modified or untracked files", clean,
                        "; ".join(status.splitlines()[:5]))

    sources = {}
    for name in NAMES:
        try:
            sources[name] = (upstream / "common" / f"{name}.py").read_bytes()
            actual = sha256(sources[name])
        except OSError as error:
            actual = f"unreadable ({error.strerror})"
        ok &= report.record(f"common/{name}.py has the pinned SHA-256 {UPSTREAM_SHA256[name][:16]}",
                            actual == UPSTREAM_SHA256[name], f"SHA-256 is {actual}")
    return sources if ok else None


def fetch(report, upstream):
    """Fetch the pinned commit into a temporary directory next to upstream and move it into place
    only after it verifies. Return the verified sources, or None (the reason is recorded)."""
    try:
        upstream.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{upstream.name}.fetch-", dir=upstream.parent))
    except OSError as error:
        raise CannotRun(f"cannot create a directory next to {shown(upstream)}: "
                        f"{error.strerror}") from error
    print(f"check_upstream: fetching {UPSTREAM_URL} at {PINNED_COMMIT} into {shown(upstream)}",
          flush=True)
    https_only = ("-c", "protocol.allow=never", "-c", "protocol.https.allow=always")
    steps = [
        ("git init", ("init", "--quiet", str(staging)), GIT_TIMEOUT_S),
        ("git remote add", ("-C", str(staging), "remote", "add", "origin", UPSTREAM_URL),
         GIT_TIMEOUT_S),
        ("git fetch", ("-C", str(staging), *https_only, "fetch", "--quiet", "--depth=1",
                       "--no-tags", "origin", PINNED_COMMIT), FETCH_TIMEOUT_S),
        ("git checkout", ("-C", str(staging), "-c", "advice.detachedHead=false", "checkout",
                          "--quiet", "--detach", "FETCH_HEAD"), GIT_TIMEOUT_S),
    ]
    try:
        for step, args, timeout in steps:
            done = git(*args, timeout=timeout)
            if not report.record(f"{step} succeeds", done.returncode == 0, git_failure(done)):
                return None
        sources = verify_checkout(report, staging, "the fetched checkout")
        if sources is None:
            return None
        staging.rename(upstream)
        report.record(f"the verified checkout is moved to {shown(upstream)}", True)
        return sources
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def obtain_upstream(report, upstream):
    report.start("checkout")
    if upstream.exists():
        print(f"check_upstream: using the existing checkout {shown(upstream)}")
        return verify_checkout(report, upstream, shown(upstream))
    return fetch(report, upstream)


# --- Stage 2: diff -------------------------------------------------------------------------------


def split_lines(text):
    """Lines with their "\\n"; only "\\n" ends a line, and the last line may have none."""
    return re.findall(r"[^\n]*\n|[^\n]+$", text)


@dataclass
class Hunk:
    old_start: int
    old_len: int
    new_start: int
    new_len: int
    note: str
    lines: list[tuple[str, str]]  # (" ", "-" or "+"; the line with its "\n" if it has one)

    def side(self, tags):
        return [text for tag, text in self.lines if tag in tags]


HUNK_HEADER = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: (.*))?\n")
NO_NEWLINE_MARKER = "\\ No newline at end of file\n"


def parse_diff(text):
    """Parse the approved diff into {name: [Hunk]}; strict, raises ValueError on anything else.

    Text before the first "--- " line is a free preamble. Each file is "--- a/common/<name>.py",
    "+++ b/ref/dlfs/<name>.py" and its hunks; every name in NAMES appears exactly once."""
    lines = split_lines(text)
    hunks, i = {}, 0
    while i < len(lines) and not lines[i].startswith("--- "):
        i += 1
    while i < len(lines):
        old = re.fullmatch(r"--- a/common/(\w+)\.py\n", lines[i])
        new = re.fullmatch(r"\+\+\+ b/ref/dlfs/(\w+)\.py\n", lines[i + 1] if i + 1 < len(lines)
                           else "")
        if not (old and new and old[1] == new[1] and old[1] in NAMES and old[1] not in hunks):
            raise ValueError(f"line {i + 1}: expected '--- a/common/<name>.py' and "
                             f"'+++ b/ref/dlfs/<name>.py' for a new name in {', '.join(NAMES)}")
        name, i = old[1], i + 2
        hunks[name] = []
        while i < len(lines) and lines[i].startswith("@@"):
            header = HUNK_HEADER.fullmatch(lines[i])
            if not header:
                raise ValueError(f"line {i + 1}: malformed hunk header {lines[i]!r}")
            old_start, old_len, new_start, new_len = (
                int(header[k]) if header[k] is not None else 1 for k in (1, 2, 3, 4))
            hunk = Hunk(old_start, old_len, new_start, new_len, header[5] or "", [])
            i += 1
            while len(hunk.side(" -")) < old_len or len(hunk.side(" +")) < new_len:
                if i >= len(lines) or lines[i][0] not in " -+":
                    raise ValueError(f"line {i + 1}: hunk line without a ' ', '-' or '+' prefix "
                                     "(an editor may have stripped trailing whitespace)")
                tag, content = lines[i][0], lines[i][1:]
                if i + 1 < len(lines) and lines[i + 1] == NO_NEWLINE_MARKER:
                    content, i = content.removesuffix("\n"), i + 1
                hunk.lines.append((tag, content))
                i += 1
            if len(hunk.side(" -")) != old_len or len(hunk.side(" +")) != new_len:
                raise ValueError(f"line {i}: hunk body does not match its header counts")
            hunks[name].append(hunk)
    if set(hunks) != set(NAMES):
        raise ValueError(f"the diff covers {sorted(hunks)}, expected {sorted(NAMES)}")
    return hunks


class RevertError(ValueError):
    pass


def start_index(start, length):
    """0-based index of a unified-diff range (an empty range names the line before it)."""
    return start if length == 0 else start - 1


def revert(copy_lines, hunks):
    """Undo the hunks on the copy's lines: the lines each hunk adds must be in the copy exactly at
    the place its header gives. Returns the lines of the file the hunks were made from."""
    result, pos = [], 0
    for number, hunk in enumerate(hunks, 1):
        start = start_index(hunk.new_start, hunk.new_len)
        if start < pos:
            raise RevertError(f"hunk {number} overlaps the previous hunk or is out of order")
        result.extend(copy_lines[pos:start])
        if len(result) != start_index(hunk.old_start, hunk.old_len):
            raise RevertError(f"hunk {number}: header -{hunk.old_start} does not follow from "
                              f"+{hunk.new_start} and the hunks before it")
        expected = hunk.side(" +")
        actual = copy_lines[start:start + len(expected)]
        for offset, (want, got) in enumerate(zip(expected, actual + [None] * len(expected))):
            if want != got:
                raise RevertError(f"hunk {number} ({hunk.note or 'no note'}): copy line "
                                  f"{start + offset + 1} is {got!r}, the approved hunk has "
                                  f"{want!r}")
        result.extend(hunk.side(" -"))
        pos = start + len(expected)
    return result + copy_lines[pos:]


def header_modifications(copy_text):
    """The entries of the "# Modifications:" list in the copy's header, each joined into one
    line (an entry starts with "#   - " and continues on lines that start with "#     ")."""
    entries, in_list = [], False
    for line in copy_text.splitlines():
        if not line.startswith("#"):
            break
        if line == "# Modifications:":
            in_list = True
        elif in_list and line.startswith("#   - "):
            entries.append(line.removeprefix("#   - "))
        elif in_list and line.startswith("#     ") and entries:
            entries[-1] += " " + line.removeprefix("#     ")
        else:
            in_list = False
    return entries


def note_mapping_problems(hunks, entries):
    """Problems between the hunk notes and the header entries; empty if every note part names
    exactly one entry and every entry is named."""
    problems, named = [], set()
    if not entries:
        problems.append("the header has no '# Modifications:' list")
    for number, hunk in enumerate(hunks, 1):
        parts = [part.strip() for part in hunk.note.split(NOTE_SEPARATOR) if part.strip()]
        if not parts:
            problems.append(f"hunk {number} (@@ -{hunk.old_start} +{hunk.new_start}) has no note")
        for part in parts:
            matches = [k for k, entry in enumerate(entries) if part in entry]
            if len(matches) != 1:
                problems.append(f"hunk {number} note {part!r} matches {len(matches)} entries")
            named.update(matches)
    for k, entry in enumerate(entries):
        if k not in named:
            problems.append(f"no hunk names the header entry {entry[:60]!r}...")
    return problems


def located_differences(upstream_lines, reverted_lines, limit=12):
    """The lines where the reverted copy differs from upstream, with repr() so that whitespace and
    line endings show."""
    out = []
    matcher = difflib.SequenceMatcher(None, upstream_lines, reverted_lines, autojunk=False)
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        if tag != "equal":
            out += [f"upstream line {k + 1}: {upstream_lines[k]!r}" for k in range(a1, a2)]
            out += [f"reverted copy line {k + 1}: {reverted_lines[k]!r}" for k in range(b1, b2)]
    return out[:limit] + ([f"... {len(out) - limit} more"] if len(out) > limit else [])


def check_copy(report, name, copy_bytes, hunks, upstream_bytes=None):
    """Record the diff items of one copy: reverting its hunks gives the upstream file, and the
    hunk notes match its header list. upstream_bytes, if given, is only used to locate a
    difference."""
    label = f"ref/dlfs/{name}.py"
    item = (f"{label}: reverting its approved hunks ({len(hunks)}) gives common/{name}.py "
            "byte for byte")
    try:
        copy_text = copy_bytes.decode("utf-8")
        reverted = revert(split_lines(copy_text), hunks)
    except (UnicodeDecodeError, RevertError) as error:
        report.record(item, False, str(error))
        return
    actual = sha256("".join(reverted).encode("utf-8"))
    where = "" if upstream_bytes is not None else "; run scripts/check_upstream.py to see where"
    passed = report.record(item, actual == UPSTREAM_SHA256[name],
                           f"SHA-256 {actual}: the copy differs outside the approved hunks{where}")
    if not passed and upstream_bytes is not None and report.echo:
        for line in located_differences(split_lines(upstream_bytes.decode("utf-8")), reverted):
            print(f"      {line}")
    problems = note_mapping_problems(hunks, header_modifications(copy_text))
    report.record(f"{label}: each hunk names a header modification, each modification has a hunk",
                  not problems, "; ".join(problems))


def read_copies():
    return {name: (COPY_DIR / f"{name}.py").read_bytes() for name in NAMES}


def read_approved_diff():
    """Parse ref/dlfs_upstream.diff from its bytes: no newline translation, so a CR is kept."""
    return parse_diff(APPROVED_DIFF.read_bytes().decode("utf-8"))


def check_diff(report, copies, upstream_sources=None):
    report.start(f"diff (approved hunks: {shown(APPROVED_DIFF)})")
    item = f"{shown(APPROVED_DIFF)} is a well-formed diff of the {len(NAMES)} copies"
    try:
        approved = read_approved_diff()
    except (OSError, UnicodeDecodeError, ValueError) as error:
        report.record(item, False, scrubbed(str(error)))
        return
    report.record(item, True)
    for name in NAMES:
        check_copy(report, name, copies[name], approved[name],
                   upstream_sources[name] if upstream_sources else None)


def format_diff(upstream_sources, copies, notes):
    """The approved-diff text for the current copies; a hunk keeps its note from notes (keyed by
    (name, its lines)) when its lines are unchanged."""
    def unified_range(start, stop):
        length = stop - start
        return f"{start + 1 if length else start}" + ("" if length == 1 else f",{length}")

    out = [DIFF_PREAMBLE]
    for name in NAMES:
        old = split_lines(upstream_sources[name].decode("utf-8"))
        new = split_lines(copies[name].decode("utf-8"))
        out += [f"--- a/common/{name}.py\n", f"+++ b/ref/dlfs/{name}.py\n"]
        matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
        for group in matcher.get_grouped_opcodes(CONTEXT_LINES):
            body = []
            for tag, a1, a2, b1, b2 in group:
                if tag == "equal":
                    body += [(" ", line) for line in old[a1:a2]]
                if tag in ("replace", "delete"):
                    body += [("-", line) for line in old[a1:a2]]
                if tag in ("replace", "insert"):
                    body += [("+", line) for line in new[b1:b2]]
            note = notes.get((name, tuple(body)), "")
            ranges = (f"-{unified_range(group[0][1], group[-1][2])} "
                      f"+{unified_range(group[0][3], group[-1][4])}")
            out.append(f"@@ {ranges} @@{' ' + note if note else ''}\n")
            for tag, line in body:
                ending = "" if line.endswith("\n") else f"\n{NO_NEWLINE_MARKER}"
                out.append(f"{tag}{line}{ending}")
    return "".join(out)


def write_diff(upstream_sources, copies):
    notes = {}
    if APPROVED_DIFF.exists():
        try:
            approved = read_approved_diff()
            notes = {(name, tuple(hunk.lines)): hunk.note
                     for name in approved for hunk in approved[name]}
        except (UnicodeDecodeError, ValueError) as error:
            print(f"check_upstream: the existing {shown(APPROVED_DIFF)} does not parse ({error}); "
                  "no notes are kept", file=sys.stderr)
    text = format_diff(upstream_sources, copies, notes)
    APPROVED_DIFF.write_text(text, encoding="utf-8", newline="\n")
    hunks = parse_diff(text)
    missing = sum(not hunk.note for name in hunks for hunk in hunks[name])
    print(f"check_upstream: wrote {shown(APPROVED_DIFF)}; {missing} hunk(s) need a note")


# --- Stage 3: bit comparison ---------------------------------------------------------------------


def load_original(sources, origin):
    """Run the upstream files from their bytes as the modules common.<name>; no file is written.

    The names common and common.<name> are in sys.modules only while the files run (layers does
    `from common.functions import *`); the previous entries, if any, are restored afterwards."""
    keys = ["common", *(f"common.{name}" for name in NAMES)]
    saved = {key: sys.modules.get(key) for key in keys}
    package = types.ModuleType("common")
    package.__path__ = []
    sys.modules["common"] = package
    modules = {}
    try:
        for name in NAMES:
            module = types.ModuleType(f"common.{name}")
            module.__file__ = f"{origin}/common/{name}.py"
            sys.modules[module.__name__] = module
            exec(compile(sources[name], module.__file__, "exec"), module.__dict__)
            setattr(package, name, module)
            modules[name] = module
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
    return types.SimpleNamespace(**modules)


def import_modified(report):
    """Import ref.dlfs.<name> from this repository; return the namespace, or None on a failure."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    modules, ok = {}, True
    for name in NAMES:
        item = f"ref.dlfs.{name} is imported from ref/dlfs/"
        try:
            modules[name] = importlib.import_module(f"ref.dlfs.{name}")
        except Exception as error:  # a copy that does not import is a failure, never a skip
            ok = report.record(item, False, scrubbed(repr(error)))
            continue
        where = Path(modules[name].__file__).resolve().parent
        ok &= report.record(item, where == COPY_DIR, f"imported from {shown(where)}")
    return types.SimpleNamespace(**modules) if ok else None


F32, F64 = np.dtype(np.float32), np.dtype(np.float64)

# (input shape, filter_h, filter_w, stride, pad) for im2col and col2im.
WINDOW_CONFIGS = [
    ((2, 3, 6, 6), 3, 3, 1, 0),
    ((2, 3, 7, 7), 3, 3, 2, 1),
    ((2, 1, 28, 28), 5, 5, 1, 0),  # model Conv1
    ((2, 30, 24, 24), 2, 2, 2, 0),  # model Pooling
]
# Pooling.forward leaves pad out of its output size (a known defect of the original), so Pooling
# is checked with pad 0 only; the 3x3 stride-2 window overlaps, so col2im accumulates in backward.
POOL_CONFIGS = [
    ((2, 3, 6, 6), 2, 2, 2),
    ((2, 30, 24, 24), 2, 2, 2),  # model Pooling
    ((2, 3, 7, 7), 3, 3, 2),
]
# (weight shape, input shape, stride, pad) for Convolution.
CONV_CONFIGS = [
    ((4, 3, 3, 3), (2, 3, 6, 6), 1, 1),
    ((4, 3, 3, 3), (2, 3, 7, 7), 2, 1),
    ((30, 1, 5, 5), (2, 1, 28, 28), 1, 0),  # model Conv1
]
BN_SHAPES = [(4, 5), (2, 3, 4, 4)]
ADAM_SHAPES = {"W1": (30, 1, 5, 5), "b1": (30,), "W2": (8, 5), "b2": (5,)}
ADAM_STEPS = 10
# Float32 Adam: a larger W2, so that the original's float64 update term changes some elements.
ADAM32_SHAPES = {"W1": (30, 1, 5, 5), "b1": (30,), "W2": (200, 100), "b2": (100,)}
ADAM32_TRACE_STEPS = 3
ADAM_DEFAULTS = {"lr": 0.001, "beta1": 0.9, "beta2": 0.999, "eps": 1e-7}  # the book's Adam()


def bitwise_mismatch(a, b):
    """None if a and b have the same dtype, shape and bytes, else the reason."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype:
        return f"dtype {a.dtype} vs {b.dtype}"
    if a.shape != b.shape:
        return f"shape {a.shape} vs {b.shape}"
    if not np.array_equal(a, b):
        return f"{np.count_nonzero(a != b)} of {a.size} elements differ"
    if a.tobytes() != b.tobytes():
        return "values equal but bytes differ (signed zero or NaN payload)"
    return None


def check_same(report, name, original, modified):
    reason = bitwise_mismatch(original, modified)
    report.record(name, reason is None, reason or "")


def check_dtype(report, name, array, expected):
    actual = np.asarray(array).dtype
    report.record(name, actual == expected, f"dtype is {actual}, expected {expected}")


def as_f32(array):
    return array.astype(np.float32)


def out_size(size, filter_size, stride, pad):
    return (size + 2 * pad - filter_size) // stride + 1


# Each section takes the report, the original modules (o), the modified modules (r) and a
# random generator. The item names and inputs of these sections are those of the S1 check.


def check_im2col(report, o, r, rng):
    for shape, fh, fw, s, p in WINDOW_CONFIGS:
        tag = f"im2col x{shape} f{fh}x{fw} s{s} p{p}"
        x = rng.standard_normal(shape)
        check_same(report, f"{tag} float64 equal",
                   o.util.im2col(x.copy(), fh, fw, s, p), r.util.im2col(x.copy(), fh, fw, s, p))
        x32 = as_f32(x)
        check_dtype(report, f"{tag} float32 -> float32",
                    r.util.im2col(x32.copy(), fh, fw, s, p), F32)
        check_dtype(report, f"{tag} original promotes float32 -> float64",
                    o.util.im2col(x32.copy(), fh, fw, s, p), F64)


def check_col2im(report, o, r, rng):
    for shape, fh, fw, s, p in WINDOW_CONFIGS:
        tag = f"col2im x{shape} f{fh}x{fw} s{s} p{p}"
        n, c, h, w = shape
        col = rng.standard_normal((n * out_size(h, fh, s, p) * out_size(w, fw, s, p), c * fh * fw))
        check_same(report, f"{tag} float64 equal", o.util.col2im(col.copy(), shape, fh, fw, s, p),
                   r.util.col2im(col.copy(), shape, fh, fw, s, p))
        col32 = as_f32(col)
        check_dtype(report, f"{tag} float32 -> float32",
                    r.util.col2im(col32.copy(), shape, fh, fw, s, p), F32)
        check_dtype(report, f"{tag} original promotes float32 -> float64",
                    o.util.col2im(col32.copy(), shape, fh, fw, s, p), F64)


def run_pooling(layers, x, dout, ph, pw, s):
    layer = layers.Pooling(ph, pw, s)
    out = layer.forward(x.copy())
    return out, layer.arg_max, layer.backward(dout.copy())


def check_pooling(report, o, r, rng):
    for shape, ph, pw, s in POOL_CONFIGS:
        tag = f"Pooling x{shape} {ph}x{pw} s{s}"
        n, c, h, w = shape
        x = rng.standard_normal(shape)
        dout = rng.standard_normal((n, c, out_size(h, ph, s, 0), out_size(w, pw, s, 0)))
        o_out, o_arg, o_dx = run_pooling(o.layers, x, dout, ph, pw, s)
        r_out, r_arg, r_dx = run_pooling(r.layers, x, dout, ph, pw, s)
        check_same(report, f"{tag} float64 forward out equal", o_out, r_out)
        check_same(report, f"{tag} float64 forward arg_max equal", o_arg, r_arg)
        check_same(report, f"{tag} float64 backward dx equal", o_dx, r_dx)
        r_out, _, r_dx = run_pooling(r.layers, as_f32(x), as_f32(dout), ph, pw, s)
        check_dtype(report, f"{tag} float32 forward out -> float32", r_out, F32)
        check_dtype(report, f"{tag} float32 backward dx -> float32", r_dx, F32)
        o_out, _, o_dx = run_pooling(o.layers, as_f32(x), as_f32(dout), ph, pw, s)
        check_dtype(report, f"{tag} original promotes forward out to float64", o_out, F64)
        check_dtype(report, f"{tag} original promotes backward dx to float64", o_dx, F64)


def run_batchnorm(layers, gamma, beta, xs, dout):
    """Train step with backward, second train step, test step; then a test step on a fresh
    layer."""
    layer = layers.BatchNormalization(gamma.copy(), beta.copy())
    got = {}
    got["train1 out"] = layer.forward(xs[0].copy(), True)
    got["backward dx"] = layer.backward(dout.copy())
    got["dgamma"] = layer.dgamma
    got["dbeta"] = layer.dbeta
    got["running_mean after train1"] = layer.running_mean.copy()
    got["running_var after train1"] = layer.running_var.copy()
    got["train2 out"] = layer.forward(xs[1].copy(), True)
    got["running_mean after train2"] = layer.running_mean.copy()
    got["running_var after train2"] = layer.running_var.copy()
    got["test out"] = layer.forward(xs[2].copy(), False)
    fresh = layers.BatchNormalization(gamma.copy(), beta.copy())
    got["fresh-layer test out"] = fresh.forward(xs[0].copy(), False)
    got["fresh-layer running_mean"] = fresh.running_mean
    got["fresh-layer running_var"] = fresh.running_var
    return got


def check_batchnorm(report, o, r, rng):
    for shape in BN_SHAPES:
        tag = f"BatchNormalization x{shape}"
        d = int(np.prod(shape[1:]))
        gamma, beta = rng.standard_normal(d), rng.standard_normal(d)
        xs = [rng.standard_normal(shape) for _ in range(3)]
        dout = rng.standard_normal(shape)
        o_got = run_batchnorm(o.layers, gamma, beta, xs, dout)
        r_got = run_batchnorm(r.layers, gamma, beta, xs, dout)
        for key in o_got:
            check_same(report, f"{tag} float64 {key} equal", o_got[key], r_got[key])
        args32 = (as_f32(gamma), as_f32(beta), [as_f32(x) for x in xs], as_f32(dout))
        for key, value in run_batchnorm(r.layers, *args32).items():
            check_dtype(report, f"{tag} float32 {key} -> float32", value, F32)
        o_got = run_batchnorm(o.layers, *args32)
        for key in ("running_mean after train1", "running_var after train1", "test out",
                    "fresh-layer test out"):
            check_dtype(report, f"{tag} original promotes {key} to float64", o_got[key], F64)


def run_convolution(layers, w, b, x, dout, s, p):
    layer = layers.Convolution(w.copy(), b.copy(), s, p)
    out = layer.forward(x.copy())
    dx = layer.backward(dout.copy())
    return {"forward out": out, "backward dx": dx, "dW": layer.dW, "db": layer.db}


def check_convolution(report, o, r, rng):
    for w_shape, x_shape, s, p in CONV_CONFIGS:
        tag = f"Convolution W{w_shape} x{x_shape} s{s} p{p}"
        fn, _, fh, fw = w_shape
        n, _, h, w_ = x_shape
        w, b = rng.standard_normal(w_shape), rng.standard_normal(fn)
        x = rng.standard_normal(x_shape)
        dout = rng.standard_normal((n, fn, out_size(h, fh, s, p), out_size(w_, fw, s, p)))
        o_got = run_convolution(o.layers, w, b, x, dout, s, p)
        r_got = run_convolution(r.layers, w, b, x, dout, s, p)
        for key in o_got:
            check_same(report, f"{tag} float64 {key} equal", o_got[key], r_got[key])
        r_got = run_convolution(r.layers, as_f32(w), as_f32(b), as_f32(x), as_f32(dout), s, p)
        for key, value in r_got.items():
            check_dtype(report, f"{tag} float32 {key} -> float32", value, F32)


def run_adam(optimizer, params, grads_per_step):
    """Run the steps; return the parameters after each step and the optimizer (its final m, v)."""
    params = {k: v.copy() for k, v in params.items()}
    history = []
    for grads in grads_per_step:
        optimizer.update(params, {k: g.copy() for k, g in grads.items()})
        history.append({k: v.copy() for k, v in params.items()})
    return history, optimizer


def differing_steps(history_a, history_b, keys):
    """The 1-based steps at which any of the keys differs between the two histories."""
    return [t + 1 for t, (a, b) in enumerate(zip(history_a, history_b))
            if any(bitwise_mismatch(a[k], b[k]) for k in keys)]


def check_adam(report, o, r, rng):
    params = {k: rng.standard_normal(s) for k, s in ADAM_SHAPES.items()}
    grads_per_step = [{k: rng.standard_normal(s) for k, s in ADAM_SHAPES.items()}
                      for _ in range(ADAM_STEPS)]
    hyper = dict(lr=0.01, beta1=0.8, beta2=0.99)
    configs = [
        ("Adam() default", {}, {}),
        ("Adam(lr=0.01, beta1=0.8, beta2=0.99), default eps", hyper, hyper),
        ("Adam(eps=1e-7) explicit vs original Adam()", {}, dict(eps=1e-7)),
    ]
    for tag, o_kwargs, r_kwargs in configs:
        o_hist, o_opt = run_adam(o.optimizer.Adam(**o_kwargs), params, grads_per_step)
        r_hist, r_opt = run_adam(r.optimizer.Adam(**r_kwargs), params, grads_per_step)
        for key in ADAM_SHAPES:
            steps = differing_steps(o_hist, r_hist, [key])
            report.record(f"{tag} float64 params[{key}] equal after each of {ADAM_STEPS} steps",
                          not steps, f"differs at steps {steps}")
            check_same(report, f"{tag} float64 m[{key}] equal after {ADAM_STEPS} steps",
                       o_opt.m[key], r_opt.m[key])
            check_same(report, f"{tag} float64 v[{key}] equal after {ADAM_STEPS} steps",
                       o_opt.v[key], r_opt.v[key])
    # eps is wired into the update: eps=0 must change the parameters after one step.
    o_hist, _ = run_adam(o.optimizer.Adam(), params, grads_per_step[:1])
    r_hist, _ = run_adam(r.optimizer.Adam(eps=0.0), params, grads_per_step[:1])
    changed = all(not np.array_equal(o_hist[0][k], r_hist[0][k]) for k in ADAM_SHAPES)
    report.record("Adam(eps=0.0) differs from original Adam() after 1 step (eps is used)", changed,
                  "eps does not reach the update")


S1_SECTIONS = [check_im2col, check_col2im, check_pooling, check_batchnorm, check_convolution,
               check_adam]


# --- Adam float32 (the lr_t cast) ----------------------------------------------------------------


class _DtypeTrace(np.ndarray):
    """An ndarray that appends (ufunc name, operand kinds, result dtype) to _DtypeTrace.calls for
    every ufunc call it takes part in; np.zeros_like keeps the subclass, so Adam's m and v are
    traced too."""

    calls = []

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):
        def plain(x):
            return x.view(np.ndarray) if isinstance(x, _DtypeTrace) else x

        if out is not None:
            kwargs["out"] = tuple(plain(x) for x in out)
        result = getattr(ufunc, method)(*(plain(x) for x in inputs), **kwargs)
        _DtypeTrace.calls.append((ufunc.__name__, [operand_kind(x) for x in inputs],
                                  np.asarray(result).dtype))
        if out is not None:
            return out[0]
        return result.view(_DtypeTrace) if isinstance(result, np.ndarray) else result


def operand_kind(x):
    """The dtype of an array or a NumPy scalar; the type name of a Python scalar, which NumPy
    converts to the other operand's dtype (NEP 50), so it cannot promote."""
    return np.asarray(x).dtype if isinstance(x, (np.ndarray, np.generic)) else type(x).__name__


def trace_adam(optimizer, params, grads_per_step):
    """The ufunc calls of optimizer.update() over the steps."""
    traced = {k: v.copy().view(_DtypeTrace) for k, v in params.items()}
    _DtypeTrace.calls = []
    try:
        for grads in grads_per_step:
            optimizer.update(traced, {k: g.copy().view(_DtypeTrace) for k, g in grads.items()})
        return _DtypeTrace.calls
    finally:
        _DtypeTrace.calls = []


def adam_float32_by_hand(params, grads_per_step, lr, beta1, beta2, eps):
    """Adam written out operation by operation in float32, with lr_t computed as the book does and
    rounded once to float32. Every intermediate is asserted to be float32. Returns, per step,
    {key: (p, m, v)}."""
    f32 = np.float32
    one_minus_beta1, one_minus_beta2, eps32 = f32(1 - beta1), f32(1 - beta2), f32(eps)
    state = {k: (v.copy(), np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    history = []
    for t, grads in enumerate(grads_per_step, 1):
        lr_t = f32(lr * np.sqrt(1.0 - beta2**t) / (1.0 - beta1**t))
        for key, (p, m, v) in state.items():
            g = grads[key]
            m = m + one_minus_beta1 * (g - m)
            v = v + one_minus_beta2 * (g * g - v)
            step = lr_t * m / (np.sqrt(v) + eps32)
            p = p - step
            for value in (g, m, v, step, p):
                assert value.dtype == F32, f"the float32 computation left float32: {value.dtype}"
            state[key] = (p, m, v)
        history.append({k: tuple(a.copy() for a in s) for k, s in state.items()})
    return history


def adam_float64_term_by_hand(params, grads_per_step, lr, beta1, beta2, eps):
    """The original's float32 behaviour written out: m and v in float32; the update term
    lr_t * m / (sqrt(v) + eps) with lr_t in float64, so the term and p - term are float64, stored
    back as float32. Returns, per step, {key: p}."""
    state = {k: (v.copy(), np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    history = []
    for t, grads in enumerate(grads_per_step, 1):
        lr_t = lr * np.sqrt(1.0 - beta2**t) / (1.0 - beta1**t)
        for key, (p, m, v) in state.items():
            g = grads[key]
            m = m + (1 - beta1) * (g - m)
            v = v + (1 - beta2) * (g * g - v)
            term = lr_t * m.astype(np.float64) / (np.sqrt(v) + eps).astype(np.float64)
            state[key] = ((p.astype(np.float64) - term).astype(np.float32), m, v)
        history.append({k: s[0].copy() for k, s in state.items()})
    return history


def check_adam_float32(report, o, r, rng):
    params = {k: as_f32(rng.standard_normal(s)) for k, s in ADAM32_SHAPES.items()}
    grads_per_step = [{k: as_f32(rng.standard_normal(s)) for k, s in ADAM32_SHAPES.items()}
                      for _ in range(ADAM_STEPS)]
    keys = list(ADAM32_SHAPES)

    trace_steps = grads_per_step[:ADAM32_TRACE_STEPS]
    calls = trace_adam(r.optimizer.Adam(), params, trace_steps)
    off = [call for call in calls
           if call[2] != F32 or any(isinstance(k, np.dtype) and k != F32 for k in call[1])]
    python_scalars = sum(isinstance(k, str) for _, kinds, _ in calls for k in kinds)
    report.record(f"Adam() float32 trace: all {len(calls)} ufunc calls of update() over "
                  f"{ADAM32_TRACE_STEPS} steps have float32 operands and results "
                  f"({python_scalars} Python-scalar operands, converted to float32)",
                  calls and not off, f"{len(off)} calls leave float32, first: {off[:1]}")
    calls = trace_adam(o.optimizer.Adam(), params, trace_steps)
    report.record("original Adam() float32 trace: some ufunc call computes in float64 "
                  "(the original promotes)", any(call[2] == F64 for call in calls),
                  "no call computes in float64")

    o_hist, _ = run_adam(o.optimizer.Adam(), params, grads_per_step)
    r_hist, r_opt = run_adam(r.optimizer.Adam(), params, grads_per_step)
    by_hand = adam_float32_by_hand(params, grads_per_step, **ADAM_DEFAULTS)
    by_hand_p = [{k: state[k][0] for k in keys} for state in by_hand]
    for key in keys:
        steps = differing_steps(by_hand_p, r_hist, [key])
        report.record(f"Adam() float32 params[{key}] equal an all-float32 computation with "
                      f"np.float32(lr_t) after each of {ADAM_STEPS} steps", not steps,
                      f"differs at steps {steps}")
        check_same(report, f"Adam() float32 m[{key}] equal the all-float32 computation after "
                   f"{ADAM_STEPS} steps", by_hand[-1][key][1], r_opt.m[key])
        check_same(report, f"Adam() float32 v[{key}] equal the all-float32 computation after "
                   f"{ADAM_STEPS} steps", by_hand[-1][key][2], r_opt.v[key])
    differing = sum(np.count_nonzero(a[k] != b[k]) for a, b in zip(by_hand_p, o_hist) for k in keys)
    report.record(f"original Adam() float32 params differ from the all-float32 computation "
                  f"({differing} element-steps differ over {ADAM_STEPS} steps)", differing > 0,
                  "no difference, so the items above cannot see a float64 update term")
    steps = differing_steps(adam_float64_term_by_hand(params, grads_per_step, **ADAM_DEFAULTS),
                            o_hist, keys)
    report.record(f"original Adam() float32 params equal float32 m, v with a float64 update term, "
                  f"after each of {ADAM_STEPS} steps", not steps, f"differs at steps {steps}")


LR_T_SECTIONS = [check_adam_float32]

# (group, sections, seed). The first group is the S1 check's items with its inputs (seed 0).
BIT_GROUPS = [
    ("bit comparison: float64 and float32 (layers, im2col, col2im, Adam float64)", S1_SECTIONS, 0),
    ("bit comparison: Adam float32 (lr_t cast)", LR_T_SECTIONS, 1),
]


def run_sections(report, group, sections, o, r, seed):
    report.start(group)
    rng = np.random.default_rng(seed)
    for section in sections:
        recorded = len(report.items)
        try:
            section(report, o, r, rng)
        except Exception as error:  # a crash in a section is a failure, never a skip
            if report.echo:
                sys.stdout.flush()
                print(scrubbed(traceback.format_exc()), end="", file=sys.stderr, flush=True)
            report.record(f"{section.__name__} ran to completion", False, scrubbed(repr(error)))
        if len(report.items) == recorded:  # a section must never pass having compared nothing
            report.record(f"{section.__name__} records at least one item", False,
                          "it recorded none")


def check_bits(report, original_sources, origin):
    """Stage 3: the bit comparison of the original (run from original_sources) and ref.dlfs."""
    report.start("modules")
    modified = import_modified(report)
    item = f"the upstream files run as common.<name> from {origin}"
    try:
        original = load_original(original_sources, origin)
    except Exception as error:
        report.record(item, False, scrubbed(repr(error)))
        return
    report.record(item, True)
    if modified is None:
        return
    for group, sections, seed in BIT_GROUPS:
        run_sections(report, group, sections, original, modified, seed)


# --- Main ----------------------------------------------------------------------------------------


def summarize(report):
    print("\nSummary:")
    for group, total, passed in report.counts():
        print(f"  {group}: {total} items, {passed} passed")
    failed = report.failed()
    total = len(report.items)
    if failed:
        print(f"check_upstream: FAILED: {len(failed)} of {total} items failed:", file=sys.stderr)
        for item in failed:
            print(f"  - [{item.group}] {item.name}", file=sys.stderr)
        return EXIT_FAILED
    print(f"check_upstream: PASSED: all {total} items")
    return EXIT_PASSED


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM_DIR,
                        help="checkout of the book repository at the pinned commit "
                             "(default: out/upstream/dlfs; fetched if it does not exist)")
    parser.add_argument("--write-diff", action="store_true",
                        help="rewrite ref/dlfs_upstream.diff from the copies and exit")
    args = parser.parse_args(argv)
    sys.dont_write_bytecode = True  # no __pycache__ anywhere, the upstream checkout included

    if shutil.which("git") is None:
        print("check_upstream: git is required but was not found", file=sys.stderr)
        return EXIT_CANNOT_RUN
    report = Report()
    upstream = args.upstream.absolute()
    try:
        sources = obtain_upstream(report, upstream)
    except CannotRun as error:
        print(f"check_upstream: {error}", file=sys.stderr)
        return EXIT_CANNOT_RUN
    if sources is None:
        hint = ("remove it to fetch it again, or pass --upstream with another directory"
                if upstream.exists() else "the fetch or its checks failed; nothing was kept there")
        print(f"check_upstream: {shown(upstream)} is not a verified checkout of {PINNED_COMMIT} "
              f"({hint}); the diff and the bit comparison did not run", file=sys.stderr)
        return summarize(report)
    try:
        copies = read_copies()
    except OSError as error:
        report.record("the copies in ref/dlfs/ are readable", False, scrubbed(str(error)))
        return summarize(report)
    if args.write_diff:
        write_diff(sources, copies)
        return EXIT_PASSED
    check_diff(report, copies, sources)
    check_bits(report, sources, shown(upstream))
    return summarize(report)


if __name__ == "__main__":
    sys.exit(main())
