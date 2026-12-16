"""Tests for scripts/check_upstream.py that need neither the network nor an upstream checkout.

The approved differences (ref/dlfs_upstream.diff) and the SHA-256 of each upstream file
(UPSTREAM_SHA256 in the script) are in this repository, so reverting the approved hunks from each
copy in ref/dlfs/ rebuilds the upstream file, which is accepted only with its pinned SHA-256. These
tests run the script's diff check and bit comparison on those rebuilt files, and check that both
catch wrong copies (CONTEXT §1.5). That the pinned SHA-256 values are the files of the pinned
commit is checked by the script itself, which fetches the commit:
`uv run python scripts/check_upstream.py`.
"""

import importlib
import importlib.util
import sys
import types
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_upstream.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("check_upstream", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look up their module while it runs
    spec.loader.exec_module(module)
    return module


cu = _load_script()

S1_GROUP, LR_T_GROUP = (group for group, _, _ in cu.BIT_GROUPS)
# Item counts of the bit comparison: the S1 check's items, and those added for the lr_t cast.
EXPECTED_COUNTS = {"modules": 6, S1_GROUP: 166, LR_T_GROUP: 16}


@pytest.fixture(scope="module")
def copies():
    return cu.read_copies()


@pytest.fixture(scope="module")
def approved():
    return cu.read_approved_diff()


@pytest.fixture(scope="module")
def rebuilt(copies, approved):
    """The upstream files rebuilt from the copies; each must have its pinned SHA-256."""
    sources = {}
    for name in cu.NAMES:
        lines = cu.revert(cu.split_lines(copies[name].decode("utf-8")), approved[name])
        sources[name] = "".join(lines).encode("utf-8")
        assert cu.sha256(sources[name]) == cu.UPSTREAM_SHA256[name], (
            f"common/{name}.py rebuilt from ref/dlfs/{name}.py does not have the pinned SHA-256")
    return sources


def _failed(report):
    return [f"[{item.group}] {item.name}" for item in report.failed()]


def _replace_once(text, old, new):
    assert text.count(old) == 1, f"{old!r} occurs {text.count(old)} times"
    return text.replace(old, new)


# --- The checks pass on this repository ----------------------------------------------------------


def test_diff_check_passes(copies):
    report = cu.Report(echo=False)
    cu.check_diff(report, copies)
    assert _failed(report) == []
    assert len(report.items) == 1 + 2 * len(cu.NAMES)


def test_bit_comparison_passes(rebuilt):
    report = cu.Report(echo=False)
    cu.check_bits(report, rebuilt, "<rebuilt>")
    assert _failed(report) == []
    assert {group: total for group, total, _ in report.counts()} == EXPECTED_COUNTS


# --- The diff check catches every other difference -----------------------------------------------

# (copy, text in the copy, replacement); each changes one copy outside or inside its hunks.
WRONG_COPIES = {
    # Outside the hunks: the reverted file no longer has the pinned SHA-256.
    # A comment of the original (functions.softmax), quoted as it is.
    "comment character": ("functions", "# 오버플로 대책", "# 오버플로 대책."),
    "trailing whitespace stripped": ("optimizer", "(1.0 - self.beta1**self.iter)         \n",
                                     "(1.0 - self.beta1**self.iter)\n"),
    "trailing whitespace added": ("util", "    return y[5:len(y)-5]\n",
                                  "    return y[5:len(y)-5] \n"),
    "CRLF line ending": ("gradient", "def numerical_gradient(f, x):\n",
                         "def numerical_gradient(f, x):\r\n"),
    "tab for spaces": ("layers", "        self.mask = (x <= 0)\n", "\tself.mask = (x <= 0)\n"),
    # Inside the hunks: the copy no longer has the approved lines.
    "lr_t cast removed": ("optimizer", "lr_t.astype(params[key].dtype) * ", "lr_t * "),
    "lr_t cast to float32": ("optimizer", "lr_t.astype(params[key].dtype)",
                             "lr_t.astype(np.float32)"),
    "eps default": ("optimizer", "beta2=0.999, eps=1e-7)", "beta2=0.999, eps=1e-8)"),
    "im2col dtype": ("util", "dtype=input_data.dtype)", "dtype=np.float64)"),
    "header entry": ("layers", "#   - Added the class ChannelBatchNorm",
                     "#   - Added the class ChannelBatchNorm2"),
}


def _revert_item(approved, name):
    return (f"ref/dlfs/{name}.py: reverting its approved hunks ({len(approved[name])}) gives "
            f"common/{name}.py byte for byte")


@pytest.mark.parametrize("case", WRONG_COPIES)
def test_diff_check_fails_on_a_wrong_copy(copies, approved, case):
    name, old, new = WRONG_COPIES[case]
    wrong = dict(copies)
    wrong[name] = _replace_once(copies[name].decode("utf-8"), old, new).encode("utf-8")
    report = cu.Report(echo=False)
    cu.check_diff(report, wrong)
    assert [item.name for item in report.failed()] == [_revert_item(approved, name)]


def test_diff_check_fails_without_the_final_newline(copies, approved):
    wrong = dict(copies)
    wrong["gradient"] = copies["gradient"].removesuffix(b"\n")
    assert wrong["gradient"] != copies["gradient"]
    report = cu.Report(echo=False)
    cu.check_diff(report, wrong)
    assert [item.name for item in report.failed()] == [_revert_item(approved, "gradient")]


# (copy, hunk index, wrong note); each breaks the mapping between hunks and header entries.
WRONG_NOTES = {
    "no note": ("optimizer", 2, ""),
    "names no entry": ("optimizer", 1, "Adam takes an epsilon argument"),
    "names two entries": ("optimizer", 1, "Adam"),
    "an entry left unnamed": ("optimizer", 2, "Adam takes an eps argument"),
}


@pytest.mark.parametrize("case", WRONG_NOTES)
def test_note_mapping_fails_on_a_wrong_note(copies, approved, case):
    name, index, note = WRONG_NOTES[case]
    hunks = [types.SimpleNamespace(**vars(hunk)) for hunk in approved[name]]
    assert hunks[index].note != note
    hunks[index].note = note
    entries = cu.header_modifications(copies[name].decode("utf-8"))
    assert cu.note_mapping_problems(approved[name], entries) == []
    assert cu.note_mapping_problems(hunks, entries) != []


@pytest.mark.parametrize("text", [
    "--- a/common/util.py\n+++ b/ref/dlfs/util.py\n@@ -1,2 +1,2 @@ note\n x\n\n",
    "--- a/common/nope.py\n+++ b/ref/dlfs/nope.py\n",
    "preamble only\n",
], ids=["context line without its space", "not a copy", "no file"])
def test_parse_diff_rejects_malformed_text(text):
    with pytest.raises(ValueError):
        cu.parse_diff(text)


def test_parse_diff_rejects_crlf_line_endings():
    text = cu.APPROVED_DIFF.read_bytes().decode("utf-8")
    cu.parse_diff(text)
    with pytest.raises(ValueError):
        cu.parse_diff(text.replace("\n", "\r\n"))


# --- The bit comparison catches wrong code -------------------------------------------------------


def _module_from_text(name, text):
    module = types.ModuleType(f"wrong_{name}")
    exec(compile(text, f"<wrong ref/dlfs/{name}.py>", "exec"), module.__dict__)
    return module


# (copy, text, replacement, the bit-comparison groups that must fail)
WRONG_CODE = {
    "lr_t cast removed": ("optimizer", "lr_t.astype(params[key].dtype) * ", "lr_t * ",
                          {LR_T_GROUP}),
    "lr_t cast to float32": ("optimizer", "lr_t.astype(params[key].dtype)",
                             "lr_t.astype(np.float32)", {S1_GROUP}),
    "lr_t cast to float16": ("optimizer", "lr_t.astype(params[key].dtype)",
                             "lr_t.astype(np.float16)", {S1_GROUP, LR_T_GROUP}),
    "eps default": ("optimizer", "beta2=0.999, eps=1e-7)", "beta2=0.999, eps=1e-8)",
                    {S1_GROUP, LR_T_GROUP}),
    "im2col float64": ("util", "dtype=input_data.dtype)", "dtype=np.float64)", {S1_GROUP}),
    "col2im float32": ("util", "dtype=col.dtype)", "dtype=np.float32)", {S1_GROUP}),
}


@pytest.mark.parametrize("case", WRONG_CODE)
def test_bit_comparison_fails_on_wrong_code(copies, rebuilt, case):
    name, old, new, failing_groups = WRONG_CODE[case]
    original = cu.load_original(rebuilt, "<rebuilt>")
    modules = {n: importlib.import_module(f"ref.dlfs.{n}") for n in cu.NAMES}
    modules[name] = _module_from_text(name, _replace_once(copies[name].decode("utf-8"), old, new))
    report = cu.Report(echo=False)
    for group, sections, seed in cu.BIT_GROUPS:
        cu.run_sections(report, group, sections, original, types.SimpleNamespace(**modules), seed)
    assert {item.group for item in report.failed()} == failing_groups


def test_a_section_that_records_nothing_fails():
    def records_nothing(report, o, r, rng):
        pass

    report = cu.Report(echo=False)
    cu.run_sections(report, "group", [records_nothing], None, None, 0)
    assert _failed(report) == ["[group] records_nothing records at least one item"]
