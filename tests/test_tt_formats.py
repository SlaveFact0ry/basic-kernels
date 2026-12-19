"""How bk_tt variants with mixed device formats are judged, and what their limits do not catch (tests/conftest.py).

By the repository owner's decision every output of a bk_tt variant is judged with the table of its own registered
format: a Float32 output under ("tt", "fp32", "det") (TT_FP32), a Float16_b output under ("tt", "bf16", "det")
(TT_BF16), the inputs rounded as registered and the reference recomputed from them (ref/bf16_case.py); the precision
column of `list` is a display value, bf16 when any tensor of the variant is Float16_b and fp32 otherwise
(tests/tolerances.py, tt_listed_precision), and a variant whose list disagrees with its formats fails its parameters
before it runs. The tests here run a throwaway bk_tt (an executable Python script written here, whose `list` and
`describe` each test gives) through tests/conftest.py's discovery, parameters and Harness.check, on op02_softmax_ce
model_b100 with x and dx Float16_b and loss Float32.

The summary section "tt kernels: the must-fail computations ... do not catch" lists, for every bk_tt kernel judged in
the session, the must-fail computations of tests/fp32_candidates.py its registered formats' limits do not catch
(fp32_candidates.registered_uncaught, over the pinned measurements' seeds and batch sizes): checked here on op01_adam,
whose all-Float16_b list is the pinned one (tests/tt_bf16_candidates_tolerances.md) and whose formats as the repository
owner decided them (p, m, v Float32) leave nothing uncaught, and on the softmax variant above, for which nothing is
uncaught.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests import case_files, tolerances
from tests.compare import compare
from tests.test_tolerances import TT_BF16_FILE, _pinned

REPOSITORY = Path(__file__).resolve().parents[1]
OP = "op02_softmax_ce"
CASE = "model_b100"
# The variants of the stand-in: kind and what `run` does. mixed: a correct float32 softmax of the inputs it is given,
# each output rounded to bfloat16 where its format is Float16_b; loss_off: the same, its loss 1e-4 relative off (2.7e-4
# absolute: within TT_BF16's loss limit, about 0.021, far outside TT_FP32's, about 2.9e-6).
VARIANTS = {"mixed": "kernel", "loss_off": "kernel"}
MIXED = {"format": "Float16_b", "format.loss": "Float32", "format.t": "Int32"}  # x, dx Float16_b; loss Float32
TT_RUNNER = '''\
"""A throwaway bk_tt: `list` and `describe` print what the test gave; `run` computes op02_softmax_ce."""
import json
import sys
from pathlib import Path

sys.path.insert(0, @REPOSITORY@)
import numpy as np

from ref.bf16_case import BFLOAT16, is_bf16, parse_described, round_to_bf16, tensor_formats
from tests.fp32_candidates import _softmax_ce

LISTED, DESCRIBED = @LISTED@, @DESCRIBED@
LOG = Path(__file__).with_suffix(".log")
with LOG.open("a") as log:
    log.write(sys.argv[1] + "\\n")
if sys.argv[1] == "list":
    sys.stdout.write(LISTED)
    sys.exit(0)
if sys.argv[1] == "describe":
    sys.stdout.write(DESCRIBED)
    sys.exit(0)

op, options = sys.argv[2], dict(zip(sys.argv[3::2], sys.argv[4::2]))
variant, case, out = options["--variant"], Path(options["--case"]), Path(options["--out"])
manifest = json.loads((case / "manifest.json").read_text())
formats = tensor_formats(parse_described(DESCRIBED)[(op, variant)], manifest)
inputs = {name: np.load(case / entry["file"]) for name, entry in manifest["inputs"].items()}
for name, array in inputs.items():  # bk_tt rounds nothing: a Float16_b input must be exact
    if formats[name] == BFLOAT16 and not is_bf16(array):
        print(f"bk_tt: error: input {name} is not exact in bfloat16", file=sys.stderr)
        sys.exit(1)
outputs = _softmax_ce(inputs, manifest["params"])
if variant == "loss_off":
    outputs["loss"] = outputs["loss"] * np.float32(1 + 1e-4)
for name, array in outputs.items():
    np.save(out / f"{name}.npy", round_to_bf16(array) if formats[name] == BFLOAT16 else array)
iters = int(options["--iters"])
timing = {"backend": "tt", "op": op, "variant": variant, "case": manifest["case"], "timer": "tt_device_profiler",
          "warmup": int(options["--warmup"]), "iters_ms": [0.5] * iters, "median_ms": 0.5, "host_wall_ms": 1.0}
(out / "timing.json").write_text(json.dumps(timing))
'''


def _listing(precision="bf16"):
    return "".join(f"{OP} {variant} {kind} {precision} det\n" for variant, kind in VARIANTS.items())


def _describing(formats=MIXED):
    return "".join(f"{OP} {variant} {key}: {value}\n" for variant, kind in VARIANTS.items()
                   for key, value in {"kind": kind, "math_fidelity": "HiFi4", **formats, "view": "last_two"}.items())


def _tt_runner(tmp_path, listed=None, described=None):
    """The throwaway bk_tt, an executable at tmp_path/bin/bk_tt; each start appends its command to bk_tt.log."""
    script = tmp_path / "bin" / "bk_tt"
    script.parent.mkdir(parents=True, exist_ok=True)
    values = {"@REPOSITORY@": repr(str(REPOSITORY)), "@LISTED@": repr(listed or _listing()),
              "@DESCRIBED@": repr(described or _describing())}
    text = TT_RUNNER
    for placeholder, value in values.items():
        text = text.replace(placeholder, value)
    script.write_text(f"#!{sys.executable}\n{text}", encoding="utf-8")
    script.chmod(0o755)
    return script


def _calls(script):
    log = script.with_suffix(".log")
    return log.read_text().split() if log.exists() else []


def _parameter(conftest_module, script, variant):
    """The test_runner_case parameter of variant on op02_softmax_ce model_b100, made as the session makes it."""
    found = conftest_module._discover("tt", script, SimpleNamespace(timeout=120.0))
    assert found.problem is None, found.problem
    (row,) = [row for row in found.rows if row.variant == variant]
    params = conftest_module._op_params("tt", found.command, row, case_files.cases_dir(), {"model_b100", "model_b128"},
                                        {}, found.described[(OP, variant)])
    (param,) = [param for param in params if param.id.endswith(f"/{CASE}")]
    return param


def _outcome(judge, rc):
    """("passed", "") or ("failed" or another outcome, the message) of Harness.check."""
    try:
        judge.check(rc)
    except pytest.fail.Exception as raised:
        return "failed", str(raised)
    except pytest.skip.Exception as raised:
        return "skipped", str(raised)
    return "passed", ""


def _judge(harness, tmp_path):
    return harness.isolated(tmp_path / "out", warmup=1, iters=2, timeout=120.0)


@pytest.fixture(scope="module")
def softmax_case():
    found = [case for case in case_files.dumped_cases() if (case.op, case.name) == (OP, CASE)]
    assert found, case_files.missing_message()
    return found[0]


# --- the key of each output ---------------------------------------------------------------------------------


def test_the_key_of_a_tt_output_is_its_formats():
    """Float32 -> fp32, Float16_b -> bf16, anything else a KeyError naming it; a variant lists bf16 when any of its
    tensors is Float16_b, fp32 otherwise."""
    assert [tolerances.tt_precision(name) for name in ("Float32", "Float16_b")] == ["fp32", "bf16"]
    for other in ("Int32", "Bfp8_b", "float32"):
        with pytest.raises(KeyError, match=f"device format {other!r}"):
            tolerances.tt_precision(other)
    assert tolerances.tt_listed_precision({"x": "Float32", "t": "Int32", "dx": "Float16_b"}) == "bf16"
    assert tolerances.tt_listed_precision({"x": "Float32", "t": "Int32", "dx": "Float32"}) == "fp32"


def test_judged_precision_is_the_lists_except_for_tt(conftest_module):
    """judged_precision: the list's precision for fake, cuda and vk, whatever a description says; for tt each output's
    registered format's."""
    row = conftest_module.ListRow(OP, "mixed", "kernel", "bf16", "det")
    described = tuple({"kind": "kernel", **MIXED}.items())
    for backend in ("fake", "cuda", "vk"):
        assert conftest_module.judged_precision(backend, row, None, "loss") == "bf16"
    assert conftest_module.judged_precision("tt", row, described, "loss") == "fp32"
    assert conftest_module.judged_precision("tt", row, described, "dx") == "bf16"


def test_each_output_is_judged_with_the_table_of_its_format(conftest_module, harness, tmp_path, softmax_case):
    """In one variant, loss registered Float32 is judged under TT_FP32 and dx registered Float16_b under TT_BF16,
    both against the reference recomputed from the rounded x: a correct kernel passes, and the kernel whose loss is
    1e-4 relative off (within TT_BF16's loss limit, outside TT_FP32's) fails on loss alone, the failure naming the
    output's format and key."""
    script = _tt_runner(tmp_path)
    judge = _judge(harness, tmp_path)
    assert _outcome(judge, _parameter(conftest_module, script, "mixed")) == ("passed", "")
    limits = {name: limit for _, name, _, limit, _, _ in judge.record.margins}
    derived = case_files.DumpedCase(OP, CASE, tmp_path / "out" / "bf16_cases" / OP / CASE / "kernel-x")
    loss = case_files.refs(derived, "loss")
    for name, table in (("loss", tolerances.TT_FP32), ("dx", tolerances.TT_BF16)):
        tol = table[(OP, name)]
        refs = case_files.refs(derived, name)
        bounds = tol.bound(getattr(refs, tol.ref).astype(np.float64), refs)
        assert bounds.min() <= limits[name] <= bounds.max(), name
    assert judge.record.tt_kernels == {(OP, "mixed"): ("det", (("x", "Float16_b"), ("t", "Int32"),
                                                               ("loss", "Float32"), ("dx", "Float16_b")))}
    result, message = _outcome(judge, _parameter(conftest_module, script, "loss_off"))
    assert result == "failed"
    problems = message.split("\n`")[0]
    assert ("loss: compare() under Tol(ref='fp32', bound=isclose(rtol=5.2e-07, atol=1.5e-06)) (output loss registered "
            "Float32: key (tt, fp32, det)) against the reference recomputed") in problems
    assert "dx:" not in problems
    off = np.load(tmp_path / "out" / "tt" / OP / "loss_off" / CASE / "loss.npy")
    assert compare(off, loss, tolerances.TT_BF16[(OP, "loss")]).ok  # the same value passes the bfloat16 limit


@pytest.mark.parametrize("listed, described, says", [
    ("fp32", _describing(), "`list` gives precision 'fp32', but its `describe` entry gives the formats x Float16_b, "
                            "t Int32, loss Float32, dx Float16_b, for which bk_tt lists 'bf16'"),
    ("bf16", _describing({"format": "Float32", "format.t": "Int32"}),
     "`list` gives precision 'bf16', but its `describe` entry gives the formats x Float32, t Int32, loss Float32, "
     "dx Float32, for which bk_tt lists 'fp32'"),
], ids=["fp32-listed-with-a-bfloat16-tensor", "bf16-listed-with-none"])
def test_a_listed_precision_the_formats_contradict_fails_the_variant(conftest_module, harness, tmp_path, listed,
                                                                    described, says, softmax_case):
    """The list's precision of a bk_tt variant is a display value that its formats fix (bf16 when any tensor is
    Float16_b, fp32 otherwise): a variant listed otherwise fails each of its parameters before the runner is started,
    naming both; discovery itself goes on (the runner's other variants still run)."""
    script = _tt_runner(tmp_path, _listing(listed), described)
    result, message = _outcome(_judge(harness, tmp_path), _parameter(conftest_module, script, "mixed"))
    assert result == "failed" and says in message
    assert _calls(script) == ["list", "describe"]


def test_an_override_is_used_by_the_output_of_its_format(conftest_module):
    """The overrides section's "listed" line: an override under ("tt", "fp32", "det") for loss is used by the mixed
    variant (loss registered Float32), one under ("tt", "bf16", "det") for loss is not, although the variant lists
    bf16; one for dx the other way round."""
    row = conftest_module.ListRow(OP, "mixed", "kernel", "bf16", "det")
    found = conftest_module.Discovery("tt", Path("bk_tt"), rows=(row,),
                                      described={(OP, "mixed"): tuple({"kind": "kernel", **MIXED}.items())})
    config = SimpleNamespace(stash={conftest_module.OPTIONS: SimpleNamespace(backends=("tt",)),
                                    conftest_module.DISCOVERY: {"tt": found}})
    tol = tolerances.TT_FP32[(OP, "loss")]

    def use(precision, output):
        entry = tolerances.OverrideInForce("tt", precision, "det", OP, "mixed", output, tol, tol, "why")
        return conftest_module._override_use(config, entry)

    assert use("fp32", "loss").startswith("used:") and use("bf16", "dx").startswith("used:")
    assert use("bf16", "loss").startswith("not used") and use("fp32", "dx").startswith("not used")


# --- what the limits do not catch: the summary section ------------------------------------------------------


class Reporter:
    """A stand-in for pytest's terminal reporter: the lines written, a section as "== <title>"."""

    def __init__(self):
        self.lines = []

    def write_line(self, line):
        self.lines.append(line)

    def section(self, title):
        self.lines.append(f"== {title}")


def _section(conftest_module, kernels):
    """The lines of the summary section for a Record whose judged bk_tt kernels are kernels."""
    record = conftest_module.Record()
    record.tt_kernels.update(kernels)
    reporter = Reporter()
    conftest_module._tt_uncaught_section(reporter, None, record)
    return reporter.lines


ADAM_BF16 = (("p", "Float16_b"), ("g", "Float16_b"), ("m", "Float16_b"), ("v", "Float16_b"))
# p, m, v Float32: decided by the repository owner
ADAM_OWNER = (("p", "Float32"), ("g", "Float16_b"), ("m", "Float32"), ("v", "Float32"))
ADAM_FP32 = (("p", "Float32"), ("g", "Float32"), ("m", "Float32"), ("v", "Float32"))


def test_the_section_lists_what_the_registered_formats_do_not_catch(conftest_module):
    """op01_adam with every tensor Float16_b: exactly the 31 combinations the pinned all-bfloat16 measurements report
    as not caught (tests/tt_bf16_candidates_tolerances.md), each on one line in the admits lines' form, with its
    instances and ratio; with the formats the repository owner decided (p, m, v Float32, g Float16_b) nothing, said in
    one line. The two share no computed list: each variant's comes from its own formats."""
    lines = _section(conftest_module, {("op01_adam", "all_bf16"): ("det", ADAM_BF16),
                                        ("op01_adam", "state_fp32"): ("det", ADAM_OWNER),
                                        ("op01_adam", "all_fp32"): ("det", ADAM_FP32)})
    assert lines[0] == ("== tt kernels: the must-fail computations their registered formats' limits do not catch "
                        "(information, not judged)")
    start = lines.index("op01_adam all_bf16: p Float16_b, g Float16_b, m Float16_b, v Float16_b; judged p tt/bf16/det, "
                        "m tt/bf16/det, v tt/bf16/det")
    owner = lines.index("op01_adam state_fp32: p Float32, g Float16_b, m Float32, v Float32; judged p tt/fp32/det, "
                        "m tt/fp32/det, v tt/fp32/det")
    listed = lines[start + 1:owner]
    _, _, pinned = _pinned(TT_BF16_FILE)
    expected = {(label, name): value for (op, label, name), value in pinned.items() if op == "op01_adam"}
    assert len(listed) == len(expected) == 31
    shown = {}
    for line in listed:
        name, label, output, fmt, key, ratio, missed = _parse_uncaught(line)
        assert (fmt, key) == ("Float16_b", "tt/bf16/det"), line
        shown[(label, name)] = (missed, ratio)
    assert set(shown) == set(expected) and len(listed) == len(set(shown))
    for combination, (count, ratio) in expected.items():
        assert shown[combination] == (count, ratio), combination
    none = "    uncaught: none (every must-fail computation is caught in every instance)"
    assert lines[owner + 1:] == [none, "op01_adam all_fp32: p Float32, g Float32, m Float32, v Float32; judged p "
                                       "tt/fp32/det, m tt/fp32/det, v tt/fp32/det", none]


def _parse_uncaught(line):
    """(computation, case label, output, format, key, ratio, "k of n") of an "uncaught (must fail)" line."""
    head, _, rest = line.partition(" (must fail): ")
    assert head == "    uncaught", line
    what, _, details = rest.rpartition(" (")
    name, _, label = what.rpartition(" on ")
    output, fmt, key, ratio, missed = details.rstrip(")").split(", ")
    return name, label, output, fmt, key, float(ratio.removeprefix("ratio ")), missed.removesuffix(" instances")


def test_a_judged_kernel_with_nothing_uncaught_gets_the_line_that_says_so(conftest_module, harness, tmp_path,
                                                                          softmax_case):
    """A session that judged the mixed softmax variant (through Harness.check, which records it) prints it with its
    formats and keys, and that none of the must-fail computations is uncaught for it; a session that judged no bk_tt
    kernel prints no such section."""
    judge = _judge(harness, tmp_path)
    assert _outcome(judge, _parameter(conftest_module, _tt_runner(tmp_path), "mixed")) == ("passed", "")
    reporter = Reporter()
    conftest_module._tt_uncaught_section(reporter, None, judge.record)
    assert reporter.lines[1:] == [
        reporter.lines[1],
        "op02_softmax_ce mixed: x Float16_b, t Int32, loss Float32, dx Float16_b; judged loss tt/fp32/det, "
        "dx tt/bf16/det",
        "    uncaught: none (every must-fail computation is caught in every instance)"]
    assert reporter.lines[1].startswith("tests/fp32_candidates.py's computations tagged must fail, at seeds 0, 1, 2, "
                                        "3, 4 and B = 100 and 128")
    assert _section(conftest_module, {}) == []


def test_the_section_says_when_a_list_cannot_be_computed(conftest_module):
    """A kernel whose key does not exist (nondet: bk_tt has none) gets one line saying the list was not evaluated and
    why; the section goes on with the next kernel."""
    lines = _section(conftest_module, {("op01_adam", "atomic"): ("nondet", ADAM_OWNER),
                                        ("op01_adam", "state_fp32"): ("det", ADAM_OWNER)})
    assert lines[3].startswith("    uncaught: not evaluated (KeyError: ") and "no PROVISIONAL key" in lines[3]
    assert lines[-1] == "    uncaught: none (every must-fail computation is caught in every instance)"


def test_the_section_is_in_the_summary(conftest_module):
    assert conftest_module._tt_uncaught_section in conftest_module.SUMMARY_SECTIONS
    assert conftest_module.Record().tt_kernels == {}


def test_the_formats_report_of_the_command_line(capsys):
    """`python -m tests.fp32_candidates --formats ...` prints its command line first, the environment, the model,
    then per op every must-fail computation's instances caught and ratios per output, with each output's format and
    key, and the computations not caught; a tensor the op does not have is a usage error."""
    from tests import fp32_candidates as fc

    assert fc.main(["--formats", "Float32", "--formats", "g=Float16_b", "--op", "op01_adam", "--seed", "0"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == ("`uv run python -m tests.fp32_candidates --formats Float32 --formats g=Float16_b --seed 0 "
                        "--op op01_adam`")
    assert fc.FORMATS_MODEL in lines and "## op01_adam: p Float32, g Float16_b, m Float32, v Float32" in lines
    head = next(line for line in lines if line.startswith("| case label |"))
    assert "p (Float32, tt/fp32/det)" in head and "v (Float32, tt/fp32/det)" in head
    row = next(line for line in lines if line.startswith("| W2 | p updated with the old v |"))
    assert row.split(" | ")[2] == "1 of 1"
    assert [line for line in lines if line][-1] == "Not caught: none"
    with pytest.raises(SystemExit):
        fc.main(["--formats", "w=Float16_b", "--op", "op01_adam"])
    capsys.readouterr()
