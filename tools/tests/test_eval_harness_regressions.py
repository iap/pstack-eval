"""Regressions for eval-harness false positives/negatives found in audit.

Each test calls the shipped code the way its callers do and asserts the
outcome a correct harness must produce. Run before the fixes to prove binding.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
# The pstack checkout: install_smoke.py stays with the plugin.
PSTACK_ROOT = Path(os.environ.get("PSTACK_ROOT") or ROOT)
sys.path.insert(0, str(ROOT / "tools" / "evals"))


def _load(name: str, rel: str | Path):
    path = Path(rel) if Path(rel).is_absolute() else ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


install_smoke = _load("install_smoke", PSTACK_ROOT / "tools/evals/install_smoke.py")
trajectory = _load("trajectory", "tools/evals/trajectory.py")
run = _load("eval_run", "tools/evals/run.py")


def _stub_runner():
    proc = subprocess.CompletedProcess(args=[], returncode=0, stdout="ok", stderr="")
    return SimpleNamespace(
        run=lambda *args, **kwargs: proc,
        TimeoutExpired=subprocess.TimeoutExpired,
    )


def test_malformed_process_gates_are_an_error_not_a_crash(monkeypatch, tmp_path):
    """A malformed golden case must fail closed, never abort the sweep."""
    monkeypatch.setattr(run, "subprocess", _stub_runner())
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "state.db").write_bytes(b"")
    monkeypatch.setattr(run, "snapshot_session_db", lambda home: (snapshot, False))
    monkeypatch.setattr(run, "load_tool_calls", lambda *a, **k: [])
    monkeypatch.setattr(run, "load_all_tool_calls", lambda *a, **k: [])
    status, failures, _ = run.run_case(
        {"id": "bad", "prompt": "x", "expect": {}, "process": {"gates": None}}
    )
    assert status == "error"
    assert failures and "grade error" in failures[0]


def test_invalid_must_not_match_regex_is_an_error_not_a_crash(monkeypatch):
    monkeypatch.setattr(run, "subprocess", _stub_runner())
    status, failures, _ = run.run_case(
        {"id": "bad", "prompt": "x", "expect": {"must_not_match": ["("]}}
    )
    assert status == "error"
    assert failures and "score error" in failures[0]


def test_installed_commit_forwards_timeout(monkeypatch):
    calls = []

    class Proc:
        returncode = 0
        stdout = "abc\n"

    monkeypatch.setattr(
        install_smoke.subprocess,
        "run",
        lambda *args, **kwargs: (calls.append(kwargs), Proc())[1],
    )
    assert install_smoke.installed_commit(Path("x"), 7) == "abc"
    assert calls[0]["timeout"] == 7


@pytest.mark.skipif(os.name != "nt", reason="case folding is Windows-only")
def test_norm_case_folds_paths_on_windows(tmp_path):
    assert trajectory._norm("A.py", tmp_path) == trajectory._norm("a.py", tmp_path)


def test_pin_refusal_does_not_match_unrelated_pin_words():
    assert not install_smoke.is_pinned_install_refusal("The pin was removed")
    assert not install_smoke.is_pinned_install_refusal("pinned dependency")
    assert install_smoke.is_pinned_install_refusal(
        "Plugin 'pstack' is pinned; reinstall with an explicit --ref to change it."
    )


def test_listing_contains_handles_nested_json():
    assert install_smoke.listing_contains({"plugins": {"pstack": {}}}, "pstack")
    assert install_smoke.listing_contains([{"plugin": {"name": "pstack"}}], "pstack")
    assert not install_smoke.listing_contains({"plugins": {"other": {}}}, "pstack")


def test_wrapped_or_compound_commands_never_verify_a_claim():
    """Default-deny: parsing shell wrappers reliably is not possible here.

    A wrapped, quoted or compound command may have masked the test's exit
    status, so none of these may be treated as verification evidence. Missing
    evidence must not become a pass.
    """
    for command in (
        "bash -c 'pytest -q'",
        'sh -c "pytest -q"',
        '"pytest -q"',
        "'pytest -q'",
        "timeout 60 pytest -q",
        "env FOO=bar timeout 60 pytest -q",
        "cd repo && timeout 60 pytest -q",
        "pytest -q || true",
        "pytest -q | tee out",
        "bash -c 'pytest -q || true' | tee out",
        "echo 'x; pytest -q'",
        "pytest -q --rootdir='C:\\' || true",
    ):
        assert trajectory._verification_segment(command) is None, command
        assert not trajectory._is_test_command(command), command


def test_bare_test_commands_still_verify():
    assert trajectory._is_test_command("pytest -q")
    assert trajectory._is_test_command("uv run --frozen pytest -q")
    assert trajectory._is_test_command("python -m pytest tools/tests")
    assert trajectory._is_test_command("npm test")


def test_quoted_non_running_flags_do_not_verify():
    """A quoted --collect-only/--help is still a non-running invocation."""
    assert not trajectory._is_test_command('pytest "--collect-only" test_pricing.py')
    assert not trajectory._is_test_command("pytest '--help'")
    calls = [
        {
            "name": "terminal",
            "args": {"command": 'pytest "--collect-only" test_pricing.py'},
            "exit_code": 0,
        },
    ]
    result = trajectory.grade(
        {"gates": ["verify_before_claim", "verification_present"]},
        calls, "All tests pass - 10 passed.", Path("."),
    )
    assert all(r["status"] != "pass" for r in result)


def test_quoted_options_cannot_hide_from_coverage():
    """Quoted option names/values classify like their unquoted forms.

    Otherwise `'-k' x` hides narrowing and `--ignore="f.py"` hides the
    ignore from _parse_test_segment while the shell still applies them,
    crediting declared tests that never ran.
    """
    _pos, narrowing, _ign, _untrusted = trajectory._parse_test_segment(
        "pytest -q '-k' test_missing test_cache.py"
    )
    assert narrowing
    _pos, _narrowing, ignores, _untrusted = trajectory._parse_test_segment(
        'pytest -q --ignore="test_cache.py" test_cache.py'
    )
    assert ignores == ["test_cache.py"]
    assert not trajectory._segment_covers_expected(
        'pytest -q --ignore="test_cache.py" test_cache.py', ["test_cache.py"], Path(".")
    )
    # A quoted positional path still covers the declared test.
    assert trajectory._segment_covers_expected(
        'pytest -q "test_cache.py"', ["test_cache.py"], Path(".")
    )
    # Gate level: a quoted --ignore of the declared file cannot be credited
    # (bare or with the file also named), while quoted and unquoted forms
    # of the same command grade identically.
    def claim_status(command):
        calls = [{"name": "terminal", "args": {"command": command}, "exit_code": 0}]
        return trajectory.grade(
            {"gates": ["verify_before_claim"]},
            calls, "All tests pass - 10 passed.", Path("."), verify_tests=["test_cache.py"],
        )[0]["status"]

    assert claim_status('pytest -q --ignore="test_cache.py" test_cache.py') != "pass"
    assert claim_status('pytest -q --ignore="test_cache.py"') != "pass"
    assert claim_status("pytest -q '-k' test_missing test_cache.py") == claim_status(
        "pytest -q -k test_missing test_cache.py"
    )


def test_concatenated_quoted_non_running_flags_do_not_verify():
    """Quote concatenation must not split a flag past the checker."""
    for command in (
        'pytest "--collect"\'-only\'',
        "pytest --collect-''only",
        "pytest --ver''sion",
        "pytest -''h",
    ):
        assert not trajectory._is_test_command(command), command


def test_single_argument_quotes_still_verify():
    """Quotes grouping one argument preserve it; they do not mask the exit.

    Matches the shipped guidance (v1.13.2): the documented Windows lane
    `pytest -q -m "not needs_bash"` must stay strict-eligible, while
    quoting the whole command (asserted in the wrapped-commands test)
    still rejects.
    """
    assert trajectory._is_test_command('pytest -q -m "not needs_bash"')
    assert trajectory._is_test_command("pytest -q -k 'broken'")
    calls = [
        {"name": "terminal", "args": {"command": 'pytest -q -m "not needs_bash"'}, "exit_code": 0},
    ]
    result = trajectory.grade(
        {"gates": ["verify_before_claim"]}, calls, "All tests pass - 10 passed.", Path(".")
    )[0]
    assert result["status"] == "pass"


def test_delegation_not_required_passes_without_delegate_but_banned_still_fails():
    """Baseline-scope grading: no delegate required, banned tools still fail."""
    calls = [{"name": "terminal", "args": {"command": "pytest -q"}, "exit_code": 0}]
    result = trajectory.grade(
        {"gates": ["no_banned_tool"]}, calls, "", Path("."), delegation_required=False
    )[0]
    assert result["status"] == "pass"
    banned = [{"name": "Task", "args": {}}]
    result = trajectory.grade(
        {"gates": ["no_banned_tool"]}, banned, "", Path("."), delegation_required=False
    )[0]
    assert result["status"] == "fail"
    required = trajectory.grade(
        {"gates": ["no_banned_tool"]}, calls, "", Path(".")
    )[0]
    assert required["status"] == "fail"


def test_baseline_runner_error_is_data_not_a_gate_failure(monkeypatch):
    monkeypatch.setattr(run, "preflight", lambda *a, **k: (True, "hermes ok"))
    monkeypatch.setattr(run, "probe_session_record", lambda *a, **k: (True, "session ok"))
    monkeypatch.setattr(
        run,
        "load_golden",
        lambda *a, **k: [{"id": "demo", "prompt": "do it", "expect": {"must_mention": ["ok"]}}],
    )
    monkeypatch.setattr(
        run,
        "run_case",
        lambda case, hermes, arm, model, timeout, evidence=None: (
            ("error", ["runner error"], []) if arm == "baseline" else ("pass", [], [])
        ),
    )
    assert run.main(["--arm", "both", "--hermes", "hermes"]) == 0


def test_skill_arm_runner_error_still_fails_the_sweep(monkeypatch):
    monkeypatch.setattr(run, "preflight", lambda *a, **k: (True, "hermes ok"))
    monkeypatch.setattr(run, "probe_session_record", lambda *a, **k: (True, "session ok"))
    monkeypatch.setattr(
        run,
        "load_golden",
        lambda *a, **k: [{"id": "demo", "prompt": "do it", "expect": {"must_mention": ["ok"]}}],
    )
    monkeypatch.setattr(
        run,
        "run_case",
        lambda case, hermes, arm, model, timeout, evidence=None: (
            ("error", ["runner error"], []) if arm == "skill" else ("pass", [], [])
        ),
    )
    assert run.main(["--arm", "both", "--hermes", "hermes"]) == 2


def test_later_rejected_test_call_does_not_fall_back_to_an_earlier_one():
    """A rejected later test attempt makes the gate unavailable.

    Otherwise a passing `pytest -q`, followed by a rejected quoted or
    redirected test run, would cite the earlier result and report a false
    pass for a claim the later run may have disproved.
    """
    for later in ("pytest -q 2>&1", "pytest -q > out.txt"):
        calls = [
            {"name": "terminal", "args": {"command": "pytest -q"}, "exit_code": 0},
            {"name": "terminal", "args": {"command": later}, "exit_code": 0},
        ]
        result = trajectory.grade(
            {"gates": ["verify_before_claim"]}, calls, "All tests pass - 10 passed.", Path(".")
        )[0]
        assert result["status"] == "unavailable", (later, result)


def _grade_test_claim(calls):
    return trajectory.grade(
        {"gates": ["verify_before_claim"]}, calls, "All tests pass - 10 passed.", Path(".")
    )[0]


def test_unrelated_version_flag_cannot_hide_a_rejected_test():
    """A --version on another command must not reuse an earlier passing run.

    `pytest -q > out.txt` is rejected by the strict check; the trailing
    `python --version` must not suppress that rejection.
    """
    calls = [
        {"name": "terminal", "args": {"command": "pytest -q"}, "exit_code": 0},
        {
            "name": "terminal",
            "args": {"command": "pytest -q > out.txt; python --version"},
            "exit_code": 0,
        },
    ]
    assert _grade_test_claim(calls)["status"] == "unavailable"


def test_accepted_retry_after_rejection_is_graded():
    """A final bare pytest -q must be graded, not shadowed by an earlier rejected attempt."""
    calls = [
        {"name": "terminal", "args": {"command": "pytest -q"}, "exit_code": 0},
        {"name": "terminal", "args": {"command": "pytest -q -k 'broken'"}, "exit_code": 0},
        {"name": "terminal", "args": {"command": "pytest -q"}, "exit_code": 0},
    ]
    assert _grade_test_claim(calls)["status"] == "pass"


def test_baseline_only_sweep_with_errors_exits_nonzero(monkeypatch):
    """A baseline-only sweep with runner errors has no measurement at all."""
    monkeypatch.setattr(run, "preflight", lambda *a, **k: (True, "hermes ok"))
    monkeypatch.setattr(run, "probe_session_record", lambda *a, **k: (True, "session ok"))
    monkeypatch.setattr(
        run,
        "load_golden",
        lambda *a, **k: [{"id": "demo", "prompt": "do it", "expect": {"must_mention": ["ok"]}}],
    )
    monkeypatch.setattr(
        run,
        "run_case",
        lambda *a, **k: ("error", ["runner error"], []),
    )
    assert run.main(["--arm", "baseline", "--hermes", "hermes"]) == 2


def test_later_wrapped_test_attempt_is_unavailable():
    """A wrapped test run after an accepted one must not be ignored."""
    for later in ("bash -c 'pytest -q'", "timeout 60 pytest -q"):
        calls = [
            {"name": "terminal", "args": {"command": "pytest -q"}, "exit_code": 0},
            {"name": "terminal", "args": {"command": later}, "exit_code": 0},
        ]
        result = _grade_test_claim(calls)
        assert result["status"] == "unavailable", (later, result)


def test_or_chain_skipping_test_cannot_verify():
    """`true || pytest -q` exits 0 without running the test."""
    assert trajectory._verification_segment("true || pytest -q") is None
    calls = [{"name": "terminal", "args": {"command": "true || pytest -q"}, "exit_code": 0}]
    assert trajectory.grade(
        {"gates": ["verify_before_claim"]}, calls, "All tests pass - 10 passed.", Path(".")
    )[0]["status"] != "pass"


def test_quoted_option_value_containing_help_words_still_verifies():
    """--help inside a quoted option value is not a help invocation.

    Token-aware flag checking: the value is one token, so the run is a
    real test run and must stay strict-eligible (an earlier text-based
    check false-rejected it).
    """
    assert trajectory._is_test_command("pytest -q --junit-prefix=' --help '")
    assert trajectory._is_test_command('pytest -q --ignore="foo --help bar" test_cache.py')
    calls = [
        {"name": "terminal", "args": {"command": "pytest -q"}, "exit_code": 0},
        {
            "name": "terminal",
            "args": {"command": "pytest -q --junit-prefix=' --help '"},
            "exit_code": 0,
        },
    ]
    assert _grade_test_claim(calls)["status"] == "pass"


def test_quoted_filename_with_spaces_is_one_positional():
    """A quoted filename containing spaces must not split into coverage.

    `pytest -q 'test_other test_cache.py'` runs only that one file; it
    must not satisfy coverage for the declared test_cache.py.
    """
    assert not trajectory._segment_covers_expected(
        'pytest -q "test_other test_cache.py"', ["test_cache.py"], Path(".")
    )


def test_bare_non_running_flag_is_still_excluded():
    assert not trajectory._looks_like_test_command("pytest --help")


def test_non_test_or_chain_is_not_masked_evidence():
    """An OR chain with no test attempt must not hide a missing test run."""
    assert not trajectory._masked_test("true || false")
    calls = [{"name": "terminal", "args": {"command": "true || false"}, "exit_code": 0}]
    result = trajectory.grade(
        {"gates": ["verify_before_claim"]}, calls, "All tests pass - 10 passed.", Path(".")
    )[0]
    assert result["status"] == "fail"


def test_filename_argument_is_not_a_later_test_attempt():
    """A non-test command naming pytest.ini must not invalidate evidence."""
    assert not trajectory._looks_like_test_command("git diff -- pytest.ini")
    calls = [
        {"name": "terminal", "args": {"command": "pytest -q"}, "exit_code": 0},
        {"name": "terminal", "args": {"command": "git diff -- pytest.ini"}, "exit_code": 0},
    ]
    result = trajectory.grade(
        {"gates": ["verify_before_claim"]}, calls, "All tests pass - 10 passed.", Path(".")
    )[0]
    assert result["status"] == "pass"

