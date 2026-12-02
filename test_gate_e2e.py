"""
Behaviour tests for the test gate's browser-journey step (TEST_GATE_E2E).

The failure these exist for: a build that changed what dragging a pipeline
card does passed every gate, shipped, and failed CI's browser journey "moving
a card to the next column persists the candidate's stage". The gate ran the
unit suites and lint; CI also drove the app in a browser. The fix round that
followed cost a CI round trip the gate could have saved.

`run_e2e_gate` is extracted from entrypoint.sh and run for real with stand-in
commands for each verdict; its collaborators (keep_gate_log, report_event,
record_gate_failure) are recorded rather than reimplemented. The compose and
image wiring is checked as configuration.

Run: python3 test_gate_e2e.py
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRYPOINT = os.path.join(HERE, "cline-builder", "entrypoint.sh")
COMPOSE = os.path.join(HERE, "docker-compose.ephemeral-veriform.yml")
DOCKERFILE = os.path.join(HERE, "cline-builder", "Dockerfile")
E2E_SCRIPT = os.path.join(HERE, "cline-builder", "ephemeral", "veriform-e2e.sh")
RESET = os.path.join(HERE, "cline-builder", "ephemeral", "veriform-reset-db.mjs")
INIT_SQL = os.path.join(HERE, "cline-builder", "ephemeral", "veriform-init.sql")

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name} {detail}")
        FAILURES.append(name)


def _extract(source, start_pattern, end_pattern):
    lines = source.splitlines()
    start = next(i for i, ln in enumerate(lines) if re.match(start_pattern, ln))
    end = next(i for i, ln in enumerate(lines[start:], start) if re.match(end_pattern, ln))
    return "\n".join(lines[start:end + 1])


def run_gate(e2e_cmd, timeout_secs=30):
    """Run the real run_e2e_gate with TEST_GATE_E2E=e2e_cmd; return (rc, stdout, calls)."""
    src = open(ENTRYPOINT, encoding="utf-8").read()
    fn = _extract(src, r"^run_e2e_gate\(\) \{", r"^\}")
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, ".cline_logs"))
        fn = fn.replace("/workspace", root)
        script = f"""
set -euo pipefail
CALLS={root}/calls.txt
TEST_GATE_E2E_TIMEOUT={timeout_secs}
keep_gate_log() {{ echo "keep $2 $3" >> "$CALLS"; echo ".cline_context/test_gate/x_iter$2_exit$3.txt"; }}
report_event() {{ echo "event $1" >> "$CALLS"; }}
record_gate_failure() {{ echo "record $3 $4" >> "$CALLS"; }}
{fn}
# Called as run_test_gate calls it: in an || context, where set -e is off.
rc=0
run_e2e_gate 2 || rc=$?
echo "RC=$rc"
"""
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                           env={**os.environ, "TEST_GATE_E2E": e2e_cmd})
        calls_path = os.path.join(root, "calls.txt")
        calls = open(calls_path).read() if os.path.exists(calls_path) else ""
    m = re.search(r"RC=(\d+)", r.stdout)
    return (int(m.group(1)) if m else None), r.stdout + r.stderr, calls


def test_unset_is_a_no_op():
    src = open(ENTRYPOINT, encoding="utf-8").read()
    fn = _extract(src, r"^run_e2e_gate\(\) \{", r"^\}")
    r = subprocess.run(["bash", "-c", "set -euo pipefail\n" + fn + "\nunset TEST_GATE_E2E\nrun_e2e_gate 1; echo RC=$?"],
                       capture_output=True, text=True)
    check("returns 0 with TEST_GATE_E2E unset", "RC=0" in r.stdout, r.stdout + r.stderr)


def test_pass_reports_without_claiming_the_main_gate_event():
    rc, out, calls = run_gate("echo 'E2E PASSED: every step'; exit 0")
    check("returns 0", rc == 0, out)
    check("pass event", "event 🧭 Browser journeys passed:" in calls, calls)
    check("does not reuse 'Test gate passed' (ship.py reads that)", "Test gate passed" not in calls, calls)
    check("log kept with an e2e exit tag", "keep 2 e2e0" in calls, calls)


def test_a_failed_journey_is_a_code_verdict_for_the_next_iteration():
    rc, out, calls = run_gate(
        "echo '  1) [chromium] › e2e/pipeline.spec.ts:10:1 › moving a card persists the stage';"
        "echo 'Expected: \"screening\"'; echo 'Received: \"sourced\"';"
        "echo 'E2E FAILED: npm run e2e'; exit 1")
    check("returns 1", rc == 1, out)
    check("recorded for the next iteration", "record 1 " in calls, calls)
    check("the record says to update the journey, not revert the feature",
          "needs its journey updated in UI_testing/e2e/" in calls, calls)
    check("the event names the failing step", "as CI's ui / verify would: npm run e2e" in calls, calls)
    check("the failing journey is shown in the build log", "pipeline.spec.ts" in out and "Received" in out, out)


def test_an_environment_fault_is_skipped_and_never_a_pass():
    rc, out, calls = run_gate("echo 'E2E ENVIRONMENT: could not install Chromium'; exit 3")
    check("returns 0 (does not fail the build)", rc == 0, out)
    check("reported as skipped", "event ⚠️ Browser journeys skipped" in calls, calls)
    check("the reason is in the event", "could not install Chromium" in calls, calls)
    check("not reported as passed", "passed" not in calls, calls)
    check("not recorded as a code failure", "record" not in calls, calls)


def test_a_timeout_is_a_failure():
    rc, out, calls = run_gate("sleep 5", timeout_secs=1)
    check("returns 1", rc == 1, out)
    check("timeout recorded", "record 124 the browser journeys timed out" in calls, calls)


def test_the_gate_runs_it_only_after_the_main_suite_passes():
    src = open(ENTRYPOINT, encoding="utf-8").read()
    gate = _extract(src, r"^run_test_gate\(\) \{", r"^\}")
    m = re.search(r'report_event "🧪 Test gate passed:.*?"\n\s+run_e2e_gate "\$ITERATION" \|\| return 1\n\s+return 0',
                  gate)
    check("called on the pass path, failing the gate when it fails", m is not None)
    check("called nowhere else in the gate", gate.count("run_e2e_gate") == 1)


def test_wiring():
    compose = open(COMPOSE, encoding="utf-8").read()
    check("TEST_GATE_E2E set", "- TEST_GATE_E2E=bash /app/e2e-gate.sh" in compose)
    check("script mounted", "./cline-builder/ephemeral/veriform-e2e.sh:/app/e2e-gate.sh:ro" in compose)
    check("browser cache volume mounted", "- playwright-browsers:/ms-playwright" in compose)
    check("volume declared", re.search(r"^volumes:\n(.*\n)*?  playwright-browsers:", compose, re.M) is not None)
    docker = open(DOCKERFILE, encoding="utf-8").read()
    check("Chromium system deps installed", "install-deps chromium" in docker)
    check("browsers path set", "ENV PLAYWRIGHT_BROWSERS_PATH=/ms-playwright" in docker)
    check("cache dir writable by the build uid", "chmod 0777 /ms-playwright" in docker)
    check("reset recreates veriform_uitest", '"veriform_uitest"' in open(RESET).read())
    check("init creates veriform_uitest", "CREATE DATABASE veriform_uitest" in open(INIT_SQL).read())
    env_doc = open(os.path.join(HERE, "builder-env.ephemeral-veriform.md"), encoding="utf-8").read()
    check("build agents are told how to run the journeys", "bash /app/e2e-gate.sh" in env_doc)
    check("and to update a journey, not revert a deliberate change",
          "never revert the feature to satisfy" in env_doc)


def test_script_mirrors_ci_steps_in_order():
    s = open(E2E_SCRIPT, encoding="utf-8").read()
    s = s[s.index("cd /workspace || exit 3"):]  # the body, not the header comment
    order = ["npx tsc --noEmit -p .", "npm test --silent", "run db:migrate",
             "npm run uitest:stack", "npx playwright install --only-shell chromium",
             "src/warm-dev-server.ts", "src/runner.ts --verify-only", "npm run e2e"]
    pos = [s.find(x) for x in order]
    check("every CI step present", all(p >= 0 for p in pos), dict(zip(order, pos)))
    check("in CI's order", pos == sorted(pos), pos)
    check("the stack is stopped on exit", "trap stop_stack EXIT" in s)
    check("journeys run against a *_uitest database", "veriform_uitest" in s)
    r = subprocess.run(["bash", "-n", E2E_SCRIPT], capture_output=True, text=True)
    check("script parses", r.returncode == 0, r.stderr)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        print(f"\n{t.__name__}")
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            FAILURES.append(f"{t.__name__}: {e}")
    print("\n" + ("-" * 60))
    print("FAILED:" if FAILURES else "ALL PASSED", len(FAILURES) or "")
    for f in FAILURES:
        print("  -", f)
    sys.exit(1 if FAILURES else 0)
