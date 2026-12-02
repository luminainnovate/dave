"""
Behaviour tests for what a build reports about itself, and for the privacy
checks in its safety audits.

The failures these exist for, all from one Jira Story run:

  - The verify step was told to "create a README" on every build. On an
    existing project that meant appending an entry per change to a README
    thousands of lines long, in the agent's words, which claimed tests that
    were never written and a file that was never changed. Those claims shipped.
  - Two privacy defects passed every gate: an admin endpoint returned live
    results for a survey that was still open, so two reads revealed one
    response; and a report table the reviewed company can read stored the
    reporter's user id beside an anonymous review.

The README choice is extracted from entrypoint.sh and run for real against a
temp workspace; `_gate_verification` is imported from ship.py and run against
a temp gate-log directory. Neither is reimplemented here.

Run: python3 test_truthful_verify.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ship  # noqa: E402

ENTRYPOINT = os.path.join(HERE, "cline-builder", "entrypoint.sh")
SAFETY_PROMPT = os.path.join(HERE, "cline-builder", "prompts", "safety.md")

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


# ---------------------------------------------------------------------------
# The verify step's README duty
# ---------------------------------------------------------------------------

def _readme_choice(with_readme):
    src = open(ENTRYPOINT, encoding="utf-8").read()
    block = _extract(src, r"^if \[ -f /workspace/README\.md \]; then", r"^fi$")
    with tempfile.TemporaryDirectory() as root:
        if with_readme:
            open(os.path.join(root, "README.md"), "w").write("# Existing project\n")
        script = block.replace("/workspace", root) + '\nprintf "%s\\n%s\\n" "$README_STEP" "$README_DONE"'
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    step, done = (r.stdout.split("\n") + ["", ""])[:2]
    return r, step, done


def test_existing_project_is_not_asked_to_write_a_readme():
    r, step, done = _readme_choice(with_readme=True)
    check("exit 0", r.returncode == 0, r.stderr)
    check("no 'MUST DO: Create a README'", "MUST DO" not in step, step)
    check("README left alone unless running the project changes", "ONLY if this change alters" in step,
          step)
    check("no section describing the change", "Do not add a section describing this change" in step,
          step)
    check("completion does not hinge on a README", done == "every task is implemented", done)


def test_new_build_still_must_write_a_readme():
    r, step, done = _readme_choice(with_readme=False)
    check("exit 0", r.returncode == 0, r.stderr)
    check("asked to create one", step.startswith("MUST DO: Create a 'README.md'"), step)
    check("completion needs it", done == "has a README", done)


def test_verify_prompt_uses_the_choice_and_it_is_made_before_iterating():
    src = open(ENTRYPOINT, encoding="utf-8").read()
    verify = src[src.index('VERIFY_MSG="'):src.index('VERIFY_MSG=$(act_mode')]
    check("step 3 is the README choice", "3) ${README_STEP}" in verify, verify[:400])
    check("step 5 names the matching condition", "${README_DONE}, create the file" in verify)
    check("no unconditional README order left", "MUST DO: Create a 'README.md'" not in verify)
    check("decided before the iteration loop",
          src.index("if [ -f /workspace/README.md ]; then")
          < src.index("while [ $ITERATION -lt $MAX_ITERATIONS ]"))


# ---------------------------------------------------------------------------
# The PR's Verification section, from the gate's logs
# ---------------------------------------------------------------------------

VITEST_LOG = (
    "\x1b[2m Test Files \x1b[22m \x1b[1m\x1b[32m122 passed\x1b[39m\x1b[22m\x1b[90m (122)\x1b[39m\n"
    "\x1b[2m      Tests \x1b[22m \x1b[1m\x1b[32m999 passed\x1b[39m\x1b[22m\x1b[90m (999)\x1b[39m\n"
    "some other output mentioning Tests in passing\n"
    " Test Files  218 passed | 2 skipped (220)\n"
    "      Tests  2995 passed | 70 skipped (3065)\n"
)


class Workspace:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.gate = os.path.join(self.root, ".cline_context", "test_gate")
        os.makedirs(self.gate)

    def log(self, name, text):
        with open(os.path.join(self.gate, name), "w") as f:
            f.write(text)

    def events(self, *texts):
        with open(os.path.join(self.root, ".cline_context", "build_events.jsonl"), "w") as f:
            for t in texts:
                f.write(json.dumps({"at": 0, "text": t}) + "\n")


def test_passing_gate_reports_command_iteration_and_runner_summaries():
    ws = Workspace()
    ws.log("20261130T064604Z_cline-builder-7_iter2_exit0.txt", VITEST_LOG)
    ws.events("🔁 Iteration 1/6 started.",
              "🧪 Test gate passed: `npm test --silent` (iteration 2). Log: `x`")
    out = ship._gate_verification(ws.root, "cline-builder-7")
    check("headed as the gate's, not the agent's", "not the build agent" in out, out)
    check("names the command and iteration", "`npm test --silent` passed on iteration 2" in out, out)
    check("links the kept log",
          ".cline_context/test_gate/20261130T064604Z_cline-builder-7_iter2_exit0.txt" in out, out)
    for s in ("Test Files 122 passed (122)", "Tests 999 passed (999)",
              "Test Files 218 passed | 2 skipped (220)", "Tests 2995 passed | 70 skipped (3065)"):
        check(f"summary line: {s}", f"  - {s}" in out, out)
    check("no ANSI codes", "\x1b" not in out)
    check("a non-summary line mentioning tests is not copied", "other output" not in out, out)


def test_newest_log_of_this_container_wins_and_others_are_ignored():
    ws = Workspace()
    ws.log("20261130T050000Z_cline-builder-7_iter1_exit1.txt", "Tests  1 failed\n")
    ws.log("20261130T060000Z_cline-builder-7_iter2_exit0.txt", " Tests  5 passed (5)\n")
    ws.log("20261130T070000Z_cline-builder-8_iter1_exit0.txt", " Tests  99 passed (99)\n")
    out = ship._gate_verification(ws.root, "cline-builder-7")
    check("iteration 2 reported", "passed on iteration 2" in out, out)
    check("its summary used", "Tests 5 passed (5)" in out, out)
    check("another container's log ignored", "99 passed" not in out, out)


def test_no_gate_log_says_completion_was_self_reported():
    ws = Workspace()
    out = ship._gate_verification(ws.root, "cline-builder-7")
    check("self-reported, plainly", "No test gate log for this build" in out
          and "self-reported" in out, out)
    check("an unknown container is the same", "self-reported" in ship._gate_verification(ws.root, ""))


def test_a_gate_that_could_not_run_is_not_called_a_pass():
    ws = Workspace()
    ws.log("20261130T060000Z_cline-builder-7_iter1_exit127.txt", "npx: command not found\n")
    out = ship._gate_verification(ws.root, "cline-builder-7")
    check("not 'passed'", "passed" not in out, out)
    check("says it could not run, with the exit", "could not run (exit 127, iteration 1)" in out, out)


def test_pr_body_carries_the_section():
    ws = Workspace()
    ws.log("20261130T060000Z_cb-1_iter1_exit0.txt", " Tests  5 passed (5)\n")
    _, body = ship._commit_text(ws.root, {"container": "cb-1", "branch": "agent/build-1",
                                          "base": "main"}, ["a.ts"])
    check("Verification section in the body", "**Verification**" in body
          and "Tests 5 passed (5)" in body, body)


# ---------------------------------------------------------------------------
# Privacy in the safety audits
# ---------------------------------------------------------------------------

def test_design_auditor_has_a_privacy_class_with_both_mechanisms():
    text = open(SAFETY_PROMPT, encoding="utf-8").read()
    check("PRIVACY is a closed class", re.search(r"COMPLEXITY,\s+PRIVACY\. If none apply", text)
          is not None)
    check("PRIVACY is in the finding format",
          "[AUTHZ|INPUT|SECRET|INTEGRITY|RESOURCE|CONCURRENCY|COMPLEXITY|PRIVACY]" in text)
    check("live aggregates defined", "A LIVE AGGREGATE" in text and "once" in text and "closed" in text)
    check("thresholds called out as no defence", "Thresholds" in text)
    check("identity beside anonymous content defined",
          "AN IDENTITY BESIDE CONTENT THE OTHER PARTY MAY NOT LINK TO IT" in text)


def test_build_safety_step_checks_both_privacy_mechanisms():
    src = open(ENTRYPOINT, encoding="utf-8").read()
    safety = src[src.index('SAFETY_MSG="'):src.index('SAFETY_MSG=$(act_mode')]
    check("privacy item present", "1b) PRIVACY" in safety)
    check("live aggregates", "A LIVE AGGREGATE" in safety and "once the set is closed" in safety)
    check("identity beside anonymous content", "AN IDENTITY BESIDE ANONYMOUS CONTENT" in safety)
    check("treated as critical, so it is fixed", "treat each as critical" in safety)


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
