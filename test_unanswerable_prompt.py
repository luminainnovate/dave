"""
Behaviour tests for the builder's watchdog on Cline's interactive questions.

The failure these exist for: a fix round finished its work, then ended its turn
with Cline's ask_question tool instead of attempt_completion. Cline printed
"Choose 1-3 or type a custom answer:" and waited on a terminal nobody is at;
the build sat idle for 40 minutes until it was ended by hand.

`run_cline_phase` and its helpers are extracted from entrypoint.sh and run for
real, under `script` with a stdin that stays open (as `docker compose run -d`
gives the builder), against stand-in commands for Cline.

Run: python3 test_unanswerable_prompt.py
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRYPOINT = os.path.join(HERE, "cline-builder", "entrypoint.sh")
STARTUP = os.path.join(HERE, "cline-builder", "prompts", "cline_startup.md")

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name} {detail}")
        FAILURES.append(name)


def functions():
    src = open(ENTRYPOINT, encoding="utf-8").read()
    m = re.search(r"^PROMPT_STALL_SECS=.*?(?=^# Bring the build model up)", src, re.S | re.M)
    return m.group(0)


def run_phase(fake_body, stall_secs=3, wall=60, setup="", answer_after=None):
    """Run run_cline_phase on a fake Cline; return (rc, seconds, issues, leftovers, log).

    `setup` runs after the extracted functions (to stand in for the orchestrator);
    `answer_after` writes "2" as the answer that many seconds after the question
    is posted, as `!answer 2` would."""
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, ".cline_context"))
        fake = os.path.join(root, "fake-cline")
        with open(fake, "w") as f:
            f.write("#!/bin/bash\n" + fake_body)
        os.chmod(fake, 0o755)
        log = os.path.join(root, "phase_log.txt")
        fns = functions().replace("/workspace", root)
        script = f"""
set -euo pipefail
PROMPT_STALL_SECS={stall_secs}
{fns}
{setup}
ANSWER_AFTER={answer_after if answer_after is not None else ''}
if [ -n "$ANSWER_AFTER" ]; then
    ( for i in $(seq 1 60); do [ -f "$QUESTION_FILE" ] && {{ sleep "$ANSWER_AFTER"; printf 2 > "$ANSWER_FILE"; break; }}; sleep 1; done ) &
fi
set +e
SECONDS=0
run_cline_phase '{fake}' '{log}'
echo "RC=$? T=$SECONDS"
sleep 1; echo "LEFT=$(pgrep -fxc 'sleep 3017|/bin/bash {fake}' || true)"
"""
        # stdin is a pipe held open for the whole run, as compose provides.
        # (Process substitution, not a pipe, so the run does not wait out the sleep.)
        r = subprocess.run(f"bash -c {sh_quote(script)} < <(sleep {wall} 2>/dev/null)", shell=True,
                           executable="/bin/bash", capture_output=True, text=True,
                           timeout=wall + 30)
        issues_path = os.path.join(root, ".cline_context", ".build_issues.md")
        issues = open(issues_path).read() if os.path.exists(issues_path) else ""
        text = open(log, errors="replace").read() if os.path.exists(log) else ""
    m = re.search(r"RC=(\d+) T=(\d+)", r.stdout)
    left = re.search(r"LEFT=(\d+)", r.stdout)
    return ((int(m.group(1)), int(m.group(2))) if m else (None, None)) + \
        (issues, int(left.group(1)) if left else None, text + r.stdout + r.stderr)


def sh_quote(s):
    return "'" + s.replace("'", "'\\''") + "'"


STUCK = (
    'echo "working"; sleep 1\n'
    'echo -e "\\e[2m[follow-up]\\e[0m FINAL SUMMARY: fixed the journey"\n'
    'echo "  1. Done"; echo "  2. Run more"\n'
    'printf "Choose 1-2 or type a custom answer: "\n'
    'read -r answer; echo "answered: $answer"; sleep 3017\n'
)


def test_a_question_nobody_answers_ends_the_phase():
    rc, secs, issues, left, out = run_phase(STUCK, stall_secs=3)
    check("the phase ended", rc is not None, out)
    check("soon after the stall window, not at the wall", secs is not None and secs < 20, f"{secs}s")
    check("nothing answered it", "answered:" not in out, out)
    check("no Cline process left behind", left == 0, f"left={left}")
    check("the question is recorded for the next phase",
          "## Unanswered question" in issues and "FINAL SUMMARY: fixed the journey" in issues, issues)
    check("recorded without terminal escapes", "\x1b" not in issues, repr(issues))


ORCHESTRATOR_UP = 'post_question() { printf "%s" "$1" > "$(dirname "$QUESTION_FILE")/posted"; }\n' \
                  'report_event() { echo "event $1" >> "$(dirname "$QUESTION_FILE")/events"; }\n'


def test_an_answer_is_typed_into_the_prompt_and_the_phase_carries_on():
    rc, secs, issues, left, out = run_phase(
        STUCK.replace("sleep 3017", "exit 0"), stall_secs=3, setup=ORCHESTRATOR_UP, answer_after=1)
    check("the agent received the answer", "answered: 2" in out, out)
    check("the phase finished on its own", rc == 0, out)
    check("nothing recorded as unanswered", "Unanswered" not in issues, issues)


def test_no_answer_in_time_ends_the_phase():
    rc, secs, issues, left, out = run_phase(
        STUCK, stall_secs=3, setup=ORCHESTRATOR_UP + "ANSWER_WAIT_SECS=5\n")
    check("ended after the wait", rc is not None and secs < 30, f"{secs}s {out}")
    check("waited for an answer first", "Waiting up to" in out, out)
    check("recorded as unanswered", "## Unanswered question" in issues, issues)
    check("no Cline process left behind", left == 0, f"left={left}")


def test_without_an_orchestrator_it_does_not_wait():
    rc, secs, issues, left, out = run_phase(STUCK, stall_secs=3)
    check("no wait announced", "Waiting up to" not in out, out)


def test_a_phase_that_finishes_keeps_its_exit_status_and_log():
    rc, secs, issues, left, out = run_phase('for i in 1 2 3; do echo "step $i"; sleep 1; done; exit 7\n')
    check("exit status passed through", rc == 7, out)
    check("no issue recorded", issues == "", issues)
    check("the log has the output", "step 3" in out, out)


def test_slow_output_without_a_prompt_is_left_alone():
    rc, secs, issues, left, out = run_phase('echo "thinking"; sleep 8; echo "done"; exit 0\n', stall_secs=3)
    check("ran to the end", rc == 0 and "done" in out, out)
    check("not treated as a question", issues == "", issues)


def test_every_phase_runs_through_the_watchdog():
    src = open(ENTRYPOINT, encoding="utf-8").read()
    check("four Cline phases use run_cline_phase", src.count("run_cline_phase 'cline -v") == 4)
    check("no phase calls script directly", "script -q -e -c 'cline" not in src)
    check("script reads a FIFO the watchdog can type into, and flushes its log",
          'script -q -e -f -c "$1" "$2" < "$fifo" &' in src)


def test_the_policy_says_no_one_will_answer():
    s = open(STARTUP, encoding="utf-8").read()
    check("policy tells agents not to ask", "Do not use 'ask_question'" in s)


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
