"""
Behaviour tests for the orchestrator's side of a build's question: the
/internal/build/question endpoint and the `!answer` command.

The builder half (entrypoint.sh's watchdog) is tested in
test_unanswerable_prompt.py; this is where the question becomes visible to a
person, and where their answer is handed back.

Run: python3 test_build_question.py
"""
import asyncio
import importlib.util
import json
import os
import sys
import tempfile
from unittest import mock

os.environ.setdefault("LLAMACPP_BINARY", "/bin/true")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "orch", os.path.join(os.path.dirname(os.path.abspath(__file__)), "orchestrator.py"))
orch = importlib.util.module_from_spec(_spec)
sys.modules["orch"] = orch
_spec.loader.exec_module(orch)

FAILURES = []

QUESTION = "[follow-up] FINAL SUMMARY: fixed the journey\n  1. Done\n  2. Run more\nChoose 1-2 or type a custom answer:"


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name} {detail}")
        FAILURES.append(name)


class FakeRequest:
    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body


def post(body):
    resp = asyncio.run(orch.internal_build_question(FakeRequest(body)))
    return resp.status_code


def events(workspace):
    path = os.path.join(workspace, ".cline_context", orch.ship.EVENTS_NAME)
    if not os.path.exists(path):
        return []
    return [json.loads(line)["text"] for line in open(path)]


def workspace():
    root = tempfile.mkdtemp()
    os.makedirs(os.path.join(root, ".cline_context"))
    return root


def test_a_question_is_shown_in_the_conversation():
    ws = workspace()
    with mock.patch.dict(orch._build_workspaces, {"cline-builder-1": ws}):
        status = post({"container": "cline-builder-1", "question": QUESTION, "wait_secs": 900})
    check("accepted", status == 200, status)
    shown = events(ws)
    check("one event recorded", len(shown) == 1, shown)
    text = shown[0] if shown else ""
    check("says how to answer and how long there is", "`!answer" in text and "within 15 min" in text, text)
    check("every line of the question is there, quoted", all(f"> {ln}" in text for ln in QUESTION.splitlines()), text)


def test_an_unknown_container_is_refused_so_the_build_does_not_wait():
    check("404", post({"container": "nobody", "question": QUESTION}) == 404)


def test_a_long_question_is_not_cut_at_the_progress_line_limit():
    ws = workspace()
    long_q = "x" * 1200
    with mock.patch.dict(orch._build_workspaces, {"c": ws}):
        post({"container": "c", "question": long_q})
    check("kept whole", long_q in events(ws)[0])


def test_in_a_jira_run_the_question_is_commented_on_the_subtask():
    ws = workspace()
    jira = mock.Mock()
    run = mock.Mock(engine=mock.Mock(workspace=ws), state={"current": "ABC-12"}, jira=jira)
    with mock.patch.dict(orch._build_workspaces, {"c": ws}), \
            mock.patch.object(orch, "_jira_run", run), \
            mock.patch.object(orch, "_jira_running", return_value=True):
        post({"container": "c", "question": QUESTION, "wait_secs": 900})
    check("commented once", jira.comment.call_count == 1, jira.comment.call_args_list)
    if jira.comment.call_args:
        key, text = jira.comment.call_args[0]
        check("on the subtask being built", key == "ABC-12", key)
        check("with the question and how to answer", QUESTION in text and "!answer" in text, text)


def test_a_jira_run_on_another_workspace_is_not_commented():
    ws, other = workspace(), workspace()
    jira = mock.Mock()
    run = mock.Mock(engine=mock.Mock(workspace=other), state={"current": "ABC-1"}, jira=jira)
    with mock.patch.dict(orch._build_workspaces, {"c": ws}), \
            mock.patch.object(orch, "_jira_run", run), \
            mock.patch.object(orch, "_jira_running", return_value=True):
        post({"container": "c", "question": QUESTION})
    check("no comment", jira.comment.call_count == 0)


def test_answer_with_nobody_waiting_says_so():
    ws = workspace()
    msg = orch._answer_build_question(ws, "2")
    check("explains", "No build is waiting" in msg, msg)
    check("writes nothing", not os.path.exists(os.path.join(ws, orch.BUILD_ANSWER_FILE)))


def test_answer_reaches_a_waiting_build():
    ws = workspace()
    open(os.path.join(ws, orch.BUILD_QUESTION_FILE), "w").write(QUESTION)
    msg = orch._answer_build_question(ws, "  use   option 2\n")
    path = os.path.join(ws, orch.BUILD_ANSWER_FILE)
    check("confirmed", "Sent to the build" in msg, msg)
    check("written as one line, whitespace collapsed",
          os.path.exists(path) and open(path).read() == "use option 2")


def test_an_empty_answer_is_refused():
    ws = workspace()
    open(os.path.join(ws, orch.BUILD_QUESTION_FILE), "w").write(QUESTION)
    msg = orch._answer_build_question(ws, "   ")
    check("refused", "Nothing to send" in msg, msg)


def test_the_files_match_the_builders():
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "cline-builder", "entrypoint.sh"), encoding="utf-8").read()
    check("question file", f"QUESTION_FILE=/workspace/{orch.BUILD_QUESTION_FILE}" in src)
    check("answer file", f"ANSWER_FILE=/workspace/{orch.BUILD_ANSWER_FILE}" in src)
    check("endpoint", "/internal/build/question" in src)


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
