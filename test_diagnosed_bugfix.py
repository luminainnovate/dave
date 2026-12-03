"""
Behaviour tests for the diagnosed-bug fast path, end to end on disk.

The failure these exist for: a bug ticket filed from a code review already said
what was wrong, what to change and how to check it. The bugfix pass diagnosed
it again from scratch, on a local model with a 95k-token prompt, and spent all
three attempts failing to write a reproduction test, because it could not see
how the repo's tests set up their app and data.

test_jira_runner.py covers the runner's choice. This checks that the document
the runner writes lands where the build resumes from, leaves nothing from the
previous subtask behind, and is accepted by distill.py as a reviewed design.

Run: ./orchestrator-env/bin/python3 test_diagnosed_bugfix.py
"""
import asyncio
import importlib.util
import os
import sys
import tempfile
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("LLAMACPP_BINARY", "/bin/true")
sys.path.insert(0, HERE)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


orch = _load("orch", os.path.join(HERE, "orchestrator.py"))
import jira_runner  # noqa: E402  (the one orchestrator imported)

FAILURES = []

TICKET = {
    "key": "ABC-7", "summary": "Interview reviews are rejected", "status": "To Do",
    "labels": ["bug"], "type": "Subtask",
    "description": ("## Problem\n\nInterview reviews get a 400.\n\n## Fix\n\n"
                    "1. Require `recommendScore` for employee reviews only.\n\n"
                    "## Acceptance criteria\n\n- An interview review gets 201.\n"),
}


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name} {detail}")
        FAILURES.append(name)


def install(project):
    engine = orch._OrchestratorEngine(project)
    with mock.patch.object(orch, "_get_bound_project_dir", return_value=project):
        asyncio.run(engine.use_design([], "bugfix", jira_runner.diagnosed_document(TICKET)))
    return os.path.join(project, ".cline_context")


def test_the_document_replaces_everything_the_last_subtask_left():
    project = tempfile.mkdtemp()
    ctx = os.path.join(project, ".cline_context")
    os.makedirs(ctx)
    for name, text in (("distill_bugfix.md", "# old diagnosis"),
                       ("distill_architect.md", "# old architecture"),
                       ("distill_engineer.md", "# old engineer plan"),
                       ("distill_safety.md", "# old safety review"),
                       ("distill_bugfix.md.keep", "kept by hand")):
        open(os.path.join(ctx, name), "w").write(text)
    install(project)
    doc = open(os.path.join(ctx, "distill_bugfix.md")).read()
    check("the ticket is the bugfix design", "Diagnosis supplied by the ticket: ABC-7" in doc, doc)
    check("no other pass's result survives for the build to reuse",
          sorted(n for n in os.listdir(ctx) if n.startswith("distill_") and n.endswith(".md"))
          == ["distill_bugfix.md"], os.listdir(ctx))
    check("the earlier designs were archived, not destroyed",
          len(os.listdir(os.path.join(ctx, orch.DESIGN_ARCHIVE_DIR))) == 2)
    check("a hand-kept file is left alone", os.path.exists(os.path.join(ctx, "distill_bugfix.md.keep")))
    check("the build resumes the bugfix pass",
          open(os.path.join(ctx, ".design_pass")).read().strip() == "bugfix")


def test_distill_reuses_it_as_a_reviewed_design():
    project = tempfile.mkdtemp()
    ctx = install(project)
    os.environ["DISTILL_INTERMEDIATE_DIR"] = ctx
    try:
        distill = _load("distill_under_test", os.path.join(HERE, "cline-builder", "distill.py"))
    finally:
        del os.environ["DISTILL_INTERMEDIATE_DIR"]
    saved = distill.load_saved_pass("bugfix")
    check("accepted, not re-run", bool(saved))
    check("its header is stripped like any pass's",
          bool(saved) and not saved.startswith("# Distillation Intermediate"), (saved or "")[:80])
    check("the build instructions reach the later passes", "RED FIRST" in (saved or ""))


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
