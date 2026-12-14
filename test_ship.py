"""
Behaviour tests for `!ship` - the offer, the gate and the squash-merge.

Runs against real throwaway git repositories, with a real bare remote. Only
`gh` is faked, by putting a script that records its argv first on PATH: it is
the one thing here that would otherwise reach GitHub. Everything else - the
staging pathspec, the branch checks, the marker file - is the real code.
"""
import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "ship", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ship.py"))
ship = importlib.util.module_from_spec(_spec)
sys.modules["ship"] = ship
_spec.loader.exec_module(ship)

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name} {detail}")
        FAILURES.append(name)


def git(root, *args):
    return subprocess.run(["git", "-C", root, *args],
                          capture_output=True, text=True)


class Workspace:
    """A conversation workspace: a git repo with a `.cline_context`."""

    def __init__(self, with_remote=True, gitignore=None):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.ctx = os.path.join(self.root, ".cline_context")
        os.makedirs(self.ctx)

        git(self.root, "init", "-q", "-b", "main")
        git(self.root, "config", "user.email", "test@local")
        git(self.root, "config", "user.name", "Test")
        self.write("README.md", "start\n")
        git(self.root, "add", "README.md")
        if gitignore:
            self.write(".gitignore", gitignore)
            git(self.root, "add", ".gitignore")
        git(self.root, "commit", "-q", "-m", "initial")

        if with_remote:
            self.origin = tempfile.TemporaryDirectory()
            subprocess.run(["git", "init", "-q", "--bare", self.origin.name],
                           capture_output=True)
            git(self.root, "remote", "add", "origin", self.origin.name)
            git(self.root, "push", "-q", "-u", "origin", "main")

    def write(self, rel, content):
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(content)

    def build(self, files=None, doc="# Add the widget cache\n\nbody"):
        """Reproduce what the container leaves behind: a branch and a dirty tree."""
        self.write(os.path.join(".cline_context", "distill_architect.md"), doc)
        self.write(os.path.join(".cline_context", ".design_pass"), "architect")
        self.write(os.path.join(".cline_context", "conversation.json"), '[{"secret": 1}]')
        git(self.root, "checkout", "-q", "-b", "agent/build-1700000000")
        default = {"widget.py": "cache = {}\n"}
        for rel, content in (default if files is None else files).items():
            self.write(rel, content)

    def branch(self):
        return git(self.root, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()

    def head(self, ref="HEAD"):
        return git(self.root, "rev-parse", ref).stdout.strip()


class FakeGh:
    """
    `gh` on PATH, recording every call. Restores PATH on exit.

    Responses are scripted per argv prefix ("pr view", "run view 9 --json")
    with `script`; the longest scripted prefix wins. They can be changed
    between calls: the first queued response is used and dropped, and the last
    one repeats. Unscripted calls get the old canned answers.
    """

    def __init__(self, merge_fails=False):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = os.path.join(self.tmp.name, "calls.log")
        self.argv_log = os.path.join(self.tmp.name, "argv.jsonl")
        self.responses = os.path.join(self.tmp.name, "responses.json")
        script = os.path.join(self.tmp.name, "gh")
        with open(script, "w") as f:
            f.write(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "d = os.path.dirname(os.path.abspath(__file__))\n"
                "args = sys.argv[1:]\n"
                "open(os.path.join(d, 'calls.log'), 'a').write(' '.join(args) + '\\n')\n"
                "open(os.path.join(d, 'argv.jsonl'), 'a').write(json.dumps(args) + '\\n')\n"
                "path = os.path.join(d, 'responses.json')\n"
                "try:\n"
                "    responses = json.load(open(path))\n"
                "except Exception:\n"
                "    responses = {}\n"
                "key = next((' '.join(args[:n]) for n in range(len(args), 1, -1)\n"
                "            if ' '.join(args[:n]) in responses), ' '.join(args[:2]))\n"
                "queue = responses.get(key)\n"
                "if queue:\n"
                "    r = queue[0]\n"
                "    if len(queue) > 1:\n"
                "        queue.pop(0)\n"
                "        json.dump(responses, open(path, 'w'))\n"
                "    sys.stdout.write(r.get('out', ''))\n"
                "    sys.stderr.write(r.get('err', ''))\n"
                "    sys.exit(r.get('code', 0))\n"
                "key = ' '.join(args[:2])\n"
                "if key == 'pr create':\n"
                "    print('https://github.test/pull/1')\n"
                "elif key == 'pr merge':\n"
                + ("    sys.stderr.write('protected branch\\n'); sys.exit(1)\n" if merge_fails
                   else "    print('merged')\n") +
                "elif key == 'pr view':\n"
                "    print('https://github.test/pull/1')\n"
            )
        os.chmod(script, os.stat(script).st_mode | stat.S_IEXEC)
        self._path = os.environ["PATH"]
        os.environ["PATH"] = self.tmp.name + os.pathsep + self._path

    def script(self, key, *responses):
        """Queue responses for a subcommand: dicts with out/err/code, or JSON-able data."""
        try:
            with open(self.responses) as f:
                current = json.load(f)
        except Exception:
            current = {}
        current[key] = [r if isinstance(r, dict) and {"out", "err", "code"} & set(r)
                        else {"out": json.dumps(r)} for r in responses]
        with open(self.responses, "w") as f:
            json.dump(current, f)

    def calls(self):
        if not os.path.exists(self.log):
            return []
        with open(self.log) as f:
            return [ln.strip() for ln in f if ln.strip()]

    def argvs(self):
        if not os.path.exists(self.argv_log):
            return []
        with open(self.argv_log) as f:
            return [json.loads(ln) for ln in f if ln.strip()]

    def merges(self):
        return [a for a in self.argvs() if a[:2] == ["pr", "merge"]]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        os.environ["PATH"] = self._path


# =============================================================================


def test_the_base_branch_is_read_before_the_container_moves_off_it():
    w = Workspace()
    check("the user's branch is the base", ship.base_branch(w.root) == "main")
    w.build()
    check("and asking from the agent branch does not answer with itself",
          ship.base_branch(w.root) != w.branch(), ship.base_branch(w.root))


def test_a_finished_build_records_a_marker():
    w = Workspace()
    w.build()
    branch = ship.record_build_complete(w.root, container="c1", base="main")
    check("the branch is recorded", branch == w.branch(), branch)
    marker = ship.read_marker(w.root)
    check("with its base", marker["base"] == "main", marker)
    check("and it is not yet announced", marker["announced"] is False)


def test_a_build_that_never_left_the_users_branch_records_nothing():
    w = Workspace()
    w.write("widget.py", "x = 1\n")
    check("no marker", ship.record_build_complete(w.root, base="main") is None)
    check("and none on disk", ship.read_marker(w.root) is None)


def test_a_build_that_stopped_before_building_records_nothing():
    """A design pass blocked on a blocker leaves the branch's old files behind."""
    w = Workspace()
    w.build()
    os.makedirs(os.path.join(w.root, ".cline_context"), exist_ok=True)
    with open(os.path.join(w.root, ".cline_context", ".build_stopped"), "w") as f:
        f.write("c1\n")
    check("no marker for the container that stopped",
          ship.record_build_complete(w.root, container="c1", base="main") is None)
    check("a later container is not affected",
          ship.record_build_complete(w.root, container="c2", base="main") is not None)


def test_a_build_moved_off_its_branch_mid_build_is_reported():
    """KAN-327, 2026-12-04: `git checkout main && git pull` ran in the bound
    checkout while a build ran. Its verified edits rode along onto `main`, and
    Jira was told the build "changed nothing"."""
    w = Workspace()
    w.build()
    git(w.root, "checkout", "-q", "main")  # someone else, mid-build
    check("still no marker", ship.record_build_complete(w.root, container="c1", base="main") is None)
    reason = ship.lost_branch(w.root, "c1")
    check("the reason says the branch was switched", "switched" in reason, reason)
    check("and names the stranded file", "widget.py" in reason, reason)
    check("and that nothing was shipped", "nothing was shipped" in reason, reason)
    check("a plain checkout is told to bind a worktree", "bind_worktree.sh" in reason, reason)
    check("another container is not blamed", ship.lost_branch(w.root, "c2") == "")


def test_a_build_ending_clean_off_its_branch_is_not_reported():
    w = Workspace()
    w.build(files={})
    git(w.root, "checkout", "-q", "main")
    ship.record_build_complete(w.root, container="c1", base="main")
    check("no lost-branch note", ship.lost_branch(w.root, "c1") == "")


class LinkedWorktree:
    """A `git worktree add --detach` of a Workspace, as bind_worktree.sh makes."""

    def __init__(self, w):
        self.w = w
        self.tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.tmp.name, "wt")
        git(w.root, "worktree", "add", "-q", "--detach", self.root, "origin/main")
        os.makedirs(os.path.join(self.root, ".cline_context"))

    def branch(self):
        return git(self.root, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()


def _advance_origin_main(w, name="later.txt"):
    """Land a commit on origin/main from the developer's own checkout."""
    w.write(name, "later\n")
    git(w.root, "add", name)
    git(w.root, "commit", "-q", "-m", "later")
    git(w.root, "push", "-q", "origin", "main")
    return w.head()


def test_a_linked_worktree_is_recognised():
    w = Workspace()
    wt = LinkedWorktree(w)
    check("the worktree is linked", ship._is_linked_worktree(wt.root))
    check("the developer's checkout is not", not ship._is_linked_worktree(w.root))


def test_a_linked_worktree_returns_to_a_detached_base():
    """`main` is checked out in the developer's checkout, so git refuses it here;
    the worktree waits on a detached origin/main instead, without moving theirs."""
    w = Workspace()
    wt = LinkedWorktree(w)
    git(wt.root, "checkout", "-q", "-b", "agent/build-1700000000")
    tip = _advance_origin_main(w)
    git(w.root, "checkout", "-q", "-b", "someone-elses-work")  # their checkout moves on

    ship._return_to_base(wt.root, "main")
    check("the worktree is detached", wt.branch() == "HEAD", wt.branch())
    check("at origin/main's tip", git(wt.root, "rev-parse", "HEAD").stdout.strip() == tip)
    check("the developer's checkout was not touched", w.branch() == "someone-elses-work", w.branch())
    check("a detached worktree's base is still main", ship.base_branch(wt.root) == "main",
          ship.base_branch(wt.root))


def test_a_checkout_in_the_developers_tree_does_not_move_a_worktree_build():
    """The KAN-327 failure, replayed against a worktree: it no longer happens."""
    w = Workspace()
    wt = LinkedWorktree(w)
    git(wt.root, "checkout", "-q", "-b", "agent/build-1700000000")
    with open(os.path.join(wt.root, "widget.py"), "w") as f:
        f.write("cache = {}\n")
    _advance_origin_main(w)
    git(w.root, "checkout", "-q", "main")
    git(w.root, "pull", "-q", "--ff-only", "origin", "main")  # mid-build, in their tree

    branch = ship.record_build_complete(wt.root, container="c1", base="main")
    check("the build is still on its own branch", branch == "agent/build-1700000000", branch)
    check("and ready to ship", (ship.read_marker(wt.root) or {}).get("state") == ship.STATE_READY)
    check("no lost-branch note", ship.lost_branch(wt.root, "c1") == "")


def test_a_linked_worktree_ci_fix_on_base_does_not_need_main_checked_out():
    w = Workspace()
    wt = LinkedWorktree(w)
    tip = _advance_origin_main(w)
    ship._checkout_base(wt.root, "main", check=True)  # raises if git refused
    check("detached at the new base", git(wt.root, "rev-parse", "HEAD").stdout.strip() == tip)


def test_a_build_that_changed_nothing_records_nothing():
    w = Workspace()
    w.build(files={})
    check("no marker for an empty build",
          ship.record_build_complete(w.root, base="main") is None)


def test_an_unstaged_edit_listed_first_keeps_its_whole_path():
    """`git status --porcelain` starts " M path"; stripping that ate a letter."""
    w = Workspace()
    w.write("README.md", "changed\n")
    paths = ship._status_paths(w.root)
    check("the path is intact", "README.md" in paths, paths)


def test_the_offer_is_made_once_and_survives_a_restart():
    w = Workspace()
    w.build()
    ship.record_build_complete(w.root, base="main")

    first = ship.pending_offer(w.root)
    check("the offer names the branch", first and "agent/build-1700000000" in first, first)
    check("and names the file", "widget.py" in first, first)
    check("and does not claim to have merged anything", "!ship confirm" in first)
    check("a second turn does not repeat it", ship.pending_offer(w.root) is None)

    # The marker is a file, not memory: a fresh process still finds the build.
    check("the build is still shippable after a restart",
          ship.read_marker(w.root)["branch"] == "agent/build-1700000000")


def test_ship_refuses_off_a_build_branch_and_says_which_branch():
    w = Workspace()
    w.build()
    ship.record_build_complete(w.root, base="main")
    git(w.root, "checkout", "-q", "main")
    out = ship.propose(w.root)
    check("it refuses", "Not on a build branch" in out, out)
    check("and names the branch it found", "`main`" in out, out)


def test_ship_refuses_a_clean_tree():
    w = Workspace()
    w.build()
    ship.record_build_complete(w.root, base="main")
    os.remove(os.path.join(w.root, "widget.py"))
    out = ship.propose(w.root)
    check("nothing to ship", "Nothing to ship" in out, out)


def test_ship_refuses_without_an_origin():
    w = Workspace(with_remote=False)
    w.build()
    ship.record_build_complete(w.root, base="main")
    out = ship.propose(w.root)
    check("it names the missing remote", "No `origin` remote" in out, out)
    check("and says the work is safe", "safe on" in out, out)


def test_ship_refuses_a_build_branch_with_no_finished_build():
    w = Workspace()
    w.build()
    out = ship.propose(w.root)
    check("it refuses without a marker", "No finished build recorded" in out, out)


def test_the_proposal_changes_nothing():
    w = Workspace()
    w.build()
    ship.record_build_complete(w.root, base="main")
    before = git(w.root, "rev-parse", "HEAD").stdout
    out = ship.propose(w.root, "Cache the widgets")
    check("it describes the squash", "Squash-merge" in out, out)
    check("it uses the given title", "Cache the widgets" in out, out)
    check("HEAD did not move", git(w.root, "rev-parse", "HEAD").stdout == before)
    check("and nothing was staged",
          git(w.root, "diff", "--cached", "--name-only").stdout.strip() == "")


def test_the_title_comes_from_the_design_document():
    w = Workspace()
    w.build()
    ship.record_build_complete(w.root, base="main")
    out = ship.propose(w.root)
    check("the design heading is the title", "Add the widget cache" in out, out)


def test_confirm_commits_pushes_and_opens_a_pr_without_merging():
    w = Workspace()
    w.build()
    ship.record_build_complete(w.root, base="main")
    with FakeGh() as gh:
        out = ship.confirm(w.root)
    calls = gh.calls()

    check("it reports the PR waiting on CI", "waiting for CI before merging" in out, out)
    check("a PR was opened", any(c.startswith("pr create") for c in calls), calls)
    check("and NOT merged before CI ran", not gh.merges(), calls)
    check("the branch reached origin",
          "agent/build-1700000000" in git(w.root, "ls-remote", "origin").stdout)

    committed = git(w.root, "show", "--name-only", "--format=", "agent/build-1700000000").stdout
    check("the build's file is in the commit", "widget.py" in committed, committed)
    check("the conversation transcript is not", "conversation.json" not in committed, committed)
    check("nor the design document", "distill_architect.md" not in committed, committed)
    marker = ship.read_marker(w.root)
    check("the marker now waits on checks",
          marker and marker["state"] == ship.STATE_AWAITING_CHECKS, marker)
    check("for the exact commit pushed",
          marker and marker["head_sha"] == w.head("agent/build-1700000000"), marker)
    check("and the workspace stays on the branch", w.branch() == "agent/build-1700000000", w.branch())


def test_confirm_works_when_gitignore_already_covers_the_scratch_dirs():
    """
    The shape that broke it in the field.

    `git add -A -- . \':(exclude).cline_context\'` refuses outright once
    .gitignore names that directory: git will not take a pathspec that points
    at an ignored path. Staging the listed files never names one.
    """
    w = Workspace(gitignore=".cline_context\n.cline_logs\nnode_modules/\n")
    w.build()
    w.write("node_modules/junk.js", "ignored\n")
    ship.record_build_complete(w.root, base="main")

    out = ship.propose(w.root)
    check("the proposal does not offer the ignored build output",
          "node_modules" not in out, out)

    with FakeGh():
        out = ship.confirm(w.root)
    check("the push is not refused", "Could not push" not in out, out)
    check("it opens the PR", "waiting for CI before merging" in out, out)

    committed = git(w.root, "show", "--name-only", "--format=", "agent/build-1700000000").stdout
    check("the build's file is committed", "widget.py" in committed, committed)
    check("the ignored directory is not", "node_modules" not in committed, committed)
    check("nor the scratch directory", ".cline_context" not in committed, committed)


def test_confirm_skips_an_ignored_path_the_branch_already_touched():
    """
    `git add` is fatal on an ignored pathspec, e.g. a committed-then-untracked
    `.claude/settings.local.json` under a global ignore.
    """
    w = Workspace(gitignore=".claude/settings.local.json\n")
    w.build()
    w.write(".claude/settings.local.json", "{}\n")
    git(w.root, "add", "-f", ".claude/settings.local.json", "widget.py")
    git(w.root, "commit", "-q", "-m", "agent commit")
    git(w.root, "rm", "-q", "--cached", ".claude/settings.local.json")
    ship.record_build_complete(w.root, base="main")

    with FakeGh():
        out = ship.confirm(w.root)
    check("the push is not refused", "Could not push" not in out, out)
    check("it opens the PR", "waiting for CI before merging" in out, out)


def test_paths_with_spaces_and_renames_survive_staging():
    w = Workspace()
    w.write("old name.py", "x = 1\n")
    git(w.root, "add", "old name.py")
    git(w.root, "commit", "-q", "-m", "add a spaced path")
    git(w.root, "push", "-q", "origin", "main")

    w.build(files={"a file with spaces.py": "y = 2\n"})
    git(w.root, "mv", "old name.py", "new name.py")

    ship.record_build_complete(w.root, base="main")
    with FakeGh():
        out = ship.confirm(w.root)
    check("it opens the PR", "waiting for CI before merging" in out, out)

    committed = git(w.root, "show", "--name-only", "--format=", "agent/build-1700000000").stdout
    check("the spaced new file is committed", "a file with spaces.py" in committed, committed)
    check("the rename's new half is committed", "new name.py" in committed, committed)
    tree = git(w.root, "ls-tree", "-r", "--name-only", "agent/build-1700000000").stdout
    check("and the old half is gone from the tree", "old name.py" not in tree, tree)


def test_confirm_ships_work_the_agent_already_committed():
    w = Workspace()
    w.build()
    git(w.root, "add", "widget.py")
    git(w.root, "commit", "-q", "-m", "agent commit")
    check("a committed branch is still recorded",
          ship.record_build_complete(w.root, base="main") == "agent/build-1700000000")
    with FakeGh() as gh:
        out = ship.confirm(w.root)
    check("it ships without a second commit", "waiting for CI before merging" in out, out)
    check("the PR was opened", any(c.startswith("pr create") for c in gh.calls()))


# =============================================================================
# CI GATE
# =============================================================================

import time  # noqa: E402

RUFF_LOG = "\n".join(
    f"test-proxy\tLint with Ruff\t2026-10-28T10:00:0{i}.0000000Z {line}"
    for i, line in enumerate([
        "##[group]Run \x1b[36;1mruff check .\x1b[0m",
        "ruff check .",
        "shell: /usr/bin/bash -e {0}",
        "##[endgroup]",
        "widget.py:1:1: F401 `os` imported but unused",
        "Found 1 error.",
        "##[error]Process completed with exit code 1.",
    ])
) + "\n"

JOB_URL = "https://github.test/o/r/actions/runs/111/job/222"


def pr_view(head, checks=(), state="OPEN", mergeable="MERGEABLE", merge_oid=""):
    return {"number": 1, "url": "https://github.test/pull/1", "state": state,
            "mergeable": mergeable, "headRefOid": head,
            "statusCheckRollup": list(checks),
            "mergeCommit": {"oid": merge_oid} if merge_oid else None}


def check_run(conclusion="SUCCESS", status="COMPLETED", name="test-proxy"):
    return {"__typename": "CheckRun", "name": name, "workflowName": "CI",
            "status": status, "conclusion": conclusion if status == "COMPLETED" else "",
            "detailsUrl": JOB_URL}


def age(w, secs):
    """Pretend the current checkpoint started `secs` ago."""
    marker = ship.read_marker(w.root)
    marker["since"] = time.time() - secs
    ship._save_marker(w.root, marker)


def shipped(gh, design=True):
    """A workspace whose PR is open and waiting on CI."""
    w = Workspace()
    w.build()
    if not design:
        os.remove(os.path.join(w.ctx, "distill_architect.md"))
    ship.record_build_complete(w.root, base="main")
    ship.confirm(w.root)
    return w


def failed_on_pr(gh):
    w = shipped(gh)
    head = w.head()
    gh.script("pr view", pr_view(head, [check_run("FAILURE")]))
    gh.script("run view", {"out": RUFF_LOG, "err": "", "code": 0})
    ship.advance(w.root)
    return w, head


def test_pending_checks_do_not_merge():
    with FakeGh() as gh:
        w = shipped(gh)
        gh.script("pr view", pr_view(w.head(), [check_run(status="IN_PROGRESS")]))
        state = ship.advance(w.root)
    check("still waiting", state == ship.STATE_AWAITING_CHECKS, state)
    check("nothing merged", not gh.merges(), gh.calls())


def test_green_checks_merge_exactly_the_commit_they_tested():
    with FakeGh() as gh:
        w = shipped(gh)
        head = w.head()
        gh.script("pr view", pr_view(head, [check_run()]), pr_view(head, merge_oid="m" * 40))
        state = ship.advance(w.root)
    merges = gh.merges()
    check("it merged once", len(merges) == 1, merges)
    check("as a squash", merges and "--squash" in merges[0], merges)
    check("pinned to the tested head",
          merges and merges[0][merges[0].index("--match-head-commit") + 1] == head, merges)
    check("and now waits on main", state == ship.STATE_AWAITING_BASE, state)
    check("with the squash commit recorded",
          ship.read_marker(w.root)["merge_sha"] == "m" * 40)
    check("on main", w.branch() == "main", w.branch())


def test_green_main_after_merge_is_integrated_and_announced_once():
    with FakeGh() as gh:
        w = shipped(gh)
        head = w.head()
        gh.script("pr view", pr_view(head, [check_run()]), pr_view(head, merge_oid="m" * 40))
        ship.advance(w.root)
        gh.script("run list", [{"databaseId": 9, "status": "completed", "conclusion": "success",
                                "workflowName": "CI", "name": "CI", "url": "u"}])
        state = ship.advance(w.root)
        run_lists = [a for a in gh.argvs() if a[:2] == ["run", "list"]]
    check("integrated", state == ship.STATE_INTEGRATED, state)
    check("it asked about the squash commit", run_lists and "m" * 40 in run_lists[0], run_lists)
    offer = ship.pending_offer(w.root)
    check("the user is told", offer and "Integrated into `main`" in offer, offer)
    check("once", ship.pending_offer(w.root) is None)
    check("and the marker is spent", ship.read_marker(w.root) is None)


def test_a_failed_check_writes_the_root_causes_and_keeps_the_pr_open():
    with FakeGh() as gh:
        w, head = failed_on_pr(gh)
        merges = gh.merges()
    marker = ship.read_marker(w.root)
    check("not merged", not merges, merges)
    check("waiting for approval", marker["state"] == ship.STATE_CI_FAILED, marker["state"])
    with open(ship.ci_failure_path(w.root)) as f:
        doc = f.read()
    check("the doc is unresolved", "**Status:** UNRESOLVED" in doc, doc)
    check("it names the failing step", "Lint with Ruff" in doc, doc)
    check("and the command it ran", "ruff check ." in doc, doc)
    check("with the runner's colour codes stripped", "\x1b" not in doc and "[36;1m" not in doc, doc)
    check("and the error line", "F401" in doc, doc)
    check("and scopes the fix to the approved design", "ship_design.md" in doc, doc)
    notice = ship.pending_offer(w.root)
    check("chat shows the cause", notice and "F401" in notice, notice)
    check("and offers !approve", notice and "`!approve`" in notice, notice)
    check("with no fenced block mover could turn into a file",
          notice and "```" not in notice, notice)


def test_the_approved_design_is_frozen_where_a_fix_build_cannot_delete_it():
    with FakeGh() as gh:
        w = shipped(gh)
    frozen = os.path.join(w.ctx, ship.SHIP_DESIGN_NAME)
    check("a copy exists", os.path.exists(frozen))
    import fnmatch
    check("outside the container's distill_*.md glob",
          not fnmatch.fnmatch(ship.SHIP_DESIGN_NAME, "distill_*.md"))


def test_approve_turns_the_failure_into_a_scoped_fix_build():
    with FakeGh() as gh:
        w, head = failed_on_pr(gh)
        w.write(".build_complete", "VERIFIED\nSAFE\n")  # the original build's
        instruction, env, refusal = ship.ci_fix_request(w.root)
    check("no refusal", refusal is None, refusal)
    check("it is a build trigger", instruction.startswith("!build "), instruction[:80])
    check("carrying the cause", "F401" in instruction, instruction)
    check("and the approved design as scope",
          "APPROVED DESIGN:" in instruction and "Add the widget cache" in instruction, instruction)
    check("the container stays on the PR branch",
          env == {"BUILD_BRANCH": "agent/build-1700000000"}, env)
    check("the marker is fixing", ship.read_marker(w.root)["state"] == ship.STATE_FIXING)
    check("a stale completion cannot vouch for the fix",
          not os.path.exists(os.path.join(w.root, ".build_complete")))


def test_lint_errors_keep_the_file_they_belong_to():
    """ESLint prints the path once, above bare `line:col` problems."""
    log = "\n".join(f"unit\tRun npm run lint\t2026-10-29T12:30:0{i}.0Z {line}" for i, line in enumerate([
        "##[group]Run npm run lint",
        "npm run lint",
        "##[endgroup]",
        "/home/runner/work/veriform-ui/veriform-ui/src/routes/employer-verify.$token.tsx",
        "##[error]  232:22  error  Replace this  prettier/prettier",
        "",
        "/home/runner/work/veriform-ui/veriform-ui/src/services/org.service.ts",
        "##[error]  609:30  error  Replace that  prettier/prettier",
        "\u2716 674 problems (665 errors, 9 warnings)",
    ])) + "\n"
    step = ship._steps_from_log(log)[0]
    check("the first error names its file",
          step["errors"][0].startswith("src/routes/employer-verify.$token.tsx:232:22"), step["errors"])
    check("and the second its own",
          step["errors"][1].startswith("src/services/org.service.ts:609:30"), step["errors"])
    check("the runner's checkout path is gone",
          not any("/home/runner" in e for e in step["errors"] + step["tail"]), step)
    check("a summary line is not mistaken for a location",
          any(e.startswith("\u2716 674 problems") for e in step["errors"]), step["errors"])


def test_test_runner_chatter_is_not_reported_as_an_error():
    log = step_log("backend", "Backend test suite", "npm test", [
        "stdout | test/prelude.test.ts > maps failure outcome",
        '{"msg":"prelude call","outcome":"failure"}',
        "\u2713 lets the owner write, which is the same statement that just failed 3ms",
        "\u00d7 POST /claims/:id/domain-challenges finds the owner's claim 26ms",
        "AssertionError: expected 404 to be 200",
    ])
    errors = ship._steps_from_log(log)[0]["errors"]
    check("captured output is dropped", not any(e.startswith("stdout |") for e in errors), errors)
    check("logged JSON is dropped", not any(e.startswith("{") for e in errors), errors)
    check("a passing test is dropped", not any(e.startswith("\u2713") for e in errors), errors)
    check("the failing test is kept", any("finds the owner's claim" in e for e in errors), errors)
    check("and its assertion", "AssertionError: expected 404 to be 200" in errors, errors)


def test_a_strict_skip_verdict_leads_the_record():
    """KAN-384, veriform-ui PR #448: every test passed, the job failed on the
    "[strict]" verdict, and the record listed only stderr chatter above it."""
    chatter = [f"[api-limits] checkRateLimit failed (fail-open): Error: ECONNREFUSED {i}"
               for i in range(30)]
    log = step_log("backend", "Backend test suite", "npm run test:coverage", chatter + [
        " Test Files  267 passed | 1 skipped (268)",
        "      Tests  3562 passed | 1 skipped (3563)",
        "[strict] TEST_STRICT is set, so no test may skip. 1 did:",
        "  - test/probes/recruiter-fga-tuples.probe.test.ts > recruiter FGA tuples > backfill",
        " % Coverage report from v8",
        "Statements   : 84.42% ( 16710/19793 )",
        "##[error]Process completed with exit code 1.",
    ])
    errors = ship._steps_from_log(log)[0]["errors"]
    check("the verdict comes first", errors[0].startswith("[strict] TEST_STRICT"), errors[:3])
    check("with the skipped test under it",
          errors[1].startswith("- test/probes/recruiter-fga-tuples.probe.test.ts"), errors[:3])
    check("the coverage table is not part of it", not any("Coverage" in e for e in errors[:3]))
    check("the cap still holds", len(errors) == ship.MAX_ERROR_LINES, len(errors))
    out = ship._causes_markdown([{"name": "ci / backend", "conclusion": "FAILURE",
                                  "steps": ship._steps_from_log(log)}], fenced=False, max_errors=5)
    check("and it is in what chat shows", "no test may skip" in out, out)


def test_a_coverage_threshold_verdict_leads_the_record_with_where_to_look():
    """KAN-401, veriform-ui PR #465: every test passed, the job failed on a
    per-file coverage threshold, and the fix's design pass stopped to ask for
    the uncovered statements the log never lists."""
    chatter = [f"[lease-renewal] tick failed: Error: Vault unreachable {i}" for i in range(30)]
    log = step_log("backend", "Backend test suite", "npm run test:coverage", chatter + [
        " Test Files  272 passed (272)",
        "      Tests  3662 passed (3662)",
        " % Coverage report from v8",
        "Statements   : 84.58% ( 17061/20171 )",
        'ERROR: Coverage for statements (90.55%) does not meet "src/routes/common.ts" threshold (91%)',
        "##[error]Process completed with exit code 1.",
    ])
    errors = ship._steps_from_log(log)[0]["errors"]
    check("the verdict comes first", errors[0].startswith("ERROR: Coverage for statements"),
          errors[:2])
    check("followed by where to look", errors[1].startswith("- every test passed")
          and "`src/routes/common.ts`" in errors[1] and "90.55%" in errors[1]
          and "coverage report" in errors[1], errors[1])
    check("and not to lower the threshold", "Do not lower the threshold" in errors[1])
    check("the cap still holds", len(errors) == ship.MAX_ERROR_LINES, len(errors))
    out = ship._causes_markdown([{"name": "ci / backend", "conclusion": "FAILURE",
                                  "steps": ship._steps_from_log(log)}], fenced=False, max_errors=5)
    check("and it is in what chat shows", "does not meet" in out and "coverage report" in out, out)
    glob = ship._steps_from_log(step_log("unit", "test", "vitest run --coverage", [
        "ERROR: Coverage for lines (79%) does not meet global threshold (80%)",
        "##[error]Process completed with exit code 1."]))[0]["errors"]
    check("a global threshold reads as the whole code", "the code as a whole" in glob[1], glob)


def test_the_record_says_how_many_errors_were_left_out():
    step = {"job": "unit", "step": "lint", "command": "npm run lint",
            "errors": [f"e{i}" for i in range(15)], "error_count": 665, "tail": []}
    out = ship._causes_markdown([{"name": "test", "conclusion": "FAILURE", "steps": [step]}],
                                fenced=False, max_errors=5)
    check("the true remainder is reported", "…and 660 more error lines" in out, out)


def test_without_a_design_the_fix_is_not_handed_an_empty_scope():
    with FakeGh() as gh:
        w = shipped(gh, design=False)
        gh.script("pr view", pr_view(w.head(), [check_run("FAILURE")]))
        gh.script("run view", {"out": RUFF_LOG, "err": "", "code": 0})
        ship.advance(w.root)
        instruction, _, _ = ship.ci_fix_request(w.root)
    check("no design block", "APPROVED DESIGN" not in instruction, instruction)


def test_a_fix_that_failed_its_own_gates_is_not_pushed():
    with FakeGh() as gh:
        w, head = failed_on_pr(gh)
        ship.ci_fix_request(w.root)
        w.write("widget.py", "cache = {}  # half done\n")
        state = ship.fix_build_finished(w.root)
    remote = git(w.root, "ls-remote", "origin", "agent/build-1700000000").stdout.split()[0]
    check("back to waiting for approval", state == ship.STATE_CI_FAILED, state)
    check("the PR branch did not move", remote == head, (remote, head))
    notice = ship.pending_offer(w.root)
    check("the user is told", notice and "None of this round's 1 issue(s) was fixed" in notice, notice)
    check("with the reason", notice and "never reached VERIFIED, SAFE" in notice, notice)


def test_a_passing_fix_is_pushed_to_the_same_pr_and_rechecked():
    with FakeGh() as gh:
        w, head = failed_on_pr(gh)
        ship.ci_fix_request(w.root)
        w.write("widget.py", "cache = {}\n# fixed\n")
        w.write(".build_complete", "VERIFIED\nSAFE\n")
        state = ship.fix_build_finished(w.root)
        new_head = w.head()
        creates = [c for c in gh.calls() if c.startswith("pr create")]
        gh.script("pr view", pr_view(new_head, [check_run()]),
                  pr_view(new_head, merge_oid="m" * 40))
        ship.advance(w.root)
        merges = gh.merges()
    check("waiting on CI again", state == ship.STATE_AWAITING_CHECKS, state)
    check("a new commit", new_head != head)
    check("on the same PR, not a new one", len(creates) == 1, creates)
    remote = git(w.root, "ls-remote", "origin", "agent/build-1700000000").stdout.split()[0]
    check("pushed", remote == new_head)
    committed = git(w.root, "show", "--name-only", "--format=", new_head).stdout
    check("the completion flag is not committed", ".build_complete" not in committed, committed)
    check("merged only now, at the fixed head",
          len(merges) == 1 and new_head in merges[0], merges)
    with open(ship.ci_failure_path(w.root)) as f:
        doc = f.read()
    check("and the failure record is resolved", "**Status:** RESOLVED" in doc, doc[:200])


def test_red_main_after_merge_is_a_failure_with_a_fix_loop():
    with FakeGh() as gh:
        w = shipped(gh)
        head = w.head()
        gh.script("pr view", pr_view(head, [check_run()]), pr_view(head, merge_oid="m" * 40))
        ship.advance(w.root)
        gh.script("run list", [{"databaseId": 9, "status": "completed", "conclusion": "failure",
                                "workflowName": "CI", "name": "CI", "url": "u"}])
        gh.script("run view", {"out": RUFF_LOG, "err": "", "code": 0})
        state = ship.advance(w.root)
        notice = ship.pending_offer(w.root)
        instruction, env, refusal = ship.ci_fix_request(w.root)
    check("a failure", state == ship.STATE_CI_FAILED, state)
    check("that says main is red", notice and "`main` is red" in notice, notice)
    check("and how to revert", notice and "git revert mmmmmmm" in notice, notice)
    check("the fix starts from main", refusal is None and w.branch() == "main", refusal)
    check("on a branch of its own", env == {}, env)


def test_a_red_main_fix_opens_its_own_pull_request():
    with FakeGh() as gh:
        w = shipped(gh)
        head = w.head()
        gh.script("pr view", pr_view(head, [check_run()]), pr_view(head, merge_oid="m" * 40))
        ship.advance(w.root)
        gh.script("run list", [{"databaseId": 9, "status": "completed", "conclusion": "failure",
                                "workflowName": "CI", "name": "CI", "url": "u"}])
        ship.advance(w.root)
        ship.ci_fix_request(w.root)
        git(w.root, "checkout", "-q", "-b", "agent/build-1700000999")
        w.write("widget.py", "cache = {}\n# fixed on main\n")
        w.write(".build_complete", "VERIFIED\nSAFE\n")
        gh.script("pr create", {"out": "https://github.test/pull/2\n", "err": "", "code": 0})
        state = ship.fix_build_finished(w.root)
    marker = ship.read_marker(w.root)
    check("waiting on the new PR", state == ship.STATE_AWAITING_CHECKS, state)
    check("PR #2", marker["pr_number"] == "2", marker.get("pr_number"))
    check("for the fix branch", marker["branch"] == "agent/build-1700000999", marker["branch"])


def test_a_conflict_with_main_is_reported_before_waiting_on_ci():
    with FakeGh() as gh:
        w = shipped(gh)
        gh.script("pr view", pr_view(w.head(), [check_run(status="QUEUED")],
                                     mergeable="CONFLICTING"))
        state = ship.advance(w.root)
    check("a failure", state == ship.STATE_CI_FAILED, state)
    check("marked as a conflict", ship.read_marker(w.root)["failure"]["conflict"])
    check("not merged", not gh.merges())


def test_a_branch_moved_by_someone_else_stalls_until_adopted():
    with FakeGh() as gh:
        w = shipped(gh)
        gh.script("pr view", pr_view("f" * 40, [check_run()]))
        check("waits during the grace period",
              ship.advance(w.root) == ship.STATE_AWAITING_CHECKS)
        age(w, 1000)
        state = ship.advance(w.root)
        check("then stalls", state == ship.STATE_STALLED, state)
        check("without merging code it never checked", not gh.merges(), gh.calls())
        gh.script("pr view", {"out": json.dumps({"headRefOid": "f" * 40,
                                                 "url": "https://github.test/pull/1"}),
                              "err": "", "code": 0})
        ship.resume_watch(w.root)
    marker = ship.read_marker(w.root)
    check("!ship watch adopts the new head",
          marker["state"] == ship.STATE_AWAITING_CHECKS and marker["head_sha"] == "f" * 40, marker)


def test_watch_straight_after_our_own_push_adopts_the_push():
    """KAN-384: a fix was pushed and `!ship watch` ran a second later. GitHub
    still reported the old head, the gate adopted it, read its old red checks
    and started another fix round on code that was already fixed."""
    with FakeGh() as gh:
        w = shipped(gh)
        old = w.head()
        branch = ship.read_marker(w.root)["branch"]
        with open(os.path.join(w.root, "widget.py"), "a") as f:
            f.write("y = 2\n")
        git(w.root, "commit", "-qam", "fix")
        git(w.root, "push", "-q", "origin", branch)
        new = w.head()
        gh.script("pr view", {"out": json.dumps({"headRefOid": old,
                                                 "url": "https://github.test/pull/1"}),
                              "err": "", "code": 0})
        ship.resume_watch(w.root)
    marker = ship.read_marker(w.root)
    check("it waits on the pushed head", marker["head_sha"] == new, (marker["head_sha"], new, old))


def test_no_checks_and_no_workflows_never_merges():
    with FakeGh() as gh:
        w = shipped(gh)
        gh.script("pr view", pr_view(w.head(), []))
        age(w, 1000)
        state = ship.advance(w.root)
    check("stalls", state == ship.STATE_STALLED, state)
    check("not merged", not gh.merges())


def snyk_status(state="SUCCESS"):
    return {"__typename": "StatusContext", "context": "security/snyk (org)",
            "state": state, "targetUrl": "https://app.snyk.test/pr"}


def with_workflows(w):
    folder = os.path.join(w.root, ".github", "workflows")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "ci.yml"), "w") as f:
        f.write("on: pull_request\n")


def test_a_third_party_status_alone_does_not_merge():
    """KAN-166, 2026-11-22: veriform-ui PR #317 merged 34s after it opened on
    Snyk's SUCCESS alone, before GitHub Actions had registered any run."""
    with FakeGh() as gh:
        w = shipped(gh)
        with_workflows(w)
        gh.script("pr view", pr_view(w.head(), [snyk_status()]))
        state = ship.advance(w.root)
        check("waits for Actions", state == ship.STATE_AWAITING_CHECKS, state)
        check("not merged", not gh.merges(), gh.calls())
        gh.script("pr view", pr_view(w.head(), [snyk_status(), check_run()]))
        state = ship.advance(w.root)
    check("merges once an Actions job passes", gh.merges(), gh.calls())


def test_actions_that_never_run_stall_rather_than_merge():
    with FakeGh() as gh:
        w = shipped(gh)
        with_workflows(w)
        gh.script("pr view", pr_view(w.head(), [snyk_status()]))
        age(w, 100000)
        state = ship.advance(w.root)
    check("stalls", state == ship.STATE_STALLED, state)
    check("not merged", not gh.merges())
    check("says Actions never ran", "Actions never ran" in (ship.pending_offer(w.root) or ""))


def test_merged_pr_for_matches_the_key_prefix_exactly():
    with FakeGh() as gh:
        w = Workspace()
        gh.script("pr list", [
            {"title": "KAN-16: other", "url": "u16", "mergeCommit": {"oid": "1" * 40}},
            {"title": "KAN-166: Draft lifecycle", "url": "u166", "mergeCommit": {"oid": "a" * 40}},
        ])
        found = ship.merged_pr_for(w.root, "KAN-166")
        gh.script("pr list", [{"title": "KAN-1666: x", "url": "u", "mergeCommit": None}])
        missing = ship.merged_pr_for(w.root, "KAN-166")
    check("finds its own PR", found == {"url": "u166", "sha": "a" * 40}, found)
    check("a longer key is not a match", missing == {}, missing)


def test_merged_pr_for_finds_a_merge_the_search_index_has_not_caught_up_with():
    # The listing has the merge; the search (GitHub's index, lagging) does not.
    with FakeGh() as gh:
        w = Workspace()
        gh.script("pr list",
                  [{"title": "ABC-24: Board asks first", "url": "u24", "mergeCommit": {"oid": "b" * 40}}],
                  [])
        found = ship.merged_pr_for(w.root, "ABC-24")
        lists = [a for a in gh.argvs() if a[:2] == ["pr", "list"]]
    check("found from the listing", found == {"url": "u24", "sha": "b" * 40}, found)
    check("listed without a search first", lists and "--search" not in lists[0], lists)
    check("no search needed", len(lists) == 1, lists)


def test_merged_pr_for_searches_when_the_merge_is_older_than_the_listing():
    with FakeGh() as gh:
        w = Workspace()
        gh.script("pr list",
                  [{"title": "ABC-9: newer", "url": "u9", "mergeCommit": None}],
                  [{"title": "ABC-2: old", "url": "u2", "mergeCommit": {"oid": "c" * 40}}])
        found = ship.merged_pr_for(w.root, "ABC-2")
        lists = [a for a in gh.argvs() if a[:2] == ["pr", "list"]]
    check("found by the search", found == {"url": "u2", "sha": "c" * 40}, found)
    check("the second call searched", len(lists) == 2 and "--search" in lists[1], lists)


STALE = {"out": "", "err": "X Pull request o/r#1 is not mergeable: the head branch is not "
                         "up to date with the base branch.\n", "code": 1}


def test_a_branch_behind_its_base_is_updated_and_rechecked():
    """veriform-ui PR #322, 2026-11-23: main moved while CI ran, branch
    protection required up-to-date branches, and the gate stalled with every
    check green."""
    with FakeGh() as gh:
        w = shipped(gh)
        head = w.head()
        new = "c" * 40
        gh.script("pr view", pr_view(head, [check_run()]), {"headRefOid": new},
                  pr_view(new, [check_run()]))
        gh.script("pr merge", STALE, {"out": "merged\n", "err": "", "code": 0})
        gh.script("api -X PUT", {"out": "{}", "err": "", "code": 0})
        state = ship.advance(w.root)
        marker = ship.read_marker(w.root)
        check("still waiting on CI", state == ship.STATE_AWAITING_CHECKS, state)
        check("now on the updated head", marker["head_sha"] == new, marker.get("head_sha"))
        check("the branch was updated", any(a[:3] == ["api", "-X", "PUT"] and a[3].endswith("/pulls/1/update-branch")
                                            for a in gh.argvs()), gh.argvs())
        state = ship.advance(w.root)
    check("then merges", state == ship.STATE_AWAITING_BASE, state)


def test_an_update_github_has_not_applied_yet_is_waited_for():
    """KAN-341, veriform-ui PR #410, 2026-12-07: update-branch was accepted and
    GitHub made the merge commit in the same second, but the next read still
    showed the old head. The gate stalled and told Jira nothing was merged."""
    with FakeGh() as gh:
        w = shipped(gh)
        head = w.head()
        new = "c" * 40
        gh.script("pr view", pr_view(head, [check_run()]), {"headRefOid": head},
                  {"headRefOid": new}, pr_view(new, [check_run()]))
        gh.script("pr merge", STALE, {"out": "merged\n", "err": "", "code": 0})
        gh.script("api -X PUT", {"out": "{}", "err": "", "code": 0})
        sleep, ship.time.sleep = ship.time.sleep, lambda s: None
        try:
            state = ship.advance(w.root)
        finally:
            ship.time.sleep = sleep
        marker = ship.read_marker(w.root)
    check("still waiting on CI", state == ship.STATE_AWAITING_CHECKS, state)
    check("now on the updated head", marker["head_sha"] == new, marker.get("head_sha"))


def test_a_base_that_keeps_moving_stalls_after_the_limit():
    with FakeGh() as gh:
        w = shipped(gh)
        marker = ship.read_marker(w.root)
        marker["branch_updates"] = ship.MAX_BRANCH_UPDATES
        ship._save_marker(w.root, marker)
        gh.script("pr view", pr_view(w.head(), [check_run()]))
        gh.script("pr merge", STALE)
        state = ship.advance(w.root)
    check("stalls", state == ship.STATE_STALLED, state)
    check("no further update", not any(a[:3] == ["api", "-X", "PUT"] for a in gh.argvs()))


def test_a_failed_install_is_one_issue_not_one_per_later_step():
    """veriform-ui PR #328: `npm ci` failed, and the seven steps after it in the
    same job - and the same install in a second job - became ten fix builds."""
    npm = ["npm error Clean install a project", "npm error Usage:"]
    causes = [
        {"name": "ci / backend", "origin": "introduced", "steps": [
            {"step": "Install dependencies", "command": "npm ci", "errors": npm},
            {"step": "Apply FGA model", "command": "npx tsx x", "errors": ["Cannot find package 'tsx'"]},
            {"step": "FGA model tests", "command": "npx tsx y", "errors": ["Cannot find package 'tsx'"]},
        ]},
        {"name": "ui / verify", "origin": "introduced", "steps": [
            {"step": "Install dependencies", "command": "npm ci", "errors": npm},
        ]},
        {"name": "ci / lint", "origin": "introduced", "steps": [
            {"step": "Lint", "command": "npm run lint", "errors": ["x.ts: 1 error"]},
            {"step": "Typecheck", "command": "tsc", "errors": ["TS2322"]},
        ]},
    ]
    issues = ship._plan_issues(causes)
    titles = [i["title"] for i in issues]
    check("one issue for the shared install failure",
          sum("Install dependencies" in t for t in titles) == 1, titles)
    check("it names both jobs", any("ci / backend" in t and "ui / verify" in t for t in titles), titles)
    check("the knock-on steps are not planned", not any("FGA" in t for t in titles), titles)
    check("independent failures elsewhere still each get one",
          sum(t.startswith("ci / lint") for t in titles) == 2, titles)


def test_the_merge_leaves_local_branches_to_us_and_cleans_up_after():
    """gh's --delete-branch checks out the base locally, which a linked
    worktree cannot do while the developer's checkout has it."""
    with FakeGh() as gh:
        w = shipped(gh)
        head, branch = w.head(), w.branch()
        gh.script("pr view", pr_view(head, [check_run()]), pr_view(head, merge_oid="m" * 40))
        ship.advance(w.root)
    merges = gh.merges()
    check("gh is not asked to touch local branches",
          merges and "--delete-branch" not in merges[0], merges)
    deletes = [a for a in gh.argvs() if a[:3] == ["api", "-X", "DELETE"]]
    check("the remote build branch is deleted",
          deletes and deletes[0][-1].endswith(f"git/refs/heads/{branch}"), deletes)
    check("and the local one",
          git(w.root, "branch", "--list", branch).stdout.strip() == "", branch)


def test_a_merge_gh_reports_as_failed_but_github_merged_is_a_merge():
    """KAN-328, 2026-12-04: gh merged the PR, then failed locally; the ticket
    said "GitHub refused the merge. Nothing was merged." It had merged."""
    with FakeGh() as gh:
        w = shipped(gh)
        head = w.head()
        gh.script("pr merge", {"out": "", "code": 1, "err":
                  "failed to run git: fatal: 'main' is already used by worktree at '/x'\n"})
        gh.script("pr view", pr_view(head, [check_run()]),
                  pr_view(head, state="MERGED", merge_oid="m" * 40))
        state = ship.advance(w.root)
    check("it counts as merged", state == ship.STATE_AWAITING_BASE, state)
    check("with the squash commit recorded",
          ship.read_marker(w.root).get("merge_sha") == "m" * 40, ship.read_marker(w.root))
    check("and no stall notice", "refused" not in (ship.pending_offer(w.root) or ""))


def test_a_linked_worktree_merges_while_the_developer_has_main_checked_out():
    """The KAN-328 stall, replayed: the build worktree ends detached on the base."""
    with FakeGh() as gh:
        w = Workspace()
        wt = LinkedWorktree(w)
        git(wt.root, "checkout", "-q", "-b", "agent/build-1700000000")
        with open(os.path.join(wt.root, "widget.py"), "w") as f:
            f.write("x = 1\n")
        ship.record_build_complete(wt.root, container="c1", base="main")
        ship.confirm(wt.root)
        head = git(wt.root, "rev-parse", "HEAD").stdout.strip()
        gh.script("pr view", pr_view(head, [check_run()]), pr_view(head, merge_oid="m" * 40))
        state = ship.advance(wt.root)
    check("merged and waiting on main", state == ship.STATE_AWAITING_BASE, state)
    check("the worktree is detached on the base", wt.branch() == "HEAD", wt.branch())
    check("the developer's checkout still has main", w.branch() == "main", w.branch())
    check("the build branch is gone locally",
          git(wt.root, "branch", "--list", "agent/build-1700000000").stdout.strip() == "")


def test_a_refused_merge_stalls_with_the_pr_still_open():
    with FakeGh(merge_fails=True) as gh:
        w = shipped(gh)
        gh.script("pr view", pr_view(w.head(), [check_run()]))
        state = ship.advance(w.root)
    notice = ship.pending_offer(w.root)
    check("stalled", state == ship.STATE_STALLED, state)
    check("it gives the PR url", notice and "https://github.test/pull/1" in notice, notice)
    check("and GitHub's reason", notice and "protected branch" in notice, notice)


POLICY_REFUSAL = {"out": "", "code": 1, "err":
                  "X Pull request luminainnovate/veriform-ui#443 is not mergeable: the base "
                  "branch policy prohibits the merge.\n"}


def test_a_policy_refusal_right_after_checks_pass_is_retried():
    """veriform-ui PR #443: refused 3s after the last check passed, mergeable a
    minute later. The run stopped on a merge that only needed asking again."""
    with FakeGh() as gh:
        w = shipped(gh)
        head = w.head()
        gh.script("pr merge", POLICY_REFUSAL, {"out": "", "code": 0})
        gh.script("pr view", pr_view(head, [check_run()]))
        first = ship.advance(w.root)
        check("the first refusal waits", first == ship.STATE_AWAITING_CHECKS, first)
        check("without a stall notice", not ship.pending_offer(w.root), ship.pending_offer(w.root))
        second = ship.advance(w.root)
    check("the next poll merges", second == ship.STATE_AWAITING_BASE, second)
    check("having asked twice", len(gh.merges()) == 2, gh.merges())


def test_a_policy_refusal_that_lasts_still_stalls():
    with FakeGh() as gh:
        w = shipped(gh)
        gh.script("pr merge", POLICY_REFUSAL)
        gh.script("pr view", pr_view(w.head(), [check_run()]))
        states = [ship.advance(w.root) for _ in range(ship.MERGE_POLICY_RETRIES + 1)]
    check("it waits for the retries", all(s == ship.STATE_AWAITING_CHECKS for s in states[:-1]),
          states)
    check("then stalls", states[-1] == ship.STATE_STALLED, states)
    check("with GitHub's reason", "policy prohibits" in (ship.pending_offer(w.root) or ""))


RULES = "api repos/{owner}/{repo}/rules/branches/main"
PROTECTION = "api repos/{owner}/{repo}/branches/main/protection/required_status_checks"
SNYK = "security/snyk (luminainnovate)"


def status_context(context, state="SUCCESS"):
    return {"__typename": "StatusContext", "context": context, "state": state, "targetUrl": ""}


def require(gh, ruleset=(), classic=()):
    gh.script(RULES, [{"type": "required_status_checks", "parameters": {
        "required_status_checks": [{"context": c} for c in ruleset]}}] if ruleset else [])
    if classic:
        gh.script(PROTECTION, {"contexts": list(classic), "checks": []})
    else:
        gh.script(PROTECTION, {"out": "", "err": "Branch not protected", "code": 1})


def missing_since(w, secs):
    marker = ship.read_marker(w.root)
    marker["required_missing_since"] = time.time() - secs
    ship._save_marker(w.root, marker)


def test_a_required_check_that_has_not_reported_is_waited_for():
    """veriform-ui PR #452: Snyk never reported on one push. Every reported
    check passed, the gate merged, GitHub refused with only "base branch
    policy prohibits the merge", and the stall never named Snyk."""
    with FakeGh() as gh:
        w = shipped(gh)
        require(gh, ruleset=["test-proxy", SNYK])
        gh.script("pr view", pr_view(w.head(), [check_run()]))
        first = ship.advance(w.root)
        second = ship.advance(w.root)
        check("it waits", first == second == ship.STATE_AWAITING_CHECKS, (first, second))
        check("without trying to merge", not gh.merges(), gh.merges())
        check("the rules are read once", sum(1 for a in gh.argvs()
                                             if a[:2] == ["api", RULES.split()[1]]) == 1)
        gh.script("pr view", pr_view(w.head(), [check_run(), status_context(SNYK)]))
        third = ship.advance(w.root)
    check("and merges once it reports", third == ship.STATE_AWAITING_BASE, third)


def test_a_required_check_that_never_reports_stalls_by_name():
    with FakeGh() as gh:
        w = shipped(gh)
        require(gh, ruleset=["test-proxy"], classic=["test-proxy", SNYK])
        gh.script("pr view", pr_view(w.head(), [check_run()]))
        ship.advance(w.root)
        missing_since(w, ship.ci_limits()["ci_gate_missing_check_secs"] + 1)
        state = ship.advance(w.root)
        notice = ship.pending_offer(w.root) or ""
    check("it stalls", state == ship.STATE_STALLED, state)
    check("naming the check", SNYK in notice, notice)
    check("without trying to merge", not gh.merges(), gh.merges())


def test_unreadable_branch_rules_leave_the_gate_as_it_was():
    with FakeGh() as gh:
        w = shipped(gh)
        gh.script(RULES, {"out": "", "err": "HTTP 403", "code": 1})
        gh.script(PROTECTION, {"out": "", "err": "HTTP 403", "code": 1})
        gh.script("pr view", pr_view(w.head(), [check_run()]))
        state = ship.advance(w.root)
    check("it merges on the checks that reported", state == ship.STATE_AWAITING_BASE, state)


def test_a_required_job_matches_by_its_job_name():
    # A ruleset names a job (`backend`); the rollup's CheckRun carries it as
    # `name`, with its workflow (`ci`) beside it.
    with FakeGh() as gh:
        w = shipped(gh)
        require(gh, ruleset=["backend"])
        gh.script("pr view", pr_view(w.head(), [check_run(name="backend")]))
        state = ship.advance(w.root)
    check("a reported job satisfies it", state == ship.STATE_AWAITING_BASE, state)


def test_a_new_build_does_not_orphan_a_ship_in_flight():
    with FakeGh() as gh:
        w = shipped(gh)
    ship.clear_offer(w.root)
    check("the CI record survives a new build starting",
          ship.read_marker(w.root)["state"] == ship.STATE_AWAITING_CHECKS)
    check("and that build's finish does not overwrite it",
          ship.record_build_complete(w.root, base="main") is None)
    check("!ship refuses to start a second ship", "Already shipping" in ship.propose(w.root))


# =============================================================================
# TRIAGE
# =============================================================================

BASE_SHA = "b" * 40


def step_log(job, step, command, lines):
    rows = [f"##[group]Run {command}", command, "shell: /usr/bin/bash -e {0}", "##[endgroup]"]
    rows += lines + ["##[error]Process completed with exit code 1."]
    return "\n".join(f"{job}\t{step}\t2026-10-29T12:30:00.0Z {r}" for r in rows) + "\n"


def triage_check(workflow, job, run_id, job_id):
    return {"__typename": "CheckRun", "name": job, "workflowName": workflow,
            "status": "COMPLETED", "conclusion": "FAILURE",
            "detailsUrl": f"https://github.test/o/r/actions/runs/{run_id}/job/{job_id}"}


def red_pr(gh, baseline=True):
    """
    The veriform-ui shape: lint already red on main, an RLS test this change
    broke, and a runner image Playwright will not install on.
    """
    w = shipped(gh)
    head = w.head()
    gh.script("pr view", pr_view(head, [
        triage_check("test", "unit", 11, 21),
        triage_check("tenant-isolation", "isolation", 12, 22),
        triage_check("ui", "verify", 13, 23),
    ]))
    gh.script("run view 11 --job 21 --log-failed", {"out": step_log(
        "unit", "Run npm run lint", "npm run lint",
        ["/home/runner/work/r/r/src/services/org.service.ts",
         "##[error]  609:30  error  Replace that  prettier/prettier"]), "err": "", "code": 0})
    gh.script("run view 12 --job 22 --log-failed", {"out": step_log(
        "isolation", "Routes under enforced RLS", "npm run test:rls",
        ["FAIL  test/rls-enforced.test.ts > finds the owner's claim"]), "err": "", "code": 0})
    gh.script("run view 13 --job 23 --log-failed", {"out": step_log(
        "verify", "Install Chromium", "npx playwright install --with-deps chromium",
        ["Error: ERROR: Playwright does not support chromium-headless-shell on ubuntu26.04-x64"]),
        "err": "", "code": 0})
    if baseline:
        gh.script("api repos/{owner}/{repo}/commits/main", {"out": BASE_SHA + "\n", "err": "", "code": 0})
        gh.script(f"run list --commit {BASE_SHA}", [
            {"databaseId": 1, "workflowName": "test", "status": "completed", "conclusion": "failure"},
            {"databaseId": 2, "workflowName": "tenant-isolation", "status": "completed", "conclusion": "success"},
            {"databaseId": 3, "workflowName": "ui", "status": "completed", "conclusion": "failure"},
        ])
        gh.script("run view 1 --json", {"jobs": [{"name": "unit", "conclusion": "failure", "steps": [
            {"name": "Run npm run lint", "conclusion": "failure"}]}]})
        gh.script("run view 3 --json", {"jobs": [{"name": "verify", "conclusion": "failure", "steps": [
            {"name": "Install Chromium", "conclusion": "failure"}]}]})
    ship.advance(w.root)
    return w


def planned_commands(w):
    return [i["command"] for i in ship.read_marker(w.root)["fix"]["issues"]]


def origins(w):
    causes = ship.read_marker(w.root)["failure"]["causes"]
    return {c["workflow"]: c.get("origin") for c in causes}


def test_failures_are_triaged_against_the_base_branch():
    with FakeGh() as gh:
        w = red_pr(gh)
    found = origins(w)
    check("lint red on main too is pre-existing", found.get("test") == "preexisting", found)
    check("the RLS test is this change's", found.get("tenant-isolation") == "introduced", found)
    check("the runner image is the environment", found.get("ui") == "environment", found)


def test_the_record_separates_what_is_ours_from_what_was_already_red():
    with FakeGh() as gh:
        w = red_pr(gh)
    with open(ship.ci_failure_path(w.root)) as f:
        doc = f.read()
    ours = doc.index("## What has to change")
    before = doc.index("## Already failing on `main`")
    machine = doc.index("## CI environment, not code")
    check("this change's failure is under what has to change",
          ours < doc.index("test:rls") < before, doc)
    check("lint is under already failing", before < doc.index("npm run lint") < machine, doc)
    check("the runner is under environment", doc.index("playwright install") > machine, doc)
    check("it names the baseline it compared against", "`bbbbbbb`" in doc, doc[:600])


def test_approve_fixes_only_what_this_change_broke():
    with FakeGh() as gh:
        w = red_pr(gh)
        instruction, _, refusal = ship.ci_fix_request(w.root)
    check("no refusal", refusal is None, refusal)
    check("the RLS failure is in scope", "test:rls" in instruction, instruction)
    check("main's lint debt is not", "npm run lint" not in instruction, instruction)
    check("nor the runner image", "playwright" not in instruction, instruction)
    check("the fix must run CI's own command before it is done",
          "VERIFY:" in instruction and "- `npm run test:rls`" in instruction, instruction)


def test_approve_all_takes_on_the_older_failures_but_never_the_runner():
    with FakeGh() as gh:
        w = red_pr(gh)
        instruction, _, _ = ship.ci_fix_request(w.root, include_preexisting=True)
    check("lint is now in scope", "npm run lint" in planned_commands(w), planned_commands(w))
    check("the runner is still not", "playwright" not in instruction, instruction)


def test_a_red_main_that_was_already_red_is_not_blamed_on_the_merge():
    with FakeGh() as gh:
        w = shipped(gh)
        head = w.head()
        merge = "m" * 40
        gh.script("pr view", pr_view(head, [check_run()]), pr_view(head, merge_oid=merge))
        ship.advance(w.root)
        gh.script(f"run list --commit {merge}", [{"databaseId": 9, "status": "completed",
                                                  "conclusion": "failure", "workflowName": "test",
                                                  "name": "test", "url": "u"}])
        gh.script("run view 9 --log-failed", {"out": step_log(
            "unit", "Run npm run lint", "npm run lint", ["src/a.ts", "1:1  error  x"]),
            "err": "", "code": 0})
        gh.script(f"api repos/{{owner}}/{{repo}}/commits/{merge}",
                  {"out": BASE_SHA + "\n", "err": "", "code": 0})
        gh.script(f"run list --commit {BASE_SHA}", [
            {"databaseId": 1, "workflowName": "test", "status": "completed", "conclusion": "failure"}])
        gh.script("run view 1 --json", {"jobs": [{"name": "unit", "conclusion": "failure", "steps": [
            {"name": "Run npm run lint", "conclusion": "failure"}]}]})
        state = ship.advance(w.root)
        notice = ship.pending_offer(w.root)
        _, _, refusal = ship.ci_fix_request(w.root)
    check("still recorded as a failure", state == ship.STATE_CI_FAILED, state)
    check("compared against the commit before the squash",
          ship.read_marker(w.root)["failure"]["baseline"] == BASE_SHA)
    check("the notice says it was red before", notice and "was red before" in notice, notice)
    check("and does not suggest reverting the merge", notice and "git revert" not in notice, notice)
    check("plain !approve has nothing to fix", refusal and "Nothing here is this change's" in refusal, refusal)
    check("and points at !approve all", refusal and "`!approve all`" in refusal, refusal)


def test_without_a_baseline_every_failure_is_treated_as_ours():
    with FakeGh() as gh:
        w = red_pr(gh, baseline=False)
        instruction, _, _ = ship.ci_fix_request(w.root)
    found = origins(w)
    check("unverified, not pre-existing", found.get("test") == "unverified", found)
    check("so lint stays in scope", "npm run lint" in planned_commands(w), planned_commands(w))
    check("the runner is still recognised from its log", found.get("ui") == "environment", found)


def test_recheck_rewrites_a_record_from_before_triage():
    with FakeGh() as gh:
        w = red_pr(gh)
        marker = ship.read_marker(w.root)
        for cause in marker["failure"]["causes"]:  # what an old parser left
            cause.pop("origin", None)
            for st in cause["steps"]:
                st.pop("origin", None)
        ship._save_marker(w.root, marker)
        with open(ship.ci_failure_path(w.root), "w") as f:
            f.write("# old record\n")
        out = ship.recheck(w.root)
    with open(ship.ci_failure_path(w.root)) as f:
        doc = f.read()
    check("the record is rewritten", doc.startswith("# CI failure"), doc[:80])
    check("with triage", "## Already failing on `main`" in doc, doc)
    check("and the reply is the new summary", "introduced by this change" in out, out)
    check("still waiting for approval",
          ship.read_marker(w.root)["state"] == ship.STATE_CI_FAILED)


def test_recheck_hands_a_now_green_pr_back_to_the_gate():
    with FakeGh() as gh:
        w = red_pr(gh)
        gh.script("pr view", pr_view(w.head(), [check_run()]))
        out = ship.recheck(w.root)
    check("back to waiting on checks",
          ship.read_marker(w.root)["state"] == ship.STATE_AWAITING_CHECKS, out)


# =============================================================================
# ONE ISSUE AT A TIME
# =============================================================================

def suite_log():
    """A backend suite failing in two test files, as vitest prints it."""
    return step_log("backend", "Backend test suite", "npm run test:coverage", [
        "FAIL  test/record-attestation.test.ts > attests the role on confirm",
        "AssertionError: expected 'corroborated' to be 'attested'",
        "❯ src/routes/attestations.ts:120:9",
        "FAIL  test/org-binding.test.ts > binds the org",
        "TypeError: Cannot read properties of undefined (reading 'id')",
        "Test Files  2 failed | 10 passed (12)",
    ])


def queued(gh, all_=True):
    """A PR red on a two-file suite, an RLS test and lint, approved as a queue."""
    w = shipped(gh)
    head = w.head()
    w.write("Backend/test/record-attestation.test.ts", "x\n")
    w.write("Backend/src/routes/attestations.ts", "x\n")
    git(w.root, "add", "Backend")
    git(w.root, "commit", "-q", "-m", "backend")
    git(w.root, "push", "-q", "origin", "agent/build-1700000000")
    head = w.head()
    marker = ship.read_marker(w.root)
    marker["head_sha"] = head
    ship._save_marker(w.root, marker)
    gh.script("pr view", pr_view(head, [
        triage_check("test", "unit", 11, 21),
        triage_check("ci", "backend", 14, 24),
        triage_check("tenant-isolation", "isolation", 12, 22),
    ]))
    gh.script("run view 11 --job 21 --log-failed", {"out": step_log(
        "unit", "Run npm run lint", "npm run lint",
        ["/home/runner/work/r/r/src/a.ts",
         "##[error]  1:1  error  Insert `;`  prettier/prettier"]), "err": "", "code": 0})
    gh.script("run view 14 --job 24 --log-failed", {"out": suite_log(), "err": "", "code": 0})
    gh.script("run view 12 --job 22 --log-failed", {"out": step_log(
        "isolation", "Routes under enforced RLS", "npm run test:rls",
        ["FAIL  test/rls-enforced.test.ts > finds the owner's claim"]), "err": "", "code": 0})
    ship.advance(w.root)
    first = ship.ci_fix_request(w.root, include_preexisting=all_)
    return w, first


def finish_issue(w, change=None, passed=True):
    """What a container leaves behind for one issue."""
    if change:
        for rel, content in change.items():
            w.write(rel, content)
    if passed:
        w.write(".build_complete", "VERIFIED\nSAFE\n")
    return ship.fix_build_finished(w.root)


def test_each_failure_becomes_its_own_issue_with_lint_last():
    with FakeGh() as gh:
        w, _ = queued(gh)
    titles = [i["title"] for i in ship.read_marker(w.root)["fix"]["issues"]]
    check("four issues: two suite files, RLS, lint", len(titles) == 4, titles)
    check("the suite is split by failing test file",
          any("record-attestation" in t for t in titles) and any("org-binding" in t for t in titles), titles)
    check("lint runs last", "npm run lint" in titles[-1] or "lint" in titles[-1].lower(), titles)


def test_an_issue_instruction_is_scoped_and_points_at_the_source():
    with FakeGh() as gh:
        w, (instruction, env, refusal) = queued(gh)
    check("no refusal", refusal is None, refusal)
    check("issue 1 of 4", "Fix CI issue 1 of 4" in instruction, instruction[:120])
    check("only that test file's errors",
          "expected 'corroborated'" in instruction and "Cannot read properties" not in instruction,
          instruction)
    check("others are named as separate builds", "separate issues" in instruction, instruction)
    check("the stack frame's source file, resolved under Backend/",
          "- `Backend/src/routes/attestations.ts`" in instruction, instruction)
    check("and the test file, resolved the same way",
          "- `Backend/test/record-attestation.test.ts`" in instruction, instruction)
    check("a faster way to verify", "on `test/record-attestation.test.ts` alone" in instruction, instruction)
    check("the PR branch is kept", env == {"BUILD_BRANCH": "agent/build-1700000000"}, env)


def test_a_fixed_issue_is_committed_locally_and_the_next_one_starts():
    with FakeGh() as gh:
        w, _ = queued(gh)
        remote_before = git(w.root, "ls-remote", "origin", "agent/build-1700000000").stdout.split()[0]
        state = finish_issue(w, {"Backend/src/routes/attestations.ts": "fixed\n"})
        nxt = ship.next_fix_request(w.root)
    issues = ship.read_marker(w.root)["fix"]["issues"]
    remote_after = git(w.root, "ls-remote", "origin", "agent/build-1700000000").stdout.split()[0]
    check("still fixing", state == ship.STATE_FIXING, state)
    check("issue 1 is fixed", issues[0]["status"] == "fixed", issues[0])
    check("as its own commit", git(w.root, "log", "-1", "--format=%s").stdout.startswith("Fix CI:"))
    check("not pushed mid-round", remote_before == remote_after)
    check("the next instruction is issue 2", nxt and "Fix CI issue 2 of 4" in nxt[0], nxt and nxt[0][:80])
    check("the completion flag is cleared for it",
          not os.path.exists(os.path.join(w.root, ".build_complete")))


def test_a_failed_issue_is_kept_as_a_diff_and_rolled_back():
    with FakeGh() as gh:
        w, _ = queued(gh)
        head = w.head()
        state = finish_issue(w, {"Backend/src/routes/attestations.ts": "half done\n",
                                 "scratch.py": "junk\n"}, passed=False)
    issue = ship.read_marker(w.root)["fix"]["issues"][0]
    check("the queue moves on", state == ship.STATE_FIXING, state)
    check("the issue is not fixed", issue["status"] == "not fixed", issue)
    check("its diff is kept", issue.get("diff") and os.path.exists(os.path.join(w.root, issue["diff"])), issue)
    with open(os.path.join(w.root, issue["diff"])) as f:
        diff = f.read()
    check("including the new file", "scratch.py" in diff and "half done" in diff, diff)
    check("the branch is back at its last commit", w.head() == head)
    dirty = [ln for ln in git(w.root, "status", "--porcelain").stdout.splitlines()
             if ".cline_context" not in ln]
    check("with a clean tree", not dirty, dirty)
    check("and the orchestration scratch untouched",
          os.path.exists(ship.ci_failure_path(w.root))
          and os.path.exists(os.path.join(w.ctx, "ship_design.md")))


def test_a_build_that_commits_its_own_fix_counts_as_fixed():
    """The agent ran `git commit` itself: nothing left to stage, but the issue moved."""
    with FakeGh() as gh:
        w, _ = queued(gh)
        start = w.head()
        w.write("Backend/src/routes/attestations.ts", "fixed by the agent\n")
        git(w.root, "commit", "-qam", "agent's own commit")
        state = finish_issue(w)
        _, env = ship.next_fix_request(w.root)
    issue = ship.read_marker(w.root)["fix"]["issues"][0]
    check("still fixing", state == ship.STATE_FIXING, state)
    check("the issue is fixed, not unchanged", issue["status"] == "fixed", issue)
    check("at the agent's commit", issue.get("commit") == w.head() != start, issue)
    check("the next issue continues on this branch",
          env == {"BUILD_BRANCH": "agent/build-1700000000"}, env)


def test_a_failed_build_s_own_commits_are_rolled_back_too():
    with FakeGh() as gh:
        w, _ = queued(gh)
        start = w.head()
        w.write("Backend/src/routes/attestations.ts", "broken\n")
        git(w.root, "commit", "-qam", "agent committed a broken attempt")
        finish_issue(w, passed=False)
    issue = ship.read_marker(w.root)["fix"]["issues"][0]
    check("the branch is back where the issue started", w.head() == start)
    with open(os.path.join(w.root, issue["diff"])) as f:
        diff = f.read()
    check("and the committed attempt is in the kept diff", "broken" in diff, diff)


def test_a_failed_issue_never_rolls_back_past_the_previous_fix():
    """Even when nothing refreshed the start between issues."""
    with FakeGh() as gh:
        w, _ = queued(gh)
        finish_issue(w, {"Backend/src/routes/attestations.ts": "fixed\n"})
        fixed_head = w.head()
        finish_issue(w, {"Backend/src/routes/attestations.ts": "broken\n"}, passed=False)
    check("the first fix survives the second failing", w.head() == fixed_head)


def test_the_round_is_pushed_once_every_issue_has_had_its_build():
    with FakeGh() as gh:
        w, _ = queued(gh)
        finish_issue(w, {"Backend/src/routes/attestations.ts": "fixed\n"})
        finish_issue(w, passed=False)
        finish_issue(w, {"Backend/src/routes/attestations.ts": "fixed again\n"})
        state = finish_issue(w, {"src/a.ts": "formatted;\n"})
    marker = ship.read_marker(w.root)
    remote = git(w.root, "ls-remote", "origin", "agent/build-1700000000").stdout.split()[0]
    check("back on the gate", state == ship.STATE_AWAITING_CHECKS, state)
    check("pushed", remote == w.head())
    check("waiting on the pushed head", marker["head_sha"] == w.head())
    commits = git(w.root, "log", "--format=%s", "origin/main..HEAD").stdout
    check("one commit per fixed issue", commits.count("Fix CI:") == 3, commits)
    notice = ship.pending_offer(w.root)
    check("the notice tallies the round", notice and "3 of 4 issue(s) fixed" in notice, notice)
    check("and lists each issue's outcome", notice and "not fixed" in notice, notice)


def test_a_round_that_fixed_nothing_pushes_nothing():
    with FakeGh() as gh:
        w, _ = queued(gh, all_=True)
        head = w.head()
        for _ in range(4):
            state = finish_issue(w, passed=False)
    check("back to waiting for approval", state == ship.STATE_CI_FAILED, state)
    remote = git(w.root, "ls-remote", "origin", "agent/build-1700000000").stdout.split()[0]
    check("nothing pushed", remote == head)


def _refuse_pushes(w, times):
    """Make origin reject the next `times` pushes (-1: every push), as GitHub can."""
    hook = os.path.join(w.origin.name, "hooks", "pre-receive")
    count = os.path.join(w.origin.name, "refusals")
    with open(count, "w") as f:
        f.write(str(times))
    with open(hook, "w") as f:
        f.write("#!/bin/sh\n"
                f"n=$(cat {count})\n"
                '[ "$n" = 0 ] && exit 0\n'
                f'[ "$n" -gt 0 ] && echo $((n - 1)) > {count}\n'
                'echo "remote refused: try again later" >&2\n'
                "exit 1\n")
    os.chmod(hook, 0o755)


def _no_push_delays():
    saved = ship.PUSH_RETRY_DELAYS
    ship.PUSH_RETRY_DELAYS = (0.0, 0.0)
    return saved


def test_a_round_that_finds_an_earlier_unpushed_fix_pushes_it():
    """
    An earlier round committed a passing fix and its push failed. The next
    round's builds start on that commit, find nothing left to fix and change
    nothing - which used to push nothing, stranding the fix while CI kept
    judging the old head.
    """
    with FakeGh() as gh:
        w, _ = queued(gh)
        pr_head = w.head()
        w.write("Backend/src/routes/attestations.ts", "fixed last round\n")
        git(w.root, "commit", "-qam", "Fix CI: an earlier round's fix")
        stranded = w.head()
        marker = ship.read_marker(w.root)
        marker["fix"]["start_sha"] = stranded
        ship._save_marker(w.root, marker)
        for _ in range(4):
            state = finish_issue(w)
    issues = ship.read_marker(w.root)["fix"]["issues"]
    remote = git(w.root, "ls-remote", "origin", "agent/build-1700000000").stdout.split()[0]
    check("every issue was unchanged", all(i["status"] == "unchanged" for i in issues), issues)
    check("but the round goes back to CI", state == ship.STATE_AWAITING_CHECKS, state)
    check("with the stranded fix pushed", remote == stranded != pr_head, (remote, stranded))
    check("waiting on that head", ship.read_marker(w.root)["head_sha"] == stranded)
    notice = ship.pending_offer(w.root)
    check("and the user is told why", notice and "had never reached" in notice, notice)


def test_a_round_with_nothing_unpushed_still_pushes_nothing():
    with FakeGh() as gh:
        w, _ = queued(gh)
        head = w.head()
        for _ in range(4):
            state = finish_issue(w)
    remote = git(w.root, "ls-remote", "origin", "agent/build-1700000000").stdout.split()[0]
    check("back to waiting for approval", state == ship.STATE_CI_FAILED, state)
    check("nothing pushed", remote == head)


def test_a_refused_push_is_retried():
    saved = _no_push_delays()
    try:
        with FakeGh() as gh:
            w, _ = queued(gh)
            _refuse_pushes(w, 2)
            finish_issue(w, {"Backend/src/routes/attestations.ts": "fixed\n"})
            for _ in range(3):
                state = finish_issue(w, passed=False)
    finally:
        ship.PUSH_RETRY_DELAYS = saved
    remote = git(w.root, "ls-remote", "origin", "agent/build-1700000000").stdout.split()[0]
    check("pushed on the third attempt", remote == w.head(), (remote, w.head()))
    check("and back on the gate", state == ship.STATE_AWAITING_CHECKS, state)


def test_a_push_that_keeps_failing_says_why_where_it_lasts():
    saved = _no_push_delays()
    try:
        with FakeGh() as gh:
            w, _ = queued(gh)
            head = w.head()
            _refuse_pushes(w, -1)
            finish_issue(w, {"Backend/src/routes/attestations.ts": "fixed\n"})
            for _ in range(3):
                state = finish_issue(w, passed=False)
    finally:
        ship.PUSH_RETRY_DELAYS = saved
    remote = git(w.root, "ls-remote", "origin", "agent/build-1700000000").stdout.split()[0]
    check("the round failed", state == ship.STATE_CI_FAILED, state)
    check("nothing reached the PR", remote == head)
    with open(os.path.join(w.ctx, "build_events.jsonl")) as f:
        events = f.read()
    check("the reason is in the build events, not only the notice",
          "could not be pushed" in events and "remote refused" in events, events[-600:])


def test_an_error_code_leads_to_the_code_that_raises_it():
    w = Workspace()
    w.write("Backend/src/routes/attestations.ts",
            'throw conflict("DOMAIN_NOT_A_VERIFIED_CUSTOMER", "not a customer");\n')
    w.write("Backend/test/rls-enforced.test.ts", 'expect(code).not.toBe("DOMAIN_NOT_A_VERIFIED_CUSTOMER")\n')
    w.write("docs/errors.md", "DOMAIN_NOT_A_VERIFIED_CUSTOMER\n")
    git(w.root, "add", ".")
    git(w.root, "commit", "-q", "-m", "src")
    found = ship._raising_files(w.root, [
        'AssertionError: {"statusCode":409,"code":"DOMAIN_NOT_A_VERIFIED_CUSTOMER"}'])
    check("the source that throws it", found == ["Backend/src/routes/attestations.ts"], found)


def test_formatting_only_lint_is_told_to_run_the_formatter():
    issue = {"id": 1, "title": "lint", "step": "Run npm run lint", "command": "npm run lint",
             "errors": ["src/a.ts:1:1  error  Insert `;`  prettier/prettier",
                        "src/b.ts:2:3  error  Delete `·`  prettier/prettier"],
             "error_count": 667, "files": [], "test_file": ""}
    with FakeGh():
        w = Workspace()
        text = ship._issue_instruction(w.root, {"failure": {"scope": "pr"}, "base": "main",
                                               "branch": "b"}, issue, 1)
    check("formatter, not hand edits", "FORMATTING ONLY" in text, text)
    check("the real total is given", "…and 665 more in the log" in text, text)


def test_on_a_red_base_the_first_issue_starts_the_branch_the_rest_continue():
    with FakeGh() as gh:
        w = shipped(gh)
        head = w.head()
        merge = "m" * 40
        gh.script("pr view", pr_view(head, [check_run()]), pr_view(head, merge_oid=merge))
        ship.advance(w.root)
        gh.script(f"run list --commit {merge}", [
            {"databaseId": 9, "status": "completed", "conclusion": "failure",
             "workflowName": "ci", "name": "ci", "url": "u"}])
        gh.script("run view 9 --log-failed", {"out": suite_log(), "err": "", "code": 0})
        ship.advance(w.root)
        _, env, _ = ship.ci_fix_request(w.root)
        check("the first issue starts its own branch", env == {}, env)
        git(w.root, "checkout", "-q", "-b", "agent/build-1700000999")
        state = finish_issue(w, {"widget.py": "fixed\n"})
        _, env2 = ship.next_fix_request(w.root)
        check("still fixing", state == ship.STATE_FIXING, state)
        check("the second continues on it", env2 == {"BUILD_BRANCH": "agent/build-1700000999"}, env2)
        gh.script("pr create", {"out": "https://github.test/pull/2\n", "err": "", "code": 0})
        state = finish_issue(w, {"widget.py": "fixed twice\n"})
    marker = ship.read_marker(w.root)
    check("one PR for the round", state == ship.STATE_AWAITING_CHECKS and marker["pr_number"] == "2", marker.get("pr_number"))
    notice = ship.pending_offer(w.root)
    check("and the wording is about main, not a PR",
          notice and "fixed for `main`" in notice, notice)


# =============================================================================
# BUILD EVENTS
# =============================================================================

def test_each_issue_reports_when_it_starts_and_how_it_ended():
    with FakeGh() as gh:
        w, _ = queued(gh)
        finish_issue(w, {"Backend/src/routes/attestations.ts": "fixed\n"})
        ship.next_fix_request(w.root)
        finish_issue(w, {"Backend/src/routes/attestations.ts": "half done\n"}, passed=False)
    shown = ship.unseen_events(w.root)
    check("the round's plan", "Fix round 1 planned: 4 issue(s)" in shown, shown)
    check("issue 1 starting", "Issue 1 of 4 started" in shown, shown)
    check("issue 1's outcome and commit", "Issue 1 of 4 fixed (`" in shown, shown)
    check("issue 2 starting", "Issue 2 of 4 started" in shown, shown)
    check("issue 2 not fixed, with where its edits went",
          "Issue 2 of 4 not fixed" in shown and "ci_issue_2.diff" in shown, shown)
    check("in the order they happened",
          shown.index("Issue 1 of 4 started") < shown.index("Issue 1 of 4 fixed")
          < shown.index("Issue 2 of 4 started"), shown)


def test_events_are_shown_once():
    w = Workspace()
    ship.record_event(w.root, "first")
    ship.record_event(w.root, "second")
    once = ship.unseen_events(w.root)
    check("both shown", "first" in once and "second" in once, once)
    check("then nothing", ship.unseen_events(w.root) == "")
    ship.record_event(w.root, "third")
    again = ship.unseen_events(w.root)
    check("only what is new", "third" in again and "first" not in again, again)
    check("status still lists recent activity", "first" in ship.recent_events(w.root))


def test_a_long_gap_is_summarised_not_dumped():
    w = Workspace()
    for n in range(40):
        ship.record_event(w.root, f"event {n}")
    shown = ship.unseen_events(w.root)
    check("the latest are listed", "event 39" in shown and "event 25" in shown, shown)
    check("older ones are counted", "…25 earlier" in shown and "event 24" not in shown, shown)


def test_a_log_failed_step_labelled_by_its_command_gets_its_real_name():
    """gh labels an in_progress step's --log-failed lines with the `Run ...` header."""
    log = step_log("backend", "Run npm run test:coverage", "npm run test:coverage",
                   [" FAIL  test/a.test.ts > x", "AssertionError: expected 1 to be 2"])
    with FakeGh() as gh:
        w = shipped(gh)
        gh.script("pr view", pr_view(w.head(), [triage_check("ci", "backend", 41, 124)]))
        gh.script("run view 41 --job 124 --log-failed", {"out": log, "err": "", "code": 0})
        gh.script("run view 41 --json", {"jobs": [{"databaseId": 124, "name": "backend", "conclusion": "failure",
                                                   "steps": [{"name": "Backend test suite", "conclusion": ""}]}]})
        ship.advance(w.root)
    step = ship.read_marker(w.root)["failure"]["causes"][0]["steps"][0]
    check("named as the API names it", step["step"] == "Backend test suite", step["step"])


def test_a_step_the_api_left_in_progress_is_read_from_the_full_log():
    """
    The shape of a real run: the job failed, its test step still says
    in_progress, so --log-failed prints nothing.
    """
    full_log = "\n".join(f"2026-10-30T17:3{i % 10}:00.0Z {line}" for i, line in enumerate([
        "##[group]Run npm ci", "npm ci", "##[endgroup]", "added 900 packages",
        "##[group]Run npm run test:coverage", "npm run test:coverage", "##[endgroup]",
        " FAIL  test/policy-notices.test.ts > TC1: returns correct counts",
        "AssertionError: expected 2 to be +0 // Object.is equality",
        " FAIL  test/employer-verification-recipient.test.ts > AC10b",
        "AssertionError: expected 200 to be 409 // Object.is equality",
        " Test Files  2 failed | 173 passed (175)",
        "##[error]Process completed with exit code 1.",
        "##[group]Run actions/upload-artifact@v4", "uploading", "##[endgroup]",
    ])) + "\n"
    with FakeGh() as gh:
        w = shipped(gh)
        gh.script("pr view", pr_view(w.head(), [triage_check("ci", "backend", 41, 124)]))
        gh.script("run view 41 --job 124 --log-failed", {"out": "", "err": "", "code": 0})
        gh.script("api repos/{owner}/{repo}/actions/jobs/124/logs", {"out": full_log, "err": "", "code": 0})
        gh.script("run view 41 --json", {"jobs": [{"databaseId": 124, "name": "backend", "conclusion": "failure",
                                                   "steps": [{"name": "Install dependencies", "conclusion": "success"},
                                                             {"name": "Backend test suite", "conclusion": ""},
                                                             {"name": "Upload coverage report", "conclusion": ""}]}]})
        ship.advance(w.root)
        ship.ci_fix_request(w.root, include_preexisting=True)
    step = ship.read_marker(w.root)["failure"]["causes"][0]["steps"][0]
    check("the step is named as GitHub names it", step["step"] == "Backend test suite", step["step"])
    check("its command is recovered", step["command"] == "npm run test:coverage", step["command"])
    check("its failing tests are recovered",
          set(step["test_files"]) == {"test/policy-notices.test.ts",
                                      "test/employer-verification-recipient.test.ts"}, step.get("test_files"))
    issues = ship.read_marker(w.root)["fix"]["issues"]
    check("one issue per failing test file", len(issues) == 2, [i["title"] for i in issues])


def test_a_job_github_never_started_is_the_ci_environment():
    """veriform-ui PR #293, 2026-11-20: Actions billing blocked every job. No
    step ran and there was no log, so the five failures were judged the code's
    and fix builds were sent after them."""
    billing = ("The job was not started because recent account payments have failed or "
               "your spending limit needs to be increased.")
    real_gh = ship._gh

    def fake_gh(root, *args):
        if args[:2] == ("run", "view"):
            return 1, "", "log not found"
        if args and args[0] == "api" and args[1].endswith("/annotations"):
            return 0, billing + "\n", ""
        return 1, "", "not stubbed"
    ship._gh = fake_gh
    try:
        check_ = {"name": "ci / backend", "workflow": "ci",
                  "url": "https://github.com/o/r/actions/runs/44739637782/job/136299724788"}
        causes = ship._check_causes("/nonexistent", [check_])
    finally:
        ship._gh = real_gh
    steps = causes[0]["steps"]
    check("annotation becomes the job's step", steps and steps[0]["errors"] == [billing], steps)
    origin = ship._step_origin("ci", "ci / backend", steps[0], set(), {"ci"}) if steps else ""
    check("classified as the CI environment", origin == ship.ORIGIN_ENVIRONMENT, origin)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        print(f"\n{t.__name__}")
        try:
            t()
        except Exception:
            import traceback
            traceback.print_exc()
            FAILURES.append(t.__name__)
    print("\n" + ("-" * 60))
    print("FAILED:" if FAILURES else "ALL PASSED", len(FAILURES) or "")
    for f in FAILURES:
        print("  -", f)
    sys.exit(1 if FAILURES else 0)
