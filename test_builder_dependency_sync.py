"""
Behaviour tests for the builder's dependency sync and its test-gate pre-check.

The failure these exist for: a fix build merged `main`, which had added a
frontend dependency, into a workspace whose node_modules had not been
installed for weeks. Every import of the new package failed in the test gate,
though CI (which runs `npm ci`) would have passed, and the build spent an
iteration on it. Separately, the gate ran lint alone while CI also typechecks
and checks that every route has a test, so those failures were first met after
shipping, each at the price of a CI fix round.

`sync_dependencies` is extracted from entrypoint.sh and run for real against a
temp workspace, with /workspace rewritten to point at it and a fake `npm` on
PATH that records its calls. It is not reimplemented here.

Run: python3 test_builder_dependency_sync.py
"""
import hashlib
import os
import re
import stat
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRYPOINT = os.path.join(HERE, "cline-builder", "entrypoint.sh")
COMPOSE = os.path.join(HERE, "docker-compose.ephemeral-veriform.yml")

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


# A stand-in for npm: logs "<cwd> <args>" and behaves as FAKE_NPM says.
FAKE_NPM = """#!/usr/bin/env bash
echo "$PWD $*" >> "$NPM_LOG"
case "${FAKE_NPM:-ok}" in
  fail) echo "npm error network ETIMEDOUT" >&2; exit 1 ;;
  rewrite) echo '{"rewritten": true}' > package-lock.json ;;
esac
mkdir -p node_modules/newpkg
exit 0
"""


class Workspace:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.bin = os.path.join(self.root, ".bin")
        os.makedirs(self.bin)
        npm = os.path.join(self.bin, "npm")
        with open(npm, "w") as f:
            f.write(FAKE_NPM)
        os.chmod(npm, os.stat(npm).st_mode | stat.S_IEXEC)
        self.npm_log = os.path.join(self.root, ".npm.log")
        open(self.npm_log, "w").close()

    def path(self, rel):
        return os.path.join(self.root, rel)

    def package(self, rel, lock='{"lockfileVersion": 3}\n', installed=True):
        d = self.path(rel) if rel else self.root
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "package-lock.json"), "w") as f:
            f.write(lock)
        if installed:
            os.makedirs(os.path.join(d, "node_modules"), exist_ok=True)

    def stamp(self, rel, value):
        d = self.path(rel) if rel else self.root
        with open(os.path.join(d, "node_modules", ".dave-lock-sha256"), "w") as f:
            f.write(value + "\n")

    def read(self, rel):
        with open(self.path(rel)) as f:
            return f.read()

    def npm_calls(self):
        return [ln for ln in self.read(".npm.log").splitlines() if ln]

    def sync(self, mode="ok"):
        src = open(ENTRYPOINT, encoding="utf-8").read()
        fn = _extract(src, r"^sync_dependencies\(\) \{", r"^\}").replace("/workspace", self.root)
        script = (
            "set -euo pipefail\n"
            'report_event() { echo "EVENT: $1"; }\n'
            + fn + "\nsync_dependencies\necho SURVIVED\n"
        )
        env = {**os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}",
               "NPM_LOG": self.npm_log, "FAKE_NPM": mode}
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def test_unchanged_lockfile_runs_no_install():
    ws = Workspace()
    lock = '{"lockfileVersion": 3, "a": 1}\n'
    ws.package("", lock)
    ws.stamp("", sha(lock))
    r = ws.sync()
    check("exit 0", r.returncode == 0, r.stderr)
    check("npm not called", ws.npm_calls() == [], ws.npm_calls())
    check("no event", "EVENT" not in r.stdout, r.stdout)


def test_changed_lockfile_installs_and_stamps():
    # The eNPS-backend fix build's case: main's merge changed the root lockfile;
    # Backend's did not.
    ws = Workspace()
    root_lock = '{"lockfileVersion": 3, "d3-hierarchy": "3.1.2"}\n'
    ws.package("", root_lock)
    ws.stamp("", sha('{"lockfileVersion": 3}\n'))
    backend_lock = '{"lockfileVersion": 3, "backend": 1}\n'
    ws.package("Backend", backend_lock)
    ws.stamp("Backend", sha(backend_lock))
    r = ws.sync()
    check("exit 0", r.returncode == 0, r.stderr)
    calls = ws.npm_calls()
    check("npm install ran once, in the root", len(calls) == 1 and calls[0].startswith(ws.root + " install"),
          calls)
    check("not in Backend", not any("/Backend" in c for c in calls), calls)
    check("the stamp now matches the lockfile",
          ws.read("node_modules/.dave-lock-sha256").strip() == sha(root_lock))
    check("an event names the package", "EVENT: 📦 Dependencies installed in `.`" in r.stdout, r.stdout)
    r2 = ws.sync()
    check("a second sync is a no-op", len(ws.npm_calls()) == 1, ws.npm_calls())


def test_missing_stamp_counts_as_changed():
    # First run after this change lands: no stamp anywhere yet.
    ws = Workspace()
    ws.package("Backend")
    r = ws.sync()
    check("exit 0", r.returncode == 0, r.stderr)
    check("installed in Backend", any(c.startswith(ws.path("Backend") + " install")
                                      for c in ws.npm_calls()), ws.npm_calls())
    check("event label is the folder", "`Backend`" in r.stdout, r.stdout)


def test_package_never_installed_is_left_alone():
    ws = Workspace()
    ws.package("UI_testing", installed=False)
    r = ws.sync()
    check("exit 0", r.returncode == 0, r.stderr)
    check("npm not called", ws.npm_calls() == [], ws.npm_calls())
    check("no node_modules created", not os.path.exists(ws.path("UI_testing/node_modules")))


def test_rewritten_lockfile_is_restored():
    ws = Workspace()
    lock = '{"lockfileVersion": 3, "committed": true}\n'
    ws.package("", lock)
    r = ws.sync(mode="rewrite")
    check("exit 0", r.returncode == 0, r.stderr)
    check("the committed lockfile is back", ws.read("package-lock.json") == lock,
          ws.read("package-lock.json"))
    check("stamped with the committed lockfile's hash",
          ws.read("node_modules/.dave-lock-sha256").strip() == sha(lock))


def test_failed_install_is_reported_and_not_fatal():
    ws = Workspace()
    lock = '{"lockfileVersion": 3}\n'
    ws.package("", lock)
    r = ws.sync(mode="fail")
    check("exit 0 under set -e", r.returncode == 0, r.stderr)
    check("the build carries on", "SURVIVED" in r.stdout, r.stdout)
    check("the failure is reported", "Could not install dependencies in `.` (npm exit 1)" in r.stdout,
          r.stdout)
    check("npm's error is shown", "ETIMEDOUT" in r.stdout, r.stdout)
    check("no stamp, so the next sync retries",
          not os.path.exists(ws.path("node_modules/.dave-lock-sha256")))
    check("the lockfile is untouched", ws.read("package-lock.json") == lock)


def test_sync_runs_at_each_iteration_and_before_the_gate():
    src = open(ENTRYPOINT, encoding="utf-8").read()
    gate = _extract(src, r"^run_test_gate\(\) \{", r"^\}")
    check("the gate syncs before preparing",
          0 <= gate.find("sync_dependencies") < gate.find("TEST_GATE_PREPARE"))
    check("each iteration syncs",
          re.search(r'Iteration \$\{ITERATION\}/\$\{MAX_ITERATIONS\} started\."\n\s+sync_dependencies',
                    src) is not None)


def test_gate_precheck_mirrors_ci_static_steps():
    compose = open(COMPOSE, encoding="utf-8").read()
    m = re.search(r"^\s+- TEST_GATE_PRECHECK=(.+)$", compose, re.M)
    check("TEST_GATE_PRECHECK is set", m is not None)
    pre = m.group(1) if m else ""
    for step in ("npm run lint", "npm run typecheck",
                 "npm --prefix Backend run typecheck",
                 "npm --prefix Backend run check:route-tests"):
        check(f"pre-check runs `{step}`", step in pre, pre)
    check("steps are chained with &&, so any failure fails the pre-check",
          "||" not in pre and ";" not in pre and pre.count("&&") == 3, pre)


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
