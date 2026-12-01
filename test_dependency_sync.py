#!/usr/bin/env python3
"""
A build installs what its lockfiles say before the agent works and before the
test gate, as CI does with `npm ci`.

Nothing in a build used to install anything. The first CI-fix build for
veriform-ui PR #369 merged main (which had added `d3-hierarchy`) and then failed
its test gate on 26 suites that could not import it, with every one of the 918
tests that ran passing. The agent was handed that as code to fix.

Covers distill.stale_installs, which decides, and entrypoint.sh's
sync_dependencies, run for real against a temp workspace with a stub `npm`.

Run:  python3 test_dependency_sync.py
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile

os.environ.setdefault("EXPERT_CTX", "131072")

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRYPOINT = os.path.join(HERE, "cline-builder", "entrypoint.sh")
DISTILL = os.path.join(HERE, "cline-builder", "distill.py")

_spec = importlib.util.spec_from_file_location("distill", DISTILL)
distill = importlib.util.module_from_spec(_spec)
sys.modules["distill"] = distill
_spec.loader.exec_module(distill)


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(data if isinstance(data, str) else json.dumps(data))


def _package(root, rel="", locked=None, installed=None):
    """An npm package at root/rel: `locked` goes in the lockfile, `installed` on disk."""
    base = os.path.join(root, rel) if rel else root
    _write(os.path.join(base, "package.json"), {"name": rel or "app"})
    packages = {"": {"name": rel or "app"}}
    for key, entry in (locked or {}).items():
        packages[f"node_modules/{key}"] = entry
    _write(os.path.join(base, "package-lock.json"), {"lockfileVersion": 3, "packages": packages})
    for key, version in (installed or {}).items():
        _write(os.path.join(base, "node_modules", *key.split("/"), "package.json"),
               {"name": key.split("node_modules/")[-1], "version": version})


# ---------------------------------------------------------------------------
# distill.stale_installs
# ---------------------------------------------------------------------------

def test_an_installed_tree_is_not_stale():
    with tempfile.TemporaryDirectory() as root:
        _package(root, locked={"react": {"version": "19.0.0"}}, installed={"react": "19.0.0"})
        assert distill.stale_installs(root) == []


def test_a_package_the_base_added_is_found_missing():
    """The PR #369 case: main's lockfile gained d3-hierarchy; node_modules did not."""
    with tempfile.TemporaryDirectory() as root:
        _package(root, locked={"react": {"version": "19.0.0"}, "d3-hierarchy": {"version": "3.1.2"}},
                 installed={"react": "19.0.0"})
        assert distill.stale_installs(root) == [(".", "d3-hierarchy")]


def test_a_different_installed_version_is_stale():
    with tempfile.TemporaryDirectory() as root:
        _package(root, locked={"zod": {"version": "4.1.0"}}, installed={"zod": "3.23.8"})
        assert distill.stale_installs(root) == [(".", "zod")]


def test_a_nested_dependency_is_checked_where_npm_puts_it():
    with tempfile.TemporaryDirectory() as root:
        locked = {"a": {"version": "1.0.0"}, "a/node_modules/b": {"version": "2.0.0"}}
        _package(root, locked=locked, installed={"a": "1.0.0", "a/node_modules/b": "2.0.0"})
        assert distill.stale_installs(root) == []
        _package(root, locked=locked, installed={"a": "1.0.0", "a/node_modules/b": "1.0.0"})
        assert distill.stale_installs(root) == [(".", "a/node_modules/b")]


def test_optional_and_other_platform_packages_may_be_absent():
    """esbuild ships a binary per OS; npm installs only this machine's."""
    with tempfile.TemporaryDirectory() as root:
        _package(root, installed={"esbuild": "0.25.0"}, locked={
            "esbuild": {"version": "0.25.0"},
            "@esbuild/darwin-arm64": {"version": "0.25.0", "optional": True, "os": ["darwin"]},
            "@rollup/rollup-win32-x64-msvc": {"version": "4.0.0", "cpu": ["x64"]},
            "fsevents": {"version": "2.3.3", "optional": True},
        })
        assert distill.stale_installs(root) == []


def test_a_sibling_package_is_checked_on_its_own():
    """veriform-ui's API is Backend/, with its own lockfile and its own `npm ci` in CI."""
    with tempfile.TemporaryDirectory() as root:
        _package(root, locked={"react": {"version": "19.0.0"}}, installed={"react": "19.0.0"})
        _package(root, "Backend", locked={"drizzle-orm": {"version": "0.40.0"}})
        assert distill.stale_installs(root) == [("Backend", "drizzle-orm")]


def test_a_package_without_a_lockfile_is_left_alone():
    """No lockfile means `npm ci` cannot run, and CI is not installing it that way either."""
    with tempfile.TemporaryDirectory() as root:
        _write(os.path.join(root, "package.json"), {"name": "app", "dependencies": {"react": "^19"}})
        _write(os.path.join(root, "node_modules", "skipped", "package-lock.json"), {"packages": {}})
        assert distill.stale_installs(root) == []


def test_a_linked_package_only_has_to_exist():
    with tempfile.TemporaryDirectory() as root:
        _package(root, locked={"shared": {"link": True, "resolved": "../shared"}})
        assert distill.stale_installs(root) == [(".", "shared")]
        os.makedirs(os.path.join(root, "node_modules", "shared"))
        assert distill.stale_installs(root) == []


def test_cli_prints_one_tab_separated_line_per_package():
    with tempfile.TemporaryDirectory() as root:
        _package(root, locked={"d3-hierarchy": {"version": "3.1.2"}})
        _package(root, "Backend", locked={"pg": {"version": "8.13.0"}})
        out = subprocess.run([sys.executable, DISTILL, "--stale-installs", root],
                             capture_output=True, text=True, check=True).stdout
        assert out.splitlines() == [".\td3-hierarchy", "Backend\tpg"], out


# ---------------------------------------------------------------------------
# entrypoint.sh sync_dependencies, run for real
# ---------------------------------------------------------------------------

# A stand-in for npm: records where `npm ci` ran, then installs what the
# lockfile names - or fails, when the workspace says it should.
_FAKE_NPM = r"""#!/bin/bash
echo "$(pwd) $*" >> "$NPM_CALLS"
[ -f "$NPM_FAIL" ] && { echo "npm error network ETIMEDOUT"; exit 1; }
python3 - <<'EOF'
import json, os
packages = json.load(open("package-lock.json"))["packages"]
for key, entry in packages.items():
    if key.startswith("node_modules/") and not entry.get("optional"):
        os.makedirs(key, exist_ok=True)
        json.dump({"version": entry.get("version")}, open(os.path.join(key, "package.json"), "w"))
EOF
"""


def _sync_function():
    src = open(ENTRYPOINT, encoding="utf-8").read()
    match = re.search(r"^sync_dependencies\(\) \{.*?^\}", src, re.S | re.M)
    assert match, "sync_dependencies() not found in entrypoint.sh"
    return match.group(0)


def _run_sync(root, fail=False):
    bindir = os.path.join(root, ".bin")
    _write(os.path.join(bindir, "npm"), _FAKE_NPM)
    os.chmod(os.path.join(bindir, "npm"), 0o755)
    os.makedirs(os.path.join(root, ".cline_logs"), exist_ok=True)
    calls, events, fail_flag = (os.path.join(root, n) for n in (".npm_calls", ".events", ".npm_fail"))
    if fail:
        open(fail_flag, "w").close()
    body = (_sync_function().replace("/app/distill.py", DISTILL).replace("/workspace", root))
    script = "\n".join([
        "set -euo pipefail",
        "TEST_GATE_TIMEOUT=60",
        f'report_event() {{ echo "$1" >> "{events}"; }}',
        body,
        'sync_dependencies "start of iteration 1"',
        "echo survived",
    ])
    env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}", NPM_CALLS=calls, NPM_FAIL=fail_flag)
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)
    read = lambda p: open(p, encoding="utf-8").read() if os.path.exists(p) else ""
    return result, read(calls), read(events)


def test_sync_runs_npm_ci_only_where_node_modules_fell_behind():
    with tempfile.TemporaryDirectory() as root:
        _package(root, locked={"react": {"version": "19.0.0"}}, installed={"react": "19.0.0"})
        _package(root, "Backend", locked={"d3-hierarchy": {"version": "3.1.2"}})
        result, calls, events = _run_sync(root)
        assert result.returncode == 0 and "survived" in result.stdout, result.stderr
        assert calls.splitlines() == [f"{os.path.join(root, 'Backend')} ci --no-audit --no-fund"], calls
        assert "Installed `Backend` dependencies with `npm ci`" in events, events
        assert "d3-hierarchy" in events
        assert distill.stale_installs(root) == []


def test_sync_does_nothing_when_every_tree_is_installed():
    with tempfile.TemporaryDirectory() as root:
        _package(root, locked={"react": {"version": "19.0.0"}}, installed={"react": "19.0.0"})
        result, calls, events = _run_sync(root)
        assert result.returncode == 0 and "survived" in result.stdout, result.stderr
        assert calls == "" and events == ""


def test_a_failed_install_is_reported_and_the_build_goes_on():
    """The gate that follows shows what is missing; a dead build would show nothing."""
    with tempfile.TemporaryDirectory() as root:
        _package(root, locked={"d3-hierarchy": {"version": "3.1.2"}})
        result, calls, events = _run_sync(root, fail=True)
        assert result.returncode == 0 and "survived" in result.stdout, result.stderr
        assert calls.strip() == f"{root} ci --no-audit --no-fund", calls
        assert "`npm ci` in `.` exited 1" in events, events
        assert "ETIMEDOUT" in result.stdout


def test_sync_runs_before_each_iteration_and_before_the_gate():
    src = open(ENTRYPOINT, encoding="utf-8").read()
    gate = re.search(r"^run_test_gate\(\) \{.*?^\}", src, re.S | re.M).group(0)
    assert gate.index("sync_dependencies") < gate.index("TEST_GATE_PREPARE"), \
        "the gate's database reset runs node scripts that need the installed tree"
    loop = src[src.index("while [ $ITERATION -lt $MAX_ITERATIONS ]"):]
    assert loop.index("sync_dependencies") < loop.index("--- Build Phase ---")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failures = []
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
        except Exception as e:  # noqa: BLE001 - a crash is a failure, keep going
            failures.append(test.__name__)
            print(f"  FAIL  {test.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - len(failures)}/{len(tests)} passed")
    sys.exit(1 if failures else 0)
