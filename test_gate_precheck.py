"""
The builder's test-gate pre-check runs the static steps CI runs.

The failure this exists for: the veriform-ui gate ran `npm run lint` alone,
while CI also typechecks the frontend and the backend and checks that every
route has a test. Three builds in one Story passed the gate, shipped, and then
failed CI on exactly those steps, each at the price of a CI fix round.

Run: python3 test_gate_precheck.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COMPOSE = os.path.join(HERE, "docker-compose.ephemeral-veriform.yml")

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name} {detail}")
        FAILURES.append(name)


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
