#!/usr/bin/env bash
# The browser half of veriform-ui's CI, as the test gate's last step.
#
# Run by entrypoint.sh (TEST_GATE_E2E) after the main suite passes, inside a
# build that uses docker-compose.ephemeral-veriform.yml. It is .github/workflows/
# ui.yml's `verify` job, step for step, against this container's own Postgres:
#
#   harness typecheck -> harness unit tests -> migrate veriform_uitest ->
#   start the UI-test stack (API :8090, web :5174) -> install Chromium ->
#   warm the dev server -> verify checks (no LLM) -> `npm run e2e`
#
# WHY: the gate ran the unit suites and lint while CI also drove the app in a
# browser. A build that changed what a pipeline-card drag does passed every
# gate, shipped, and failed CI's "moving a card persists the stage" journey;
# the fix round that followed cost a CI round trip the gate could have saved.
#
# Exit status is the gate's verdict:
#   0  every step passed
#   1  a step CI runs failed on this code (the next iteration gets the log)
#   3  the environment could not run the journeys (no browser, a port taken,
#      a dependency install that failed): reported and skipped, never a pass
set -uo pipefail
cd /workspace || exit 3

export UI_TEST_DATABASE_URL=postgres://vif:vif@localhost:5432/veriform_uitest
export FRONTEND_URL=http://localhost:5174
export PLAYWRIGHT_BROWSERS_PATH=${PLAYWRIGHT_BROWSERS_PATH:-/ms-playwright}
STACK_LOG=/workspace/.cline_logs/e2e_stack.log
STACK_PID=""

step() { echo; echo "── $* ──"; }
env_fault() { echo; echo "E2E ENVIRONMENT: $*"; exit 3; }
code_fault() { echo; echo "E2E FAILED: $*"; exit 1; }

stop_stack() {
    if [ -n "$STACK_PID" ]; then
        # The stack runs in its own session: `concurrently` -> npm -> node/vite.
        kill -TERM -- "-$STACK_PID" 2>/dev/null || true
        sleep 2
        kill -KILL -- "-$STACK_PID" 2>/dev/null || true
    fi
}
trap stop_stack EXIT

up() { curl -fsS -o /dev/null --max-time 2 "$1" 2>/dev/null; }

[ -d UI_testing ] || { echo "No UI_testing/ in this project: no browser journeys to run."; exit 0; }

if [ ! -d UI_testing/node_modules ]; then
    step "Install UI_testing dependencies (npm ci, as CI does)"
    (cd UI_testing && npm ci --no-audit --no-fund) || env_fault "npm ci in UI_testing failed"
fi

step "Harness typecheck"
(cd UI_testing && npx tsc --noEmit -p .) || code_fault "UI_testing typecheck"

step "Harness unit tests"
(cd UI_testing && npm test --silent) || code_fault "UI_testing unit tests"

step "Migrate the UI-test database"
MIGRATION_DATABASE_URL=$UI_TEST_DATABASE_URL DATABASE_URL=$UI_TEST_DATABASE_URL \
    npm --prefix Backend run db:migrate --silent || code_fault "migrations failed on veriform_uitest"

step "Start the UI-test stack (API :8090, web :5174)"
if up http://localhost:8090/healthz || up http://localhost:5174/; then
    env_fault "port 8090 or 5174 is already serving - something the build started is still running"
fi
setsid npm run uitest:stack > "$STACK_LOG" 2>&1 < /dev/null &
STACK_PID=$!
for i in $(seq 1 120); do
    if up http://localhost:8090/healthz && up http://localhost:5174/; then
        echo "stack up after ${i}s"
        break
    fi
    if ! kill -0 "$STACK_PID" 2>/dev/null; then
        tail -n 40 "$STACK_LOG"
        grep -qiE "EADDRINUSE|address already in use" "$STACK_LOG" \
            && env_fault "a stack port was taken"
        code_fault "the UI-test stack exited before it came up (see the log above)"
    fi
    sleep 1
done
if ! (up http://localhost:8090/healthz && up http://localhost:5174/); then
    tail -n 40 "$STACK_LOG"
    code_fault "the UI-test stack did not come up within 120s"
fi

step "Install Chromium (headless shell; cached in ${PLAYWRIGHT_BROWSERS_PATH})"
(cd UI_testing && npx playwright install --only-shell chromium) \
    || env_fault "could not install Playwright's Chromium"

step "Warm the dev server"
(cd UI_testing && npx tsx src/warm-dev-server.ts) || env_fault "the dev server did not warm up"

step "Verify checks (no LLM)"
(cd UI_testing && npx tsx src/runner.ts --verify-only) || code_fault "runner.ts --verify-only"

step "Browser journeys (e2e)"
(cd UI_testing && npm run e2e) || code_fault "npm run e2e"

echo
echo "E2E PASSED: every step of CI's ui / verify job"
exit 0
