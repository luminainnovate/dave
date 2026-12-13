"""
Behaviour tests for architect.md R22: a design quotes the existing code it
relies on, and the quote is checked against the workspace.

The failure these exist for: a design linked a recruiter to
`/p/{users.share_token}`, stating that this was the candidate's public profile
page. That route had resolved tokens from the `shares` table for months; the
name `share_token` still suggested otherwise. Every gate passed - the tests
asserted the URL string - and the link 404'd for every real user.

The checker and the correction loop are imported from distill.py and run
against a temp workspace, with `call_llm` replaced by a scripted stand-in.
The orchestrator's gates are checked against the real module.

Run: python3 test_design_reliance.py
"""
import importlib.util
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DISTILL = os.path.join(HERE, "cline-builder", "distill.py")
ARCHITECT_PROMPT = os.path.join(HERE, "cline-builder", "prompts", "architect.md")

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name} {detail}")
        FAILURES.append(name)


def _distill():
    spec = importlib.util.spec_from_file_location("distill_reliance_under_test", DISTILL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["distill_reliance_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


d = _distill()
d.update_status = lambda status: None

ROUTE = """import { shares } from "../db/schema.js";

export async function publicProfileRoutes(app) {
  app.get("/p/:token", async (req) => {
    const token = parse(req.params.token);
    // Look up a LIVE link share by token.
    const [share] = await db
      .select()
      .from(shares)
      .where(and(eq(shares.token, token.data), eq(shares.audience, "link")))
      .limit(1);
    if (!share) throw notFound();
    return render(share);
  });
}
"""


class Workspace:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.write("Backend/src/routes/public-profile.ts", ROUTE)

    def write(self, rel, text):
        full = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as f:
            f.write(text)


def design(*relies):
    return "\n".join(["# 0. Prior Art", *relies, "# 1. Business Goal", "- A recruiter opens it.",
                      "# 2. Directory Structure", "src/x.ts [MODIFIED]"]) + "\n"


TRUE_CITE = ('- RELIES: `Backend/src/routes/public-profile.ts`:8 '
             '"select() .from(shares) .where(and(eq(shares.token, token.data)" '
             '— /p/:token resolves a live link share, not users.share_token.')
FALSE_CITE = ('- RELIES: `Backend/src/routes/public-profile.ts`:4 '
              '"where(eq(users.shareToken, token.data))" '
              '— /p/:token serves the profile for users.share_token.')


# ---------------------------------------------------------------------------
# Parsing and checking one citation
# ---------------------------------------------------------------------------

def test_parse_reads_path_line_quote_and_claim():
    rs = d.parse_reliances(design(TRUE_CITE, "- CALLERS: `a.ts` — sole call site"))
    check("one RELIES bullet found", len(rs) == 1, rs)
    r = rs[0]
    check("path", r.path == "Backend/src/routes/public-profile.ts", r)
    check("line", r.line == 8, r)
    check("quote", r.quote.startswith("select() .from(shares)"), r)
    check("claim", r.claim.startswith("/p/:token resolves"), r)
    plain = d.parse_reliances('- RELIES: src/a.ts:3 "const x = load(id) from cache" - x loads')
    check("backticks and an ascii dash are optional", len(plain) == 1 and plain[0].line == 3, plain)


def test_a_true_quote_at_its_line_passes_across_line_breaks_and_spacing():
    ws = Workspace()
    r = d.parse_reliances(design(TRUE_CITE))[0]
    check("passes", d.check_reliance(ws.root, r) == "", d.check_reliance(ws.root, r))


def test_the_kan_bug_is_caught_a_quote_the_file_does_not_contain():
    ws = Workspace()
    r = d.parse_reliances(design(FALSE_CITE))[0]
    reason = d.check_reliance(ws.root, r)
    check("fails", reason != "", reason)
    check("says the text is not in the file", "not in the file" in reason, reason)


def test_a_real_quote_at_the_wrong_line_passes_and_the_line_is_corrected():
    # Live case: a design quoted the toast text correctly and cited line 104; it
    # is on line 44. The source the architect sees carries no line numbers, so
    # refusing it cost three architect calls and a design attempt.
    ws = Workspace()
    ws.write("big.ts", "\n" * 43 + "send ? `Moved to ${stageLabel(next)} and emailed` : x,\n" + "\n" * 80)
    r = d.Reliance("big.ts", 104, "Moved to ${stageLabel(next)} and emailed", "")
    check("passes", d.check_reliance(ws.root, r) == "", d.check_reliance(ws.root, r))
    doc = design('- RELIES: `big.ts`:104 "Moved to ${stageLabel(next)} and emailed" — toast exists.')
    fixed = d.correct_reliance_lines(ws.root, doc)
    check("line rewritten to 44", '`big.ts`:44 "Moved to' in fixed, fixed)
    check("nothing else changed", fixed.replace(":44 ", ":104 ") == doc)
    check("a correct line is left alone", d.correct_reliance_lines(ws.root, design(TRUE_CITE))
          == design(TRUE_CITE))


def test_locate_quote_finds_a_quote_spanning_lines():
    lines = ["a", "    .select()", "    .from(shares)", "    .where(eq(shares.token, t))", "b"]
    got = d.locate_quote(lines, ".select() .from(shares) .where(eq")
    check("starts on line 2", got == 2, got)
    check("absent is None", d.locate_quote(lines, "users.shareToken eq token data") is None)


def test_a_one_line_quote_of_a_signature_split_across_lines_is_found():
    # A design for a roles ticket was refused for quoting
    # `export async function assignWorkspaceRole(app: FastifyInstance, args: {`
    # when the file breaks the line after `(`: joined, it read `( app`.
    lines = ["x", "export async function assignWorkspaceRole(",
             "  app: FastifyInstance,", "  args: {", "    tenantId: string;"]
    quote = "export async function assignWorkspaceRole(app: FastifyInstance, args: {"
    check("found on line 2", d.locate_quote(lines, quote) == 2, d.locate_quote(lines, quote))
    check("spacing inside punctuation ignored",
          d.locate_quote(["f( a , b )"], "f(a, b)") == 1)
    check("words stay apart", d.locate_quote(["return value;"], "returnvalue;") is None)


def test_a_sentence_from_a_wrapped_doc_comment_is_found():
    # A design was refused for quoting "a later subtask" where the file
    # wraps the comment after "later", so the join read "later * subtask".
    lines = ["/**", " * Wiring this into the job, applicant and interview routes is a later",
             " * subtask; nothing consumes it yet.", " */", "import x from 'y';"]
    quote = "Wiring this into the job, applicant and interview routes is a later subtask"
    check("found across a ` * ` break", d.locate_quote(lines, quote) == 2,
          d.locate_quote(lines, quote))
    check("found across a `//` break", d.locate_quote(
        ["// the gate reads the", "// required checks first"],
        "the gate reads the required checks first") == 1)
    check("a quote with the marker still found", d.locate_quote(
        lines, "* subtask; nothing consumes it yet.") == 3)
    check("the closing `*/` is not eaten", d.locate_quote(
        ["a = b */ c d e"], "a = b */ c d e") == 1)
    check("words still stay apart", d.locate_quote(
        [" * is a later", " * subtask"], "laters ubtask is") is None)


def test_a_quote_with_backslash_escaped_quotes_is_found():
    # The model wrote `relation: \"can_view_candidates\"` inside the bullet's
    # own double quotes; the file has no backslashes.
    lines = ["export const JOB_PERMISSIONS = {",
             '  viewApplicants: { capability: "viewCandidates", relation: "can_view_candidates" },']
    quote = 'viewApplicants: { capability: \\"viewCandidates\\", relation: \\"can_view_candidates\\" },'
    check("escaped quotes unescaped", d.locate_quote(lines, quote) == 2, d.locate_quote(lines, quote))
    check("a real escaped quote in a literal still matches as written", d.locate_quote(
        ['const s = "say \\"hi\\" to them";'], 'const s = "say \\"hi\\" to them";') == 1)
    ws = Workspace()
    path = os.path.join(ws.root, "esc.ts")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    doc = ('- RELIES: `esc.ts`:1 "viewApplicants: { capability: \\"viewCandidates\\", '
           'relation: \\"can_view_candidates\\" }," — permission to relation.')
    rel = d.parse_reliances(doc)
    check("the bullet parses", len(rel) == 1, rel)
    check("and passes the check", rel and d.check_reliance(ws.root, rel[0]) == "",
          rel and d.check_reliance(ws.root, rel[0]))


def test_missing_file_absent_and_too_short_quotes_fail():
    ws = Workspace()
    check("no such file", "no such file" in d.check_reliance(
        ws.root, d.Reliance("nope.ts", 1, "a b c d e", "")))
    check("absent quote at a line past the end", "not in the file" in d.check_reliance(
        ws.root, d.Reliance("Backend/src/routes/public-profile.ts", 999,
                            "users shareToken eq token", "")))
    check("a two-word quote proves nothing", "fewer than" in d.check_reliance(
        ws.root, d.Reliance("Backend/src/routes/public-profile.ts", 6, "from(shares)", "")))


# ---------------------------------------------------------------------------
# The correction loop
# ---------------------------------------------------------------------------

def _scripted(answers):
    calls = []

    def fake_call_llm(client, model_config, prompt, user_content, prior_context=""):
        calls.append(user_content)
        return answers.pop(0)
    return fake_call_llm, calls


def test_all_true_citations_cost_no_model_call():
    ws = Workspace()
    fake, calls = _scripted([])
    d.call_llm = fake
    doc = design(TRUE_CITE)
    out = d.verify_design_reliance(None, {}, "P", "REQ", "", doc, project_dir=ws.root)
    check("unchanged", out == doc)
    check("no re-run", calls == [])


def test_a_false_citation_is_rerun_with_the_file_and_the_reason_and_can_recover():
    ws = Workspace()
    fixed = design(TRUE_CITE)
    fake, calls = _scripted([fixed])
    d.call_llm = fake
    out = d.verify_design_reliance(None, {}, "P", "REQ", "", design(FALSE_CITE),
                                   project_dir=ws.root)
    check("the corrected design is returned", out == fixed, out[:200])
    check("not bannered", not d.is_unverified(out))
    check("one re-run", len(calls) == 1, len(calls))
    sent = calls[0] if calls else ""
    check("the re-run carries the original request", sent.startswith("REQ"), sent[:40])
    check("and the failed citation with its reason",
          "<RELIANCE_CHECK>" in sent and "not in the file" in sent, sent[:600])
    check("and the cited file's real source", "eq(shares.token, token.data)" in sent)


def test_a_design_that_keeps_citing_falsely_is_bannered_and_refused():
    ws = Workspace()
    fake, calls = _scripted([design(FALSE_CITE), design(FALSE_CITE)])
    d.call_llm = fake
    out = d.verify_design_reliance(None, {}, "P", "REQ", "", design(FALSE_CITE),
                                   project_dir=ws.root, rounds=2)
    check("two re-runs, then stop", len(calls) == 2, len(calls))
    check("bannered UNVERIFIED", out.startswith(d.UNCITED_MARKER), out[:120])
    check("is_unverified sees it", d.is_unverified(out))
    check("the banner names the failed citation",
          "public-profile.ts`:4" in out and "not in the file" in out, out[:600])
    check("the design is kept below the banner", FALSE_CITE in out)


def test_a_rerun_that_blocks_keeps_the_last_design_and_banners_it():
    ws = Workspace()
    fake, calls = _scripted(["# BLOCKED\n- need Backend/src/db/schema.ts::shares\n"])
    d.call_llm = fake
    out = d.verify_design_reliance(None, {}, "P", "REQ", "", design(FALSE_CITE),
                                   project_dir=ws.root)
    check("stopped after the block", len(calls) == 1)
    check("bannered", d.is_unverified(out))
    check("the last real design, not the block", "# BLOCKED" not in out and FALSE_CITE in out)


def test_blocked_and_already_bannered_results_are_left_alone():
    ws = Workspace()
    fake, calls = _scripted([])
    d.call_llm = fake
    blocked = "# BLOCKED\n- need `a.ts`\n"
    check("blocked untouched", d.verify_design_reliance(
        None, {}, "P", "REQ", "", blocked, project_dir=ws.root) == blocked)
    bannered = d.mark_uncited(design(FALSE_CITE), [], 2)
    check("bannered untouched", d.verify_design_reliance(
        None, {}, "P", "REQ", "", bannered, project_dir=ws.root) == bannered)
    check("no model calls", calls == [])


# ---------------------------------------------------------------------------
# Every gate refuses both banners
# ---------------------------------------------------------------------------

def test_both_banners_share_the_prefix_every_gate_tests():
    check("bugfix banner", d.UNVERIFIED_MARKER.startswith(d.UNVERIFIED_PREFIX))
    check("design banner", d.UNCITED_MARKER.startswith(d.UNVERIFIED_PREFIX))
    check("is_unverified on the bugfix banner", d.is_unverified(d.UNVERIFIED_MARKER + "\n\n# x"))
    src = open(DISTILL, encoding="utf-8").read()
    check("a saved bannered pass is re-run, not reused",
          "if is_unverified(content):" in src)
    check("a full run stops on a bannered architect",
          'if is_unverified(results.get("architect", "")):' in src)
    check("the architect pass is checked after its blocker rounds",
          re.search(r'if pass_key == "architect":\n\s+# Every existing behaviour.*?\n\s+result = '
                    r'verify_design_reliance\(', src, re.S) is not None)
    check("a re-plan that cannot cite is discarded",
          "Re-planned architect relies on code that does not" in src)


def test_orchestrator_gates_recognise_the_design_banner():
    src = open(os.path.join(HERE, "orchestrator.py"), encoding="utf-8").read()
    m_prefix = re.search(r'^UNVERIFIED_PREFIX = "(.+)"$', src, re.M)
    check("the orchestrator's prefix matches distill's",
          m_prefix is not None and m_prefix.group(1) == d.UNVERIFIED_PREFIX)
    check("the orchestrator's design banner matches distill's",
          'UNCITED_MARKER = f"{UNVERIFIED_PREFIX} the design relies on code that does not say '
          'what it claims"' in src)
    check("the Jira design gate refuses any banner",
          "if not document or _is_unverified(document):" in src)
    check("!approve refuses the design banner with its own reason",
          "Not approving a design built on unchecked claims" in src)
    check("no gate still tests the bugfix text alone", "UNVERIFIED_MARKER in " not in src)


def test_architect_prompt_carries_r22():
    text = open(ARCHITECT_PROMPT, encoding="utf-8").read()
    check("R22 present", "R22 RELIED-ON BEHAVIOUR IS QUOTED." in text)
    check("template bullet",
          '- RELIES: <path>:<line> "<4-12 words copied verbatim from that file>"' in text)
    check("the line is an estimate; the quote is checked",
          "it is corrected for you" in text and "the line only says where to look" in text)
    check("self-check", "quote you composed is not a quote: block (R22)." in text)
    example = d.parse_reliances(text[text.index("<example>"):])
    check("the example's RELIES bullet parses", len(example) == 1, example)
    check("section 0 cap raised for RELIES", "[max 12 bullets;" in text)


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
