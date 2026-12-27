"""
Behaviour tests for the documentation step: a merge goes green, Claude edits the
pages, Dave publishes them.

Real code, against a throwaway git repository and an in-memory Confluence that
stands in for `jira_auth.JiraAuth.request`. Claude is a function that edits the
folder, except where its command line and its failures are the thing under test.
"""
import asyncio
import os
import stat
import subprocess
import sys
import tempfile
import urllib.parse
from unittest import mock

os.environ.setdefault("LLAMACPP_BINARY", "/bin/true")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import confluence_client
import docs_writer
import orchestrator as orch
import ship

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name} {detail}")
        FAILURES.append(name)


def git(root, *args):
    return subprocess.run(["git", "-C", root, *args], check=True, capture_output=True,
                          text=True).stdout.strip()


class Project:
    """A repository with an origin, one commit on main."""

    def __init__(self):
        base = tempfile.mkdtemp(prefix="docs_test_")
        self.root = os.path.join(base, "work")
        origin = os.path.join(base, "origin.git")
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", origin], check=True)
        subprocess.run(["git", "init", "-q", "-b", "main", self.root], check=True)
        git(self.root, "config", "user.email", "t@example.com")
        git(self.root, "config", "user.name", "t")
        git(self.root, "remote", "add", "origin", origin)
        self.first = self.commit("app.py", "PORT = 1\n")

    def commit(self, name, text):
        with open(os.path.join(self.root, name), "w") as f:
            f.write(text)
        git(self.root, "add", "--", name)
        git(self.root, "commit", "-q", "-m", f"Change {name}")
        git(self.root, "push", "-q", "origin", "main")
        return git(self.root, "rev-parse", "HEAD")


class FakeConfluence:
    """Answers like the v2 API, two pages to a listing so paging is exercised."""
    site_url = "https://site.atlassian.net"

    def __init__(self):
        self.pages, self.writes = {}, []
        self.add("100", "Docs home", "1", "<p>home</p>")
        self.add("900", "Someone else's page", "1", "<p>not ours</p>")

    def add(self, pid, title, parent, body, version=1):
        self.pages[pid] = {"id": pid, "title": title, "spaceId": "7", "parentId": parent,
                           "version": {"number": version},
                           "body": {"storage": {"value": body}},
                           "_links": {"webui": f"/spaces/D/pages/{pid}"}}

    def body(self, pid):
        return self.pages[pid]["body"]["storage"]["value"]

    def request(self, method, path, body=None, product="jira"):
        assert product == "confluence", product
        url = urllib.parse.urlparse(path)
        pid = url.path.rsplit("/", 1)[-1]
        if method == "GET" and pid == "pages":
            at = int(urllib.parse.parse_qs(url.query).get("cursor", ["0"])[0])
            every = [{k: v for k, v in p.items() if k != "body"} for p in self.pages.values()]
            more = {"next": f"/wiki/api/v2/pages?cursor={at + 2}"} if at + 2 < len(every) else {}
            return 200, {"results": every[at:at + 2], "_links": more}
        if method == "GET":
            return (200, self.pages[pid]) if pid in self.pages else (
                404, {"errors": [{"title": "Not Found"}]})
        self.writes.append((method, body["title"]))
        if method == "POST":
            pid = str(1000 + len(self.pages))
            self.add(pid, body["title"], body["parentId"], body["body"]["value"])
        else:
            if body["version"]["number"] != self.pages[pid]["version"]["number"] + 1:
                return 409, {"errors": [{"title": "Version conflict"}]}
            self.add(pid, body["title"], self.pages[pid]["parentId"], body["body"]["value"],
                     body["version"]["number"])
        return 200, self.pages[pid]


def bound(site=None):
    project, site = Project(), site or FakeConfluence()
    client = confluence_client.ConfluenceClient(site)
    docs_writer.bind(project.root, client.page("100"))
    return project, site, client


def write(folder, name, text):
    with open(os.path.join(folder, "pages", name), "w") as f:
        f.write(text)


def new_page(folder, prompt):
    write(folder, "setup.xhtml", "<!-- title: App setup -->\n<h2>Port</h2><p>It is&nbsp;1.</p>")
    return "Wrote the setup page."


def run(project, client, writer, sha=None, **kw):
    docs_writer.queue(project.root, sha or git(project.root, "rev-parse", "HEAD"), **kw)
    return docs_writer.run(project.root, client, writer)


def test_first_run_writes_pages_under_the_bound_one():
    project, site, client = bound()
    seen = {}

    def writer(folder, prompt):
        seen.setdefault("prompt", prompt)
        seen.update(repo=os.listdir(os.path.join(folder, "repo")), folder=folder)
        return new_page(folder, prompt)
    text = run(project, client, writer)
    page = next(p for p in site.pages.values() if p["title"] == "App setup")
    check("created under the bound page", page["parentId"] == "100", page)
    check("the title line is not published", "<!--" not in site.body(page["id"]))
    check("the whole project is surveyed", "Survey the whole project" in seen["prompt"])
    check("from an export, not a checkout", seen["repo"] == ["app.py"], seen["repo"])
    check("the folder is gone afterwards", not os.path.exists(seen["folder"]))
    check("the reply links the page", f"/wiki/spaces/D/pages/{page['id']}" in text, text)
    check("the commit is recorded",
          docs_writer.read_state(project.root)["documented_sha"] == project.first)


def test_a_later_change_updates_the_page_in_place():
    project, site, client = bound()
    run(project, client, new_page)
    pid = next(k for k, p in site.pages.items() if p["title"] == "App setup")
    project.commit("app.py", "PORT = 2\n")
    seen = {}

    def writer(folder, prompt):
        seen.setdefault("prompt", prompt)
        with open(os.path.join(folder, "change.diff")) as f:
            seen["diff"] = f.read()
        path = os.path.join(folder, "pages", f"{pid}.xhtml")
        with open(path) as f:
            text = f.read()
        with open(path, "w") as f:
            f.write(text.replace("is&nbsp;1", "is&nbsp;2"))
        return ""
    site.writes.clear()
    run(project, client, writer)
    check("it is given the diff", "+PORT = 2" in seen["diff"], seen["diff"])
    check("and the commit", "Change app.py" in seen["prompt"], seen["prompt"])
    check("one update, nothing else", site.writes == [("PUT", "App setup")], site.writes)
    check("published", "is&nbsp;2" in site.body(pid), site.body(pid))


def test_pages_outside_the_bound_one_are_never_shown_or_written():
    project, site, client = bound()

    def writer(folder, prompt):
        shown.append(os.listdir(os.path.join(folder, "pages")))
        write(folder, "900.xhtml", "<!-- title: Someone else's page -->\n<p>taken over</p>")
        return ""
    shown = []
    run(project, client, writer)
    check("not in the folder", shown[0] == [], shown)
    check("their page is as it was", site.body("900") == "<p>not ours</p>")


def test_what_was_written_is_fact_checked_before_it_is_published():
    project, site, client = bound()
    site.add("200", "Untouched", "100", "<p>same</p>")
    prompts = []

    def writer(folder, prompt):
        prompts.append(prompt)
        check("nothing is published yet", site.writes == [], site.writes)
        claim = "Passwords are kept here." if len(prompts) == 1 else "Zitadel keeps passwords."
        write(folder, "auth.xhtml", f"<!-- title: Auth -->\n<p>{claim}</p>")
        return "First summary." if len(prompts) == 1 else "Second."
    text = run(project, client, writer)
    check("one extra pass", len(prompts) == 2, len(prompts))
    check("told which pages changed, and only those",
          "pages/auth.xhtml" in prompts[1] and "200.xhtml" not in prompts[1], prompts[1])
    page = next(p for p in site.pages.values() if p["title"] == "Auth")
    check("the corrected text is what is published",
          site.body(page["id"]) == "<p>Zitadel keeps passwords.</p>", site.body(page["id"]))
    check("the summary is the writer's", "First summary." in text and "Second." not in text, text)


def test_no_fact_check_when_nothing_changed():
    project, _site, client = bound()
    calls = []
    run(project, client, lambda *a: calls.append(1) or "")
    check("one pass", len(calls) == 1, calls)


def test_a_long_summary_ends_on_a_whole_sentence():
    text = docs_writer._shorten("One sentence here. " * 100)
    check("cut", len(text) <= docs_writer.MAX_SUMMARY_CHARS + 5, len(text))
    check("cleanly", text.endswith("here. […]"), text[-30:])


def test_a_page_confluence_would_refuse_goes_back_to_be_corrected():
    project, site, client = bound()
    prompts = []

    def writer(folder, prompt):
        prompts.append(prompt)
        body = "<p>open" if len(prompts) < 3 else "<p>closed</p>"
        write(folder, "a.xhtml", f"<!-- title: A -->\n{body}")
        return ""
    run(project, client, writer)
    check("asked again, naming the file and fault",
          len(prompts) == 3 and "pages/a.xhtml: not well-formed" in prompts[2], prompts[1:])
    check("the corrected page is published", site.writes == [("POST", "A")], site.writes)


def test_a_page_that_stays_bad_is_not_published_and_the_change_stays_owed():
    project, site, client = bound()

    def writer(folder, prompt):
        write(folder, "bad.xhtml", '<!-- title: Bad -->\n<ac:structured-macro ac:name="html"/>')
        write(folder, "good.xhtml", "<!-- title: Good -->\n<p>x</p>")
        return ""
    text = run(project, client, writer)
    check("only the good one", site.writes == [("POST", "Good")], site.writes)
    check("the user is told why", "macros that are not allowed: html" in text, text)
    check("not recorded as documented",
          not docs_writer.read_state(project.root)["documented_sha"])


def test_a_macro_a_person_added_stays_allowed_on_its_page():
    project, site, client = bound()
    macro = '<ac:structured-macro ac:name="jira"><ac:parameter ac:name="key">X</ac:parameter></ac:structured-macro>'
    site.add("200", "Plan", "100", macro)

    def writer(folder, prompt):
        write(folder, "200.xhtml", f"<!-- title: Plan -->\n{macro}<p>more</p>")
        return ""
    run(project, client, writer)
    check("published with the macro kept", site.body("200") == macro + "<p>more</p>",
          site.body("200"))


def test_an_edit_made_meanwhile_is_not_overwritten():
    project, site, client = bound()
    site.add("200", "Plan", "100", "<p>old</p>")

    def writer(folder, prompt):
        site.add("200", "Plan", "100", "<p>a person's words</p>", version=2)
        write(folder, "200.xhtml", "<!-- title: Plan -->\n<p>Claude's words</p>")
        return ""
    text = run(project, client, writer)
    check("the person's edit stands", site.body("200") == "<p>a person's words</p>")
    check("and the user is told", "someone edited it meanwhile" in text, text)


def test_an_untouched_page_is_not_republished():
    project, site, client = bound()
    site.add("200", "Tags -- and more", "100", "<p>a</p>\r\n<p>b</p>\n")
    text = run(project, client, lambda folder, prompt: "Nothing to change.")
    check("no writes", site.writes == [], site.writes)
    check("said so", "no page needed changing" in text, text)
    check("still counts as documented",
          docs_writer.read_state(project.root)["documented_sha"] == project.first)


def test_a_failed_run_is_covered_by_the_next():
    project, _site, client = bound()
    run(project, client, new_page)

    def broken(folder, prompt):
        raise docs_writer.DocsError("Claude is out.")
    project.commit("b.py", "b\n")
    text = run(project, client, broken)
    check("the failure is reported", "Claude is out." in text, text)
    project.commit("c.py", "c\n")
    seen = []
    run(project, client, lambda folder, prompt: seen.append(prompt) or "")
    check("the next run has both changes",
          "Change b.py" in seen[0] and "Change c.py" in seen[0], seen)


def test_an_older_commit_does_not_take_the_documentation_back():
    project, _site, client = bound()
    newer = project.commit("b.py", "b\n")
    run(project, client, new_page)
    called = []
    run(project, client, lambda *a: called.append(1) or "", sha=project.first)
    check("Claude is not run", not called)
    check("the newer commit stands",
          docs_writer.read_state(project.root)["documented_sha"] == newer)


def test_links_in_the_repository_are_not_exported():
    project, _site, client = bound()
    os.symlink("/etc/passwd", os.path.join(project.root, "leak"))
    git(project.root, "add", "leak")
    git(project.root, "commit", "-q", "-m", "link")
    seen = []
    run(project, client,
        lambda folder, prompt: seen.extend(os.listdir(os.path.join(folder, "repo"))) or "")
    check("only the real file", seen == ["app.py"], seen)


def fake_claude(script):
    path = os.path.join(tempfile.mkdtemp(prefix="fake_claude_"), "claude")
    with open(path, "w") as f:
        f.write("#!/bin/sh\n" + script)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
    return mock.patch.dict(os.environ, {"DOCS_CLAUDE_BIN": path, "DOCS_TIMEOUT_SECS": "1"})


def test_claude_can_write_only_the_pages():
    with fake_claude("exit 0"):
        command = docs_writer.claude_command("/tmp/x")
    check("no shell, no web",
          command[command.index("--tools") + 1] == "Read,Grep,Glob,Edit,Write", command)
    check("writes allowed in pages/ alone",
          command[command.index("--allowedTools") + 1] == "Edit(//tmp/x/pages/**)", command)
    check("everything else denied", command[command.index("--permission-mode") + 1] == "dontAsk")
    check("the home folder is off limits", command[-1].startswith("Read(//"), command[-1])


def test_claude_failures_are_explained():
    def outcome(script):
        with fake_claude(script):
            try:
                return docs_writer.run_claude(tempfile.mkdtemp(), "hi")
            except docs_writer.DocsError as e:
                return f"ERR {e}"
    good = outcome('cat >/dev/null; echo \'{"is_error":false,"result":"Done."}\'')
    check("the summary comes back", good == "Done.", good)
    out = outcome('echo \'{"is_error":true,"result":"Failed to authenticate"}\'; exit 1')
    check("a lost sign-in says how to sign in", "/login" in out, out)
    out = outcome("sleep 30")
    check("a stuck run is stopped", "after 1s" in out, out)


def test_the_ci_gate_queues_the_merged_commit():
    project, _site, _client = bound()
    marker = {"base": "main", "pr_number": 5}
    ship._integrated(project.root, marker, project.first, "")
    check("queued", docs_writer.read_state(project.root)["pending_sha"] == project.first)
    check("and announced", "documentation" in marker["notice"], marker["notice"])
    other, marker = Project(), {"base": "main"}
    ship._integrated(other.root, marker, other.first, "")
    check("an unbound project hears nothing of it", "documentation" not in marker["notice"])
    check("and queues nothing", not docs_writer.pending(other.root))


def test_the_watcher_runs_it_even_when_the_marker_is_already_spent():
    project, _site, _client = bound()
    docs_writer.queue(project.root, project.first)
    ran = []

    def fake_run(workspace):
        ran.append(workspace)
        docs_writer._update_state(workspace, pending_sha="")
        return "📚 done"

    async def go():
        with mock.patch.object(docs_writer, "run", fake_run):
            await orch._ci_watch(project.root)  # no marker: ship.advance answers ""
            await orch._docs_tasks[os.path.abspath(project.root)]
    asyncio.run(go())
    check("ran once", ran == [os.path.abspath(project.root)], ran)
    check("and the chat will hear", "📚 done" in ship.unseen_events(project.root))


def test_commands():
    project, site = Project(), FakeConfluence()
    client = confluence_client.ConfluenceClient(site)
    started = []

    def say(rest):
        with mock.patch.object(confluence_client, "ConfluenceClient", lambda: client), \
                mock.patch.object(orch, "_start_docs_if_due", started.append):
            return asyncio.run(orch._handle_docs_command(project.root, rest))
    check("nothing starts before a page is bound", "bind" in say("") and not started)
    check("a bad address is refused", "Which page" in say("bind nonsense"))
    check("a page that is not there is refused", "Not Found" in say("bind 555"))
    say("bind https://site.atlassian.net/wiki/spaces/D/pages/100/Docs+home")
    check("bound", docs_writer.read_state(project.root)["page_id"] == "100")
    say("")
    check("the default branch is queued",
          docs_writer.read_state(project.root)["pending_sha"] == project.first and started)
    say("off")
    check("off stops it", not docs_writer.pending(project.root))


def test_page_addresses():
    ident = confluence_client.page_id_from
    check("page", ident("https://s.atlassian.net/wiki/spaces/A/pages/42/T") == "42")
    check("editor", ident("https://s.atlassian.net/wiki/spaces/A/pages/edit-v2/42") == "42")
    check("old style", ident("https://s/wiki/pages/viewpage.action?pageId=42") == "42")
    check("space only", ident("https://s.atlassian.net/wiki/spaces/A/overview") == "")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"\n{name}")
            try:
                fn()
            except Exception:  # noqa: BLE001 - report every test, not just the first to crash
                import traceback
                traceback.print_exc()
                FAILURES.append(name)
    print("\n" + "-" * 60)
    print("FAILED:" if FAILURES else "ALL PASSED", len(FAILURES) or "")
    for f in FAILURES:
        print("  -", f)
    sys.exit(1 if FAILURES else 0)
