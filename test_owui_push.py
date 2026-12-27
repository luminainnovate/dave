"""
Behaviour tests for writing a build's question straight into its Open WebUI
chat (owui_push.py), instead of leaving it above the next reply.

Open WebUI is faked: an httpx client whose GET returns a chat and whose POSTs
are recorded.

Run: python3 test_owui_push.py
"""
import asyncio
import importlib.util
import os
import sys
import tempfile
from unittest import mock

os.environ.setdefault("LLAMACPP_BINARY", "/bin/true")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import owui
import owui_push
import ship

FAILURES = []
ENV = {"OPENWEBUI_URL": "http://pi:3000/", "OPENWEBUI_API_KEY": "sk-test"}


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name} {detail}")
        FAILURES.append(name)


class Resp:
    def __init__(self, data=None, status=200):
        self._data, self.status_code = data or {}, status

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeOpenWebUI:
    def __init__(self, current=None, get_status=200, post_status=200, event_fails=False,
                 wants_wrapped=False):
        current = current or {"id": "a1", "role": "assistant", "done": True}
        self.chat = {"chat": {"models": ["dave"], "history": {
            "currentId": current["id"], "messages": {current["id"]: current}}}}
        self.get_status, self.post_status, self.event_fails = get_status, post_status, event_fails
        self.wants_wrapped = wants_wrapped
        self.gets, self.posts = [], []

    async def get(self, url, headers=None, timeout=None):
        self.gets.append((url, headers))
        return Resp(self.chat, self.get_status)

    async def post(self, url, headers=None, json=None, timeout=None):
        self.posts.append((url, headers, json))
        if url.endswith("/event") and self.event_fails:
            raise RuntimeError("socket down")
        if self.wants_wrapped and url.endswith("/messages") and "messages" not in json:
            return Resp({"detail": "Field required"}, 422)
        return Resp({}, self.post_status)


def workspace(chat="chat-123"):
    root = tempfile.mkdtemp()
    os.makedirs(os.path.join(root, ".cline_context"))
    if chat:
        owui_push.remember_chat(root, {owui.CHAT_ID_HEADER: chat})
    return root


def push(client, ws):
    with mock.patch.dict(os.environ, ENV):
        return asyncio.run(owui_push.push_unseen_events(client, ws))


def test_a_question_is_written_into_the_chat_and_tabs_reload():
    ws = workspace()
    ship.record_event(ws, "❓ **The build is asking a question.** 1. Leave it 2. Fix it")
    client = FakeOpenWebUI()
    check("pushed", push(client, ws) is True)
    check("read the chat to find where to attach",
          client.gets and client.gets[0][0] == "http://pi:3000/api/v1/chats/chat-123", client.gets)
    check("with the API key", client.gets and client.gets[0][1] == {"Authorization": "Bearer sk-test"})
    check("one message, then one reload", len(client.posts) == 2, client.posts)
    if len(client.posts) == 2:
        url, _, body = client.posts[0]
        check("added through the messages endpoint", url.endswith("/api/v1/chats/chat-123/messages"), url)
        (mid, msg), = body.items()
        check("an assistant reply under the current message",
              msg["role"] == "assistant" and msg["parentId"] == "a1" and msg["id"] == mid, msg)
        check("finished, from the chat's model", msg["done"] is True and msg["model"] == "dave", msg)
        check("carries the question", "asking a question" in msg["content"], msg["content"])
        url, _, body = client.posts[1]
        check("then tells open tabs to reload",
              url.endswith(f"/messages/{mid}/event") and body["type"] == "chat:reload", (url, body))
    check("and the next reply does not repeat it", ship.unseen_events(ws) == "")


def test_a_newer_open_webui_gets_the_message_in_the_shape_it_wants():
    ws = workspace()
    ship.record_event(ws, "❓ question")
    client = FakeOpenWebUI(wants_wrapped=True)
    check("pushed", push(client, ws) is True)
    bodies = [body for url, _, body in client.posts if url.endswith("/messages")]
    check("the bare map first, the wrapped one once refused",
          len(bodies) == 2 and "messages" not in bodies[0]
          and bodies[1] == {"messages": bodies[0]}, bodies)
    check("not repeated", ship.unseen_events(ws) == "")


def test_an_older_open_webui_is_never_sent_the_wrapped_map():
    ws = workspace()
    ship.record_event(ws, "❓ question")
    client = FakeOpenWebUI()
    push(client, ws)
    check("only the bare map", not any("messages" in body for _, _, body in client.posts),
          client.posts)


def test_the_key_can_come_from_a_file_read_at_push_time():
    keyfile = os.path.join(tempfile.mkdtemp(), "key")
    with open(keyfile, "w") as f:
        f.write("sk-file\n")
    env = {"OPENWEBUI_URL": "", "OPENWEBUI_API_KEY": "", "OPENWEBUI_API_KEY_FILE": keyfile}
    with mock.patch.dict(os.environ, env):
        check("key read from the file, URL defaults to this machine",
              owui_push._config() == ("http://localhost:3000", "sk-file"), owui_push._config())


def test_without_config_it_waits_for_the_next_reply():
    ws = workspace()
    ship.record_event(ws, "❓ question")
    client = FakeOpenWebUI()
    with mock.patch.dict(os.environ, {"OPENWEBUI_URL": "", "OPENWEBUI_API_KEY": "",
                                      "OPENWEBUI_API_KEY_FILE": "/nonexistent/key"}):
        pushed = asyncio.run(owui_push.push_unseen_events(client, ws))
    check("not pushed", pushed is False)
    check("no request made", not client.gets and not client.posts)
    check("still shown above the next reply", "question" in ship.unseen_events(ws))


def test_without_a_chat_id_it_waits_for_the_next_reply():
    ws = workspace(chat=None)
    ship.record_event(ws, "❓ question")
    client = FakeOpenWebUI()
    check("not pushed", push(client, ws) is False)
    check("still queued", "question" in ship.unseen_events(ws))


def test_when_open_webui_fails_nothing_is_lost():
    ws = workspace()
    ship.record_event(ws, "❓ question")
    check("not pushed", push(FakeOpenWebUI(post_status=500), ws) is False)
    check("still queued", "question" in ship.unseen_events(ws))


def test_a_reply_being_written_is_not_interrupted():
    for current in ({"id": "u1", "role": "user"},
                    {"id": "a2", "role": "assistant", "done": False}):
        ws = workspace()
        ship.record_event(ws, "❓ question")
        client = FakeOpenWebUI(current=current)
        check(f"not pushed under a {current['role']} message", push(client, ws) is False)
        check("nothing written", not client.posts, client.posts)
        check("it rides on that reply instead", "question" in ship.unseen_events(ws))


def test_a_failed_reload_still_counts_as_delivered():
    ws = workspace()
    ship.record_event(ws, "❓ question")
    check("pushed", push(FakeOpenWebUI(event_fails=True), ws) is True)
    check("not repeated", ship.unseen_events(ws) == "")


def test_the_chat_id_is_remembered_and_temporary_chats_are_not():
    ws = workspace(chat=None)
    owui_push.remember_chat(ws, {owui.CHAT_ID_HEADER: "local:abc"})
    check("temporary chat ignored", owui_push.chat_id(ws) == "")
    owui_push.remember_chat(ws, {owui.CHAT_ID_HEADER: "c1"})
    owui_push.remember_chat(ws, {})
    check("kept the last real one", owui_push.chat_id(ws) == "c1")
    owui_push.remember_chat(ws, {owui.CHAT_ID_HEADER: "c2"})
    check("follows a move to another chat", owui_push.chat_id(ws) == "c2")


def test_the_router_passes_the_chat_id_on():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "router.py"),
              encoding="utf-8") as f:
        src = f.read()
    check("read from the request", "request.headers.get(owui.CHAT_ID_HEADER" in src)
    check("sent to the desktop", "headers[owui.CHAT_ID_HEADER] = chat_id" in src)


def test_both_open_webui_stacks_forward_the_header():
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ("docker-compose.yml", "docker-compose.pi.yml"):
        with open(os.path.join(here, name), encoding="utf-8") as f:
            src = f.read()
        check(name, "ENABLE_FORWARD_USER_INFO_HEADERS=true" in src)


def _load_orchestrator():
    spec = importlib.util.spec_from_file_location(
        "orch_push", os.path.join(os.path.dirname(os.path.abspath(__file__)), "orchestrator.py"))
    orch = importlib.util.module_from_spec(spec)
    sys.modules["orch_push"] = orch
    spec.loader.exec_module(orch)
    return orch


class FakeRequest:
    def __init__(self, body, headers=None):
        self._body, self.headers = body, headers or {}

    async def json(self):
        return self._body


def test_the_question_endpoint_pushes_it():
    orch = _load_orchestrator()
    ws = workspace()
    client = FakeOpenWebUI()

    async def run():
        with mock.patch.dict(orch._build_workspaces, {"c": ws}), \
                mock.patch.object(orch, "http_client", client), \
                mock.patch.dict(os.environ, ENV):
            resp = await orch.internal_build_question(
                FakeRequest({"container": "c", "question": "1. a\n2. b", "wait_secs": 900}))
            await asyncio.gather(*list(orch._push_tasks))
            return resp

    resp = asyncio.run(run())
    check("accepted", resp.status_code == 200)
    msgs = [p for p in client.posts if p[0].endswith("/messages")]
    check("pushed into the chat", len(msgs) == 1, client.posts)
    if msgs:
        (msg,) = msgs[0][2].values()
        check("with how to answer", "!answer" in msg["content"] and "> 2. b" in msg["content"], msg["content"])


def test_a_typed_turn_records_its_chat():
    orch = _load_orchestrator()
    ws = workspace(chat=None)
    body = {"messages": [{"role": "user", "content": "how is the build going?"}]}
    with mock.patch.object(orch, "_get_bound_project_dir", return_value=ws):
        asyncio.run(orch._remember_owui_chat(FakeRequest(body, {owui.CHAT_ID_HEADER: "chat-9"})))
        ping = {"messages": [{"role": "user", "content": "### Task: generate a title"}]}
        asyncio.run(orch._remember_owui_chat(FakeRequest(ping, {owui.CHAT_ID_HEADER: "other"})))
    check("remembered", owui_push.chat_id(ws) == "chat-9", owui_push.chat_id(ws))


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
