"""
Write into an Open WebUI chat without waiting for the user to send something.

A reply is normally the only way into the chat, so a build's events used to
wait for the next message (ship.unseen_events). That is too late for a build's
question, which has a 15-minute window for an answer. This adds the events to
the chat as an assistant message through Open WebUI's own API, then tells any
open tab of that chat to reload so the message shows up at once.

What it needs:
- An Open WebUI API key, from Settings > Account > API Keys (API keys must be
  enabled in the Admin Panel): OPENWEBUI_API_KEY, or the file
  .openwebui_api_key in the orchestrator's directory (read at every push, so
  no restart is needed). OPENWEBUI_URL is Open WebUI as the desktop reaches
  it; it defaults to http://localhost:3000, docker-compose.yml's port.
- The chat's id. Open WebUI sends it as X-OpenWebUI-Chat-Id when it runs with
  ENABLE_FORWARD_USER_INFO_HEADERS=true. The router passes it through, and
  `remember_chat` stores it in the bound workspace with each message.

When any of these is missing, nothing is pushed and the events wait for the
next reply, as before.

Open WebUI endpoints used (backend/open_webui/routers/chats.py):
- GET  /api/v1/chats/{id}                         history.currentId, models
- POST /api/v1/chats/{id}/messages                {msg_id: message}; links the
                                                  message to its parentId and
                                                  makes it the current one.
                                                  Newer versions (seen in 0.14.3)
                                                  want {"messages": {msg_id: message}}
- POST /api/v1/chats/{id}/messages/{mid}/event    {"type": "chat:reload"}; the
                                                  open tab runs loadChat()
"""
import logging
import os
import time
import uuid

import owui
import ship

logger = logging.getLogger("orchestrator")

CHAT_ID_NAME = "owui_chat_id"

# A push is a courtesy: it must not hold up the build that asked.
PUSH_TIMEOUT_SECS = 8.0


# Read at every push, so a key dropped in later works without a restart.
API_KEY_FILE = ".openwebui_api_key"


def _config() -> tuple:
    # The default is docker-compose.yml's Open WebUI on this machine; the Pi
    # setup sets OPENWEBUI_URL to the Pi.
    url = os.getenv("OPENWEBUI_URL", "").strip() or "http://localhost:3000"
    key = os.getenv("OPENWEBUI_API_KEY", "").strip() or _read(
        os.getenv("OPENWEBUI_API_KEY_FILE", "").strip() or API_KEY_FILE)
    return url.rstrip("/"), key


def _chat_id_path(workspace: str) -> str:
    return os.path.join(os.path.abspath(workspace), ship.CONTEXT_DIR, CHAT_ID_NAME)


def remember_chat(workspace: str, headers) -> None:
    """Store the Open WebUI chat id this request came from. Never raises."""
    try:
        chat_id = str(headers.get(owui.CHAT_ID_HEADER, "") or "").strip()
        # A temporary chat ("local:…") is not saved on the server: nothing to write to.
        if not workspace or not chat_id or chat_id.startswith("local:"):
            return
        path = _chat_id_path(workspace)
        if _read(path) == chat_id:
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(chat_id)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Could not remember the Open WebUI chat: {e}")


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def chat_id(workspace: str) -> str:
    return _read(_chat_id_path(workspace))


async def push_message(client, chat: str, content: str) -> bool:
    """
    Add `content` to the chat as an assistant message and reload open tabs.

    True once the message is saved in the chat. False, with nothing written,
    when it is not configured, Open WebUI cannot be reached, or a reply is
    being written in that chat right now (a message slipped in under it would
    break the thread; that reply carries the events anyway).
    """
    base, key = _config()
    if not (base and key and chat and content):
        return False
    headers = {"Authorization": f"Bearer {key}"}
    url = f"{base}/api/v1/chats/{chat}"
    try:
        resp = await client.get(url, headers=headers, timeout=PUSH_TIMEOUT_SECS)
        resp.raise_for_status()
        data = (resp.json() or {}).get("chat") or {}
        history = data.get("history") or {}
        parent = history.get("currentId")
        current = (history.get("messages") or {}).get(parent) or {}
        if current.get("role") == "user" or (current.get("role") == "assistant"
                                             and current.get("done") is False):
            return False
        models = data.get("models") or [""]
        message_id = str(uuid.uuid4())
        message = {
            "id": message_id,
            "parentId": parent,
            "childrenIds": [],
            "role": "assistant",
            "content": content,
            "model": models[0] or "",
            "timestamp": int(time.time()),
            "done": True,
        }
        resp = await client.post(f"{url}/messages", headers=headers,
                                 json={message_id: message}, timeout=PUSH_TIMEOUT_SECS)
        if resp.status_code == 422:
            # A newer Open WebUI, refusing the bare map and storing nothing. In
            # this order only: an older one would take the wrapped map for a
            # message whose id is "messages".
            resp = await client.post(f"{url}/messages", headers=headers,
                                     json={"messages": {message_id: message}},
                                     timeout=PUSH_TIMEOUT_SECS)
        resp.raise_for_status()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Could not push to Open WebUI chat {chat}: {e}")
        return False
    try:
        # Saved either way; without this an open tab shows it on its next reload.
        await client.post(f"{url}/messages/{message_id}/event", headers=headers,
                          json={"type": "chat:reload", "data": {}}, timeout=PUSH_TIMEOUT_SECS)
    except Exception as e:  # noqa: BLE001
        logger.info(f"Pushed to Open WebUI chat {chat}, but could not reload open tabs: {e}")
    return True


async def push_unseen_events(client, workspace: str) -> bool:
    """Push every event the chat has not seen yet; mark them seen only if it worked."""
    chat = chat_id(workspace)
    if not chat or not all(_config()):
        return False
    text, count = ship.peek_unseen_events(workspace)
    if not text:
        return False
    if not await push_message(client, chat, text):
        return False
    ship.mark_events_seen(workspace, count)
    return True
