"""
The Confluence operations the documentation step needs, and nothing more.

Read a page, list the pages directly under it, create one there, and update one.
There is no delete, on purpose. Everything goes through `jira_auth`: Jira and
Confluence are two APIs behind one Atlassian sign-in, once that sign-in was made
with `python3 jira_auth.py login --confluence`.

Bodies are in Confluence's storage format (XHTML plus `ac:`/`ri:` elements), read
and written as is. Converting to Markdown and back would lose whatever a person
added that Markdown has no word for.
"""
import re
import urllib.parse

import jira_auth

API = "/wiki/api/v2"


class ConfluenceError(Exception):
    """A Confluence call failed. The message is fit to show the user."""


def page_id_from(text: str) -> str:
    """The page id in a Confluence page address, or a bare id. "" if there is none."""
    text = (text or "").strip().strip("<>")
    if re.fullmatch(r"\d+", text):
        return text
    match = re.search(r"/pages/(?:edit-v2/)?(\d+)|[?&]pageId=(\d+)", text)
    return (match.group(1) or match.group(2)) if match else ""


def _detail(payload) -> str:
    if not isinstance(payload, dict):
        return ""
    errors = payload.get("errors")
    if isinstance(errors, list):
        return "; ".join(" ".join(str(e[k]) for k in ("title", "detail") if e.get(k))
                         for e in errors if isinstance(e, dict))
    return str(payload.get("message") or payload.get("raw") or "")


class ConfluenceClient:
    def __init__(self, auth: jira_auth.JiraAuth | None = None):
        self.auth = auth or jira_auth.JiraAuth.from_env()

    def _req(self, method: str, path: str, body: dict | None = None, what: str = "") -> dict:
        try:
            status, payload = self.auth.request(method, API + path, body, product="confluence")
        except jira_auth.JiraAuthError as e:
            raise ConfluenceError(str(e)) from e
        if 200 <= status < 300:
            return payload
        detail = _detail(payload)
        if status in (401, 403):
            detail += (" Dave's sign-in may not cover Confluence: add the scopes "
                       f"{' and '.join(jira_auth.CONFLUENCE_SCOPES)} to the OAuth app, then run "
                       "`python3 jira_auth.py login --confluence`.")
        elif status == 409:
            detail += (" The page was left alone: someone edited it meanwhile, or its space "
                       "needs changes approved.")
        raise ConfluenceError(f"{what} failed (HTTP {status}){': ' + detail.strip() if detail else ''}")

    def page(self, page_id: str) -> dict:
        data = self._req("GET", f"/pages/{urllib.parse.quote(str(page_id))}?body-format=storage",
                         what=f"Reading page {page_id}")
        return self._simplify(data)

    def children(self, parent: dict) -> list:
        """The current pages directly under `parent`, without their bodies.

        Listed from the space and filtered, because the endpoint for a page's
        children needs a third OAuth scope and this needs none."""
        pages, cursor = [], ""
        while True:
            query = {"space-id": parent["space_id"], "status": "current", "limit": 250}
            if cursor:
                query["cursor"] = cursor
            data = self._req("GET", f"/pages?{urllib.parse.urlencode(query)}",
                             what=f"Listing the pages under {parent['title']}")
            pages += [self._simplify(p) for p in data.get("results") or []]
            following = (data.get("_links") or {}).get("next") or ""
            cursor = urllib.parse.parse_qs(urllib.parse.urlparse(following).query).get("cursor", [""])[0]
            if not cursor:
                return [p for p in pages if p["parent_id"] == parent["id"]]

    def create(self, parent: dict, title: str, body: str) -> dict:
        return self._simplify(self._req("POST", "/pages", {
            "spaceId": parent["space_id"], "parentId": parent["id"], "status": "current",
            "title": title, "body": {"representation": "storage", "value": body},
        }, what=f"Creating “{title}”"))

    def update(self, page: dict, body: str, message: str = "") -> dict:
        """Replace the body of `page`, as it was read. Confluence refuses the write
        if anyone saved a newer version since, so a person's edit is never lost."""
        return self._simplify(self._req("PUT", f"/pages/{page['id']}", {
            "id": page["id"], "status": "current", "title": page["title"],
            "body": {"representation": "storage", "value": body},
            "version": {"number": page["version"] + 1, "message": message},
        }, what=f"Updating “{page['title']}”"))

    def _simplify(self, raw: dict) -> dict:
        webui = (raw.get("_links") or {}).get("webui") or ""
        return {
            "id": str(raw.get("id") or ""),
            "title": raw.get("title") or "",
            "space_id": str(raw.get("spaceId") or ""),
            "parent_id": str(raw.get("parentId") or ""),
            "version": int((raw.get("version") or {}).get("number") or 0),
            "body": ((raw.get("body") or {}).get("storage") or {}).get("value") or "",
            "url": f"{self.auth.site_url.rstrip('/')}/wiki{webui}" if webui else "",
        }
