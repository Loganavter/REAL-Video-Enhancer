"""Ask scholar.google.com through a real browser the human has verified, over CDP.

Measured 2026-12-07: scholar.google.com blocks this host **at the IP level**. curl returns
`<title>Verifying...</title>`; headless Chrome returns "Our systems have detected unusual traffic" with a captcha form;
dblp answers "<title>Making sure you're not a bot!</title>" and scholar.archive.org "Session Verification". The usual
politeness tricks - a browser User-Agent, Accept-Language, Referer, a cookie jar with a CONSENT cookie, homepage first
then the query, sequential requests - all land on the same page, because the gate is a human-solved captcha, not a
header check.

What DOES work is the one thing that requires a person once: open a browser on the desktop, let the human solve the
captcha, then keep that browser's DevTools endpoint - the session cookie lives in that profile, and headless runs on a
copy of the profile do NOT inherit it (only `_GRECAPTCHA` and no `GSP`, measured).

    # once, by hand (the window must be on the human's own display; a leased Xvfb cannot be seen or clicked)
    google-chrome-stable --ozone-platform=x11 --user-data-dir=~/.cache/opencode/gs-profile \
        --remote-debugging-port=9222 about:blank
    # then, as often as you like:
    python3 harness/scripts/scholar_query.py "tensor core convolution shared memory bandwidth"

The extraction runs in the page, so it sees the rendered DOM (`.gs_ri` rows) rather than a 6 KB challenge stub, and it
reports the page title when the result count is zero - a challenge then names itself instead of looking like "no hits".

Other routes that need no human: the `websearch` tool, and the OpenAlex / Crossref / arXiv APIs (all 200 from here).
"""
from __future__ import annotations

import asyncio
import json
import sys
import urllib.parse
import urllib.request

import aiohttp

CDP = "http://127.0.0.1:9222"
EXTRACT = """
(() => {
  const rows = [...document.querySelectorAll('.gs_ri')].map(r => ({
    title: (r.querySelector('.gs_rt')?.innerText || '').trim(),
    meta: (r.querySelector('.gs_a')?.innerText || '').trim(),
    snippet: (r.querySelector('.gs_rs')?.innerText || '').trim(),
    link: (r.querySelector('.gs_rt a')?.href || ''),
    cited: (r.querySelector('.gs_fl a[href*="cites"]')?.innerText || '').trim()
  }));
  // the hit count is what makes a keyword search comparable across queries ("About 41,600 results")
  const total = (document.querySelector('#gs_ab_md')?.innerText || '').replace(/\\s+/g, ' ').trim();
  return JSON.stringify({title: document.title, url: location.href, n: rows.length, total, rows});
})()
"""


def target_ws() -> str:
    with urllib.request.urlopen(f"{CDP}/json/list", timeout=10) as fh:
        for t in json.load(fh):
            if t.get("type") == "page":
                return t["webSocketDebuggerUrl"]
    raise SystemExit("no page target on the DevTools endpoint")


class Session:
    def __init__(self, ws):
        self.ws, self.next_id = ws, 1

    async def call(self, method: str, **params):
        my_id = self.next_id
        self.next_id += 1
        await self.ws.send_json({"id": my_id, "method": method, "params": params})
        while True:
            msg = await self.ws.receive_json()
            if msg.get("id") == my_id:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg.get("result", {})


async def ask(session: Session, query: str, budget_s: float = 25.0) -> dict:
    url = "https://scholar.google.com/scholar?" + urllib.parse.urlencode({"hl": "en", "q": query})
    await session.call("Page.navigate", url=url)
    waited, last = 0.0, {}
    while waited < budget_s:
        await asyncio.sleep(0.75)
        waited += 0.75
        res = await session.call("Runtime.evaluate", expression=EXTRACT, returnByValue=True)
        try:
            last = json.loads(res["result"]["value"])
        except Exception:
            continue
        if last.get("n"):
            return last
        title = (last.get("title") or "")
        if "unusual traffic" in title or title.startswith("http"):
            return last                          # challenged or an error page: report it, do not retry
    return last


async def main(queries: list[str]) -> int:
    async with aiohttp.ClientSession() as http:
        async with http.ws_connect(target_ws(), max_msg_size=16 * 1024 * 1024) as ws:
            session = Session(ws)
            await session.call("Page.enable")
            for q in queries:
                data = await ask(session, q)
                print("=" * 100)
                print("QUERY:", q)
                print("  hit count:", data.get("total") or "(not shown)", "| rows on page:", data.get("n"),
                      "| page:", data.get("title"))
                for row in (data.get("rows") or [])[:8]:
                    print(f"\n- {row['title'][:150]}")
                    if row.get("cited"):
                        print(f"  [{row['cited']}]")
                    if row.get("meta"):
                        print(f"  {row['meta'][:160]}")
                    if row.get("snippet"):
                        print(f"  {row['snippet'][:260]}")
                    if row.get("link"):
                        print(f"  {row['link'][:120]}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    raise SystemExit(asyncio.run(main(sys.argv[1:])))
