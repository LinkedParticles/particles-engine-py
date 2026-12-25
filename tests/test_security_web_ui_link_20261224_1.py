# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0
"""A link into the web UI spends nothing until the operator acts.

Security review 2026-12-24-1, RE1.

Runs the committed bundle under a stand-in DOM at each address another site could
open, with a saved key, and reads the requests it makes.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from particles.api.app import app
from particles.api.web_app import build_web_ui_static_app

# The tree this file sits in, which holds the bundle even where the package under
# test is an installed wheel.
WEB = Path(__file__).resolve().parents[1] / "clients" / "web-ui"

HARNESS = """
import { Element, document as fake } from %(dom)s;
const requests = [];
const root = new Element("div");
const footer = new Element("footer");
root.focus = () => {}; Element.prototype.focus = () => {};
const doc = Object.assign(Object.create(fake), {
  createElement: (t) => new Element(t),
  createTextNode: (t) => { const e = new Element("span"); e.textContent = t; return e; },
  getElementById: (id) => (id === "app" ? root : footer),
  documentElement: { dataset: {}, removeAttribute() {}, setAttribute() {} },
});
const store = { "%(key)s": JSON.stringify(
  { baseUrl: "", bearerToken: "saved", allowUnauthenticated: false },
) };
const localStorage = {
  getItem: (k) => store[k] ?? null, setItem: (k, v) => { store[k] = v; },
  removeItem: (k) => { delete store[k]; },
};
const listeners = {};
const location = { hash: %(hash)s, reload() {}, origin: "http://127.0.0.1:8000" };
const win = {
  location, localStorage, history: { replaceState: (_s, _t, h) => { location.hash = h; } },
  addEventListener: (t, f) => (listeners[t] ??= []).push(f), removeEventListener() {},
  setInterval: () => 0, clearInterval() {}, setTimeout: () => 0, clearTimeout() {},
  matchMedia: () => ({ matches: false, addEventListener() {} }),
  getSelection: () => ({ toString: () => "" }),
};
const set = (k, v) => Object.defineProperty(globalThis, k,
  { value: v, configurable: true, writable: true });
set("document", doc); set("window", win); set("location", location);
set("localStorage", localStorage); set("navigator", { standalone: false });
set("Element", Element); set("HTMLElement", Element);
set("fetch", async (url, init = {}) => {
  requests.push({ method: init.method ?? "GET", url: String(url) });
  const body = { version: "x", answer: "", particles: [], results: [] };
  return { status: 200, json: async () => body };
});
const settle = async () => {
  for (let i = 0; i < 40; i++) await new Promise((r) => setImmediate(r));
};
await import(%(bundle)s);
await settle();
for (const hash of %(moves)s) {
  location.hash = hash;
  for (const f of listeners.hashchange ?? []) f({});
  await settle();
}
if (%(press)s) {
  const hit = (e) => e.textContent === %(press)s && e.tagName === "BUTTON";
  const find = (e) => (hit(e) ? e : (e.children ?? []).map(find).find(Boolean));
  const b = find(root);
  if (!b) throw new Error("no such button");
  b.onclick ? b.onclick({}) : b.click();
  await settle();
}
console.log(JSON.stringify(requests));
"""


def _requests_on_load(
    tmp_path: Path, fragment: str, *moves: str, press: str = ""
) -> list[dict[str, object]]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    src = (WEB / "src" / "settings.ts").read_text()
    key = re.search(r'"(particles[^"]*settings[^"]*)"', src, re.I)
    assert key, "settings storage key not found"
    bundle = tmp_path / "app.mjs"
    bundle.write_bytes((WEB / "dist" / "app.js").read_bytes())
    script = tmp_path / "run.mjs"
    script.write_text(
        HARNESS
        % {
            "dom": json.dumps((WEB / "test/golden/dom.mjs").as_uri()),
            "key": key.group(1),
            "hash": json.dumps(fragment),
            "moves": json.dumps(moves),
            "press": json.dumps(press),
            "bundle": json.dumps(bundle.as_uri()),
        }
    )
    out = subprocess.run(
        [node, str(script)], capture_output=True, text=True, timeout=60, cwd=tmp_path
    )
    assert out.returncode == 0, out.stderr[-1500:]
    return json.loads(out.stdout.strip().splitlines()[-1])


COSTED = [
    "#/query?q=example",
    "#/browse?scope=query&q=example",
    "#/graph?scope=query&q=example&hops=2",
    "#/browse?scope=projection&manifest=m&section=s",
]
FREE = [
    "#/query",
    "#/curate",
    "#/curate?card=x",
    "#/browse?scope=subject&subject_id=x",
]


def _costed(requests: list[dict[str, object]]) -> list[str]:
    urls = [f"{r['method']} {r['url']}" for r in requests]
    return [
        u for u in urls if u.startswith("POST") or "scope=query" in u or "scope=projection" in u
    ]


@pytest.mark.parametrize("fragment", COSTED + FREE)
def test_no_address_starts_a_costed_request(tmp_path: Path, fragment: str) -> None:
    requests = _requests_on_load(tmp_path, fragment)
    assert "/health" in [r["url"] for r in requests], "the app did not load"
    assert _costed(requests) == []


def test_moving_an_open_window_starts_none_either(tmp_path: Path) -> None:
    assert _costed(_requests_on_load(tmp_path, "#/query", *COSTED)) == []


@pytest.mark.parametrize(
    ("fragment", "press", "sent"),
    [
        (COSTED[0], "Ask", "POST /query"),
        (COSTED[1], "Render it", "GET /graph?scope=query&q=example"),
        (COSTED[3], "Render it", "GET /graph?scope=projection&manifest=m&section=s"),
    ],
)
def test_the_press_runs_what_the_address_names(
    tmp_path: Path, fragment: str, press: str, sent: str
) -> None:
    (one,) = _costed(_requests_on_load(tmp_path, fragment, press=press))
    assert one.startswith(sent)


def test_the_app_severs_a_cross_site_opener() -> None:
    if build_web_ui_static_app() is None:
        pytest.skip("the installed package mounts no web-UI bundle")
    client = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))
    for path in ("/app/", "/app/app.js"):
        resp = client.get(path)
        assert resp.status_code == 200
        assert resp.headers.get("cross-origin-opener-policy") == "same-origin"
