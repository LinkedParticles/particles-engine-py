# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""One reading of a host at every step of a fetch (security review 2026-12-24-1, RE2, RE3).

The policy, the resolver, the TLS name, the ``Host`` header and the host an
importer trusts must be the same one. Each step used to read the host itself.
"""

from __future__ import annotations

import ast
import re
import socket
import ssl
from pathlib import Path

import httpx
import pytest

import particles
from particles import egress, url_safety
from particles.config import reset_config
from particles.http import engine_token_for, get_capped, particles_client, require_same_host

PKG = Path(particles.__file__).parent
PUBLIC = "93.184.216.34"


class Wire:
    def __init__(self) -> None:
        self.dns: list[str] = []
        self.tls: list[str] = []
        self.header: list[str] = []


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> Wire:
    seen = Wire()

    def getaddrinfo(host: str | bytes, *_a: object, **_k: object) -> list[object]:
        # CPython encodes a str by the 2003 rules, and passes bytes through.
        seen.dns.append((host.encode("idna") if isinstance(host, str) else host).decode())
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (PUBLIC, 0))]

    async def send(_self: object, request: httpx.Request) -> httpx.Response:
        tls = ssl.create_default_context().wrap_bio(
            ssl.MemoryBIO(), ssl.MemoryBIO(), server_hostname=request.extensions["sni_hostname"]
        )
        seen.tls.append(str(tls.server_hostname))
        seen.header.append(request.headers["host"])
        return httpx.Response(200, text="x", request=request)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    return seen


def _allow(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *hosts: str) -> None:
    cfg = tmp_path / "config.yaml"
    listed = ", ".join(f'{{host: "{h}"}}' for h in hosts)
    cfg.write_text(f"network:\n  egress: allowlist\n  allow: [{listed}]\n", encoding="utf-8")
    monkeypatch.setenv("PARTICLES_CONFIG", str(cfg))
    reset_config()


@pytest.mark.parametrize(
    ("host", "name"),
    [
        ("plain.test", "plain.test"),
        ("Plain.TEST", "plain.test"),
        ("b\u00fccher.test", "xn--bcher-kva.test"),  # the two standards agree
        ("stra\u00dfe.test", "xn--strae-oqa.test"),  # 2003 reads strasse.test
        ("xn--strae-oqa.test", "xn--strae-oqa.test"),
        ("\u03b2\u03cc\u03bb\u03bf\u03c2.test", "xn--nxasmm1c.test"),
    ],
)
async def test_every_step_uses_the_name_the_request_carries(
    wire: Wire, host: str, name: str
) -> None:
    url = f"https://{host}/x"
    url_safety.validate_fetch_url(url)
    async with particles_client() as client:
        resp = await get_capped(client, url)
    require_same_host(resp, url)
    assert wire.dns == [name, name]
    assert wire.tls == wire.header == [name]


async def test_an_allowlist_tells_the_two_mappings_apart(
    wire: Wire, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _allow(monkeypatch, tmp_path, "strasse.test")
    async with particles_client() as client:
        with pytest.raises(egress.EgressRefused):
            await get_capped(client, "https://stra\u00dfe.test/")
        await get_capped(client, "https://strasse.test/")
    assert wire.dns == ["strasse.test"]


def test_the_backstop_judges_the_name_python_will_look_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A library that hands the resolver Unicode has it encoded by the 2003 rules."""
    _allow(monkeypatch, tmp_path, "stra\u00dfe.test")
    monkeypatch.setattr(egress, "_backstop_policy", egress.current_policy())
    with pytest.raises(egress.EgressRefused):
        egress._audit_hook("socket.getaddrinfo", ("stra\u00dfe.test", None))
    egress._audit_hook("socket.getaddrinfo", (b"xn--strae-oqa.test", None))


NAMES_NOT_ADDRESSES = [
    "192.0.2.10%x.listed.test",
    "192.0.2.10%25x.listed.test",
    "127.0.0.1%x.test",
    "192.0.2.10%",
    "[192.0.2.10%eth0]",
]


@pytest.mark.parametrize("host", NAMES_NOT_ADDRESSES)
def test_only_an_ipv6_address_has_a_zone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, host: str
) -> None:
    _allow(monkeypatch, tmp_path, "192.0.2.10", "127.0.0.0/8")
    policy = egress.current_policy()
    assert egress.ip_literal(host) is None
    assert not policy.allows(host, 443)
    assert not policy.allows_lookup(host)
    assert not url_safety.host_is_loopback(host)


@pytest.mark.parametrize("posture", ["open", "allowlist"])
@pytest.mark.parametrize("host", ["192.0.2.10%25x.listed.test", "name%25.test"])
async def test_a_name_holding_a_percent_sign_is_never_looked_up(
    wire: Wire, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, posture: str, host: str
) -> None:
    if posture == "allowlist":
        _allow(monkeypatch, tmp_path, "192.0.2.10")
    refused = (url_safety.UnsafeUrlError, egress.EgressRefused)
    with pytest.raises(refused):
        url_safety.validate_fetch_url(f"http://{host}/")
    async with particles_client() as client:
        with pytest.raises(refused):
            await get_capped(client, f"http://{host}/")
    with pytest.raises(refused):
        url_safety.resolve_and_pin(host)
    assert wire.dns == []


def test_a_host_read_as_an_address_is_that_address_to_the_resolver_step(wire: Wire) -> None:
    for host in ("192.0.2.10", "::1", "fe80::1%eth0", "fe80::1%x.test", "::ffff:127.0.0.1"):
        ip = egress.ip_literal(host)
        assert ip is not None
        assert url_safety._resolve_all(host) == [ip]
    assert url_safety.host_is_loopback("[::1%lo0]")
    assert wire.dns == []


def test_the_engine_token_stays_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("PARTICLES_CONFIG", str(cfg))
    monkeypatch.setenv("PARTICLES_ENGINE_TOKEN", "scratch-token-value")
    monkeypatch.delenv("PARTICLES_ENGINE_BASE_URL", raising=False)
    reset_config()
    assert engine_token_for("https://127.0.0.1%25x.other.test") is None


def test_no_other_module_reads_a_host_its_own_way() -> None:
    """``ip_literal`` and ``ascii_host`` are the only zone and name readers."""
    zone = re.compile(r"\.(?:r?split|r?partition|find|index)\(\s*[\"']%[\"']")
    bad: list[str] = []
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(PKG).as_posix()
        text = path.read_text(encoding="utf-8")
        if zone.search(text):
            bad.append(f"{rel}: splits a host on its zone mark")
        for node in ast.walk(ast.parse(text)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "encode"
                and any(isinstance(a, ast.Constant) and a.value == "idna" for a in node.args)
                and rel != "egress.py"
            ):
                bad.append(f"{rel}:{node.lineno}: encodes a host itself")
    assert not bad, bad
