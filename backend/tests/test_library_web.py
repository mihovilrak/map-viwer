"""The web client: which addresses it refuses, redirects, limits and TLS."""

from __future__ import annotations

import dataclasses
import gzip
import http.server
import shutil
import ssl
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from mapviewer import CancelledError, RunContext
from mapviewer.web import (
    WebClient,
    WebError,
    WebRules,
    is_public,
    parse_url,
    with_query,
    without_query,
)
from web_server import HOST, Answer, WebServer, serve


@pytest.fixture
def site() -> Iterator[WebServer]:
    with serve() as server:
        yield server


def _client(rules: WebRules, context: RunContext | None = None) -> WebClient:
    return WebClient(rules, context or RunContext())


# --- addresses


@pytest.mark.parametrize(
    "address",
    [
        "0.0.0.0",  # noqa: S104
        "10.1.2.3",
        "100.64.0.1",
        "100.100.100.200",
        "127.0.0.1",
        "127.8.8.8",
        "168.63.129.16",
        "169.254.169.254",
        "172.16.0.1",
        "172.31.255.255",
        "192.0.0.192",
        "192.0.2.1",
        "192.88.99.1",
        "192.168.1.1",
        "198.18.0.1",
        "198.51.100.1",
        "203.0.113.1",
        "224.0.0.1",
        "239.255.255.250",
        "240.0.0.1",
        "255.255.255.255",
        "::",
        "::1",
        "::7f00:1",
        "::ffff:127.0.0.1",
        "::ffff:9.9.9.9",
        "64:ff9b::a9fe:a9fe",
        "64:ff9b::909:909",
        "64:ff9b:1::1",
        "100::1",
        "2001::1",
        "2001:db8::1",
        "2002:7f00:1::1",
        "2002:909:909::1",
        "3fff::1",
        "5f00::1",
        "fc00::1",
        "fd00:ec2::254",
        "fe80::1",
        "fe80::1%eth0",
        "2620:fe::fe%1",
        "fec0::1",
        "ff02::1",
        "localhost",
        "",
    ],
)
def test_addresses_that_are_not_public(address: str) -> None:
    assert not is_public(address)


@pytest.mark.parametrize(
    "address", ["9.9.9.9", "172.15.0.1", "172.32.0.1", "2620:fe::fe", "2a00:1450::1"]
)
def test_public_addresses(address: str) -> None:
    assert is_public(address)


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("ftp://example.com/a", "must start with"),
        ("file:///etc/passwd", "must start with"),
        ("/vsicurl/http://example.com", "must start with"),
        ("example.com/a", "must start with"),
        ("PG:host=db", "must start with"),
        ("", "must start with"),
        ("https://", "no host"),
        ("https:///a", "no host"),
        ("https://user:secret@example.com/", "user name or password"),
        ("https://user@example.com/", "user name or password"),
        ("https://@example.com/", "user name or password"),
        ("https://example.com:99999/", "not valid"),
        ("https://example.com:x/", "not valid"),
        ("https://[::1/", "not valid"),
        ("https://a..b/", "not valid"),
        ("https://exam ple.com/", "characters"),
        ("https://example.com/\r\nHost: x", "characters"),
        ("https://example.com\\@10.0.0.1/", "characters"),
        ("https://example.com/" + "a" * 5000, "too long"),
    ],
)
def test_wrong_urls(url: str, message: str) -> None:
    with pytest.raises(WebError, match=message) as error:
        parse_url(url)
    assert "secret" not in str(error.value)


def test_parts_of_urls() -> None:
    target = parse_url(" https://Žminj.example:8443/č a".replace(" a", "?q=ž#x"))
    assert (target.secure, target.port) == (True, 8443)
    assert target.host == "xn--minj-e2a.example" or target.host.startswith("xn--")
    assert target.path == "/%C4%8D?q=%C5%BE"
    assert parse_url("http://[2620:fe::fe]").host == "2620:fe::fe"
    assert parse_url("http://a.b/%C4%8D").path == "/%C4%8D"


def test_query() -> None:
    url = "https://a.b/wfs?map=/x/y.map&Service=WFS&key=1#part"
    assert with_query(url, SERVICE="WMS", COUNT=0, key="") == (
        "https://a.b/wfs?map=/x/y.map&SERVICE=WMS&COUNT=0"
    )
    assert without_query(url) == "https://a.b/wfs"


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:{port}/",
        "http://localhost:{port}/",
        "http://127.1:{port}/",
        "http://2130706433:{port}/",
        "http://0x7f.1:{port}/",
        "http://[::1]:{port}/",
        "http://[::ffff:127.0.0.1]:{port}/",
        "http://169.254.169.254/latest/meta-data/",
        "http://does-not-exist.invalid/",
    ],
)
def test_internal_servers_are_refused(site: WebServer, url: str) -> None:
    """All of them give the same message, whether there is such a server or not."""
    with pytest.raises(WebError, match=r"there is no such public web server$"):
        _client(WebRules()).read(url.format(port=site.port))
    assert site.requests == []


def test_every_address_of_a_host_must_be_public(site: WebServer) -> None:
    rules = site.rules(resolve=lambda _h, _p: ["127.0.0.1", "10.0.0.1"])
    with pytest.raises(WebError, match="no such public"):
        _client(rules).read(site.url("/"))
    assert site.requests == []


def test_names_are_looked_up_once(site: WebServer) -> None:
    """A name server cannot give a public address first and another one later."""
    answers = iter([["127.0.0.1"], ["10.0.0.1"]])
    asked: list[str] = []

    def resolve(host: str, _port: int) -> list[str]:
        asked.append(host)
        return next(answers)

    site.routes["/"] = Answer(b"x")
    client = _client(site.rules(resolve=resolve))
    assert client.read(site.url("/"))[1] == b"x"
    assert asked == [HOST]
    assert site.hosts == [f"{HOST}:{site.port}"]
    with pytest.raises(WebError, match="no such public"):
        client.read(site.url("/"))
    assert len(site.requests) == 1


def test_ports(site: WebServer) -> None:
    for port in (22, 25, 0):
        with pytest.raises(WebError, match="cannot be used"):
            _client(site.rules()).read(f"http://{HOST}:{port}/")
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), http.server.BaseHTTPRequestHandler
    )
    server.server_close()  # nobody listens on this port now
    with pytest.raises(WebError, match="does not answer"):
        _client(site.rules()).read(f"http://{HOST}:{server.server_port}/")


def test_proxies_are_ignored(site: WebServer, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    site.routes["/"] = Answer(b"x")
    assert _client(site.rules()).read(site.url("/"))[1] == b"x"


# --- redirects


def _to(place: str, status: int = 302) -> Answer:
    return Answer(status=status, headers={"Location": place})


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirects(site: WebServer, status: int) -> None:
    site.routes["/a/b"] = _to("../c?d=1", status)
    site.routes["/c"] = Answer(b"x")
    page, data = _client(site.rules()).read(site.url("/a/b"))
    assert (page.url, data) == (site.url("/c?d=1"), b"x")


@pytest.mark.parametrize(
    ("place", "message"),
    [
        ("http://internal.example/", "internal.example cannot be used"),
        ("http://169.254.169.254/latest", "169.254.169.254 cannot be used"),
        ("//10.0.0.1/x", "10.0.0.1 cannot be used"),
        ("file:///etc/passwd", "must start with"),
        ("gopher://x/", "must start with"),
        ("http://a:b@maps.example.com/", "password"),
        ("http://maps.example.com:22/", "Port 22"),
        ("/", "too often"),
    ],
)
def test_redirects_are_checked(site: WebServer, place: str, message: str) -> None:
    site.routes["/"] = _to(place)

    def resolve(host: str, _port: int) -> list[str]:
        return ["127.0.0.1"] if host == HOST else ["10.0.0.1"]

    with pytest.raises(WebError, match=message):
        _client(site.rules(resolve=resolve)).read(site.url("/"))
    assert len(site.requests) == (6 if place == "/" else 1)


# --- answers


def test_description(site: WebServer) -> None:
    headers = {"Content-Disposition": 'attachment; filename="../a.gpkg"'}
    site.routes["/"] = Answer(b"abc", "Text/CSV; charset=utf-8", headers=headers)
    page, _ = _client(site.rules()).read(site.url("/"))
    assert (page.content_type, page.filename, page.size) == ("text/csv", "../a.gpkg", 3)


def test_errors_of_the_server(site: WebServer) -> None:
    with pytest.raises(WebError, match="answered with error 404"):
        _client(site.rules()).read(site.url("/missing"))


def test_size(site: WebServer) -> None:
    site.routes["/"] = Answer(b"x" * 1000)
    client = _client(site.rules(max_bytes=1500))
    with pytest.raises(WebError, match="larger than"):
        client.read(site.url("/"), limit=999)
    client.read(site.url("/"))
    # The limit counts for all requests together.
    with pytest.raises(WebError, match="larger than"):
        client.read(site.url("/"))


def test_packed_data(site: WebServer) -> None:
    data = bytes(range(256)) * 3000
    headers = {"Content-Encoding": "gzip"}
    site.routes["/"] = Answer(gzip.compress(data), headers=headers)
    assert _client(site.rules()).read(site.url("/"))[1] == data
    site.routes["/"] = Answer(gzip.compress(bytes(50_000_000)), headers=headers)
    with pytest.raises(WebError, match="larger than"):
        _client(site.rules(max_bytes=1_000_000)).read(site.url("/"))
    site.routes["/"] = Answer(gzip.compress(data)[:-20], headers=headers)
    with pytest.raises(WebError, match="ended before"):
        _client(site.rules()).read(site.url("/"))
    for encoding in ("br", "gzip, gzip"):
        site.routes["/"] = Answer(b"x", headers={"Content-Encoding": encoding})
        with pytest.raises(WebError):
            _client(site.rules()).read(site.url("/"))


def _short(handler: http.server.BaseHTTPRequestHandler) -> None:
    handler.wfile.write(b"HTTP/1.0 200 OK\r\nContent-Length: 10\r\n\r\nabc")


def _no_http(handler: http.server.BaseHTTPRequestHandler) -> None:
    handler.wfile.write(b"SSH-2.0-OpenSSH_9.9\r\n")


def _slow(handler: http.server.BaseHTTPRequestHandler) -> None:
    """Send one byte after the other, so that no read waits for long."""
    handler.wfile.write(b"HTTP/1.0 200 OK\r\nX: ")
    for _ in range(600):
        handler.wfile.write(b"x")
        time.sleep(0.05)


def test_broken_answers(site: WebServer) -> None:
    site.routes["/"] = Answer(send=_short)
    with pytest.raises(WebError, match="ended before"):
        _client(site.rules()).read(site.url("/"))
    site.routes["/"] = Answer(send=_no_http)
    with pytest.raises(WebError, match="connection to the server failed") as error:
        _client(site.rules()).read(site.url("/"))
    assert "SSH" not in str(error.value)


def test_time(site: WebServer) -> None:
    site.routes["/"] = Answer(send=_slow)
    begin = time.monotonic()
    with pytest.raises(WebError, match="took too long"):
        _client(site.rules(seconds=0.5)).read(site.url("/"))
    assert time.monotonic() - begin < 5


def test_cancel(site: WebServer) -> None:
    site.routes["/"] = Answer(send=_slow)
    context = RunContext()
    timer = threading.Timer(0.5, context.cancel)
    timer.start()
    begin = time.monotonic()
    with pytest.raises(CancelledError):
        _client(site.rules(), context).read(site.url("/"))
    assert time.monotonic() - begin < 5


# --- TLS


@pytest.fixture
def certificate(tmp_path: Path) -> tuple[Path, Path]:
    """A certificate for the test host that nobody else trusts."""
    if shutil.which("openssl") is None:
        pytest.skip("openssl not found")
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        [
            *("openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes"),
            *("-keyout", str(key), "-out", str(cert), "-days", "2"),
            *("-subj", f"/CN={HOST}", "-addext", f"subjectAltName=DNS:{HOST}"),
        ],
        check=True,
        capture_output=True,
    )
    return cert, key


def test_certificates(certificate: tuple[Path, Path]) -> None:
    cert, key = certificate
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(cert, key)
    trusting = ssl.create_default_context(cafile=str(cert))
    with serve(server) as site:
        site.routes["/"] = Answer(b"x")
        site.routes["/plain"] = _to(f"http://{HOST}:{site.port}/")
        rules = site.rules(tls=trusting)
        page, data = _client(rules).read(site.url("/"))
        assert (page.url, data) == (site.url("/"), b"x")
        with pytest.raises(WebError, match="without encryption"):
            _client(rules).read(site.url("/plain"))
        # Another host name, and an authority that is not known.
        with pytest.raises(WebError, match="certificate of the server is not valid"):
            _client(rules).read(site.url("/", host="other.example.com"))
        with pytest.raises(WebError, match="certificate of the server is not valid"):
            _client(dataclasses.replace(rules, tls=None)).read(site.url("/"))
        assert len(site.requests) == 2


def test_no_tls(site: WebServer) -> None:
    with pytest.raises(WebError, match="connection to the server failed"):
        _client(site.rules()).read(f"https://{HOST}:{site.port}/")
