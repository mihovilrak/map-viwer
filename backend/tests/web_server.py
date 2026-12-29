"""A web server for tests, and rules that let tools reach it."""

from __future__ import annotations

import contextlib
import dataclasses
import http.server
import ssl
import threading
import urllib.parse
from collections.abc import Callable, Generator, Mapping

from mapviewer.web import WebRules

HOST = "maps.example.com"


@dataclasses.dataclass
class Answer:
    """What the server sends."""

    body: bytes = b""
    type: str = "application/json"
    status: int = 200
    headers: Mapping[str, str] = dataclasses.field(default_factory=dict)
    send: Callable[[http.server.BaseHTTPRequestHandler], None] | None = None
    """Writes the whole answer by itself."""


Route = Answer | Callable[[dict[str, str]], Answer]


class WebServer:
    """Answers the requests for the given paths, and remembers them."""

    def __init__(self) -> None:
        self.routes: dict[str, Route] = {}
        self.requests: list[str] = []
        self.hosts: list[str] = []
        self.port = 0
        self.scheme = "http"

    def url(self, path: str, host: str = HOST) -> str:
        return f"{self.scheme}://{host}:{self.port}{path}"

    def rules(self, **changes: object) -> WebRules:
        """Rules that find every host here and allow only this server."""
        rules = WebRules(
            resolve=lambda _host, _port: ["127.0.0.1"],
            allowed=lambda address: address == "127.0.0.1",
            seconds=20,
        )
        return dataclasses.replace(rules, **changes)


@contextlib.contextmanager
def serve(tls: ssl.SSLContext | None = None) -> Generator[WebServer]:
    """Run a server while the block lasts."""
    site = WebServer()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            site.requests.append(self.path)
            site.hosts.append(self.headers["Host"])
            parts = urllib.parse.urlsplit(self.path)
            route = site.routes.get(parts.path, Answer(status=404))
            query = {k.lower(): v for k, v in urllib.parse.parse_qsl(parts.query)}
            answer = route if isinstance(route, Answer) else route(query)
            with contextlib.suppress(OSError):
                if answer.send is not None:
                    answer.send(self)
                    return
                self.send_response(answer.status)
                self.send_header("Content-Type", answer.type)
                self.send_header("Content-Length", str(len(answer.body)))
                for name, value in answer.headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(answer.body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    site.port = server.server_port
    if tls is not None:
        server.socket = tls.wrap_socket(server.socket, server_side=True)
        site.scheme = "https"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield site
    finally:
        server.shutdown()
        server.server_close()
