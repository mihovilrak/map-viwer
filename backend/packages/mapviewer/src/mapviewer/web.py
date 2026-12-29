"""Load files from web addresses that users typed. Needs only the standard library.

The server that runs the tools can often reach others that its users cannot: in its
own network, or the one that hands out the keys of a cloud machine. So that nobody
gets there through a tool:

* only ``http`` and ``https`` addresses without a password are used;
* the host name is looked up once, every address found has to be public, and the
  connection goes to exactly that address, so a second look-up cannot change it;
* each redirect, and each link that a tool follows, is checked in the same way;
* settings for proxies in the environment are ignored: a proxy would look up the
  name by itself;
* the error is the same for a host that does not exist and one that is not public.

GDAL does none of this, so it never gets an address, only the files.
"""

from __future__ import annotations

import contextlib
import dataclasses
import email.message
import http.client
import io
import ipaddress
import socket
import ssl
import threading
import time
import urllib.parse
import zlib
from collections.abc import Callable, Generator, Sequence
from typing import BinaryIO

from mapviewer.context import RunContext
from mapviewer.errors import ToolError

_REDIRECTS = (301, 302, 303, 307, 308)
_CHUNK = 64 * 1024
_POLL_SECONDS = 0.25
_CONNECT_SECONDS = 10.0
_ADDRESSES = 4
"""Most addresses of a host that are tried."""

_MAX_URL = 4000
_UNRESERVED = "%/:=&?~+!$,;'@()*[]|"
_AGENT = "MapViewer"

_NOT_PUBLIC = tuple(
    ipaddress.ip_network(text)
    for text in (
        "168.63.129.16/32",  # services of Azure for its machines
        "192.88.99.0/24",  # relays for IPv6 in IPv4
        "2001::/23",  # special uses, such as Teredo, which holds an IPv4 address
        "2001:db8::/32",
        "2002::/16",  # 6to4, which holds an IPv4 address
        "3fff::/20",
    )
)
"""Not for the public, in addition to what the standard library knows."""

_PUBLIC_IPV6 = ipaddress.ip_network("2000::/3")
"""All public IPv6 addresses. The others include NAT64 and mapped IPv4 addresses."""


class WebError(ToolError):
    """Something could not be loaded from the web."""


def is_public(address: str) -> bool:
    """Whether an IP address belongs to the public internet.

    Example:
        >>> [is_public(a) for a in ("9.9.9.9", "10.0.0.1", "169.254.169.254")]
        [True, False, False]
        >>> [is_public(a) for a in ("2620:fe::fe", "::1", "::ffff:9.9.9.9")]
        [True, False, False]
    """
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and (
        ip.scope_id is not None or ip not in _PUBLIC_IPV6
    ):
        return False
    return (
        ip.is_global
        and not ip.is_multicast
        and not ip.is_reserved
        and not any(ip.version == net.version and ip in net for net in _NOT_PUBLIC)
    )


def look_up(host: str, port: int) -> list[str]:
    """Return the IP addresses of a host.

    Raises:
        OSError: If there are none.
    """
    found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(str(item[4][0]) for item in found))


@dataclasses.dataclass(slots=True, frozen=True)
class WebRules:
    """What may be loaded from the web.

    Attributes:
        max_bytes: Most bytes that one tool may load, unpacked.
        seconds: Longest time that all its requests together may take.
        redirects: Most redirects of one request.
        resolve: Returns the IP addresses of a host and port.
        allowed: Whether a connection to an IP address is allowed.
        ports: Allowed ports below 1024; those above are used by many map servers.
        tls: Settings for ``https``; the usual checks if left out.
    """

    max_bytes: int = 512 * 1024**2
    seconds: float = 900.0
    redirects: int = 5
    resolve: Callable[[str, int], Sequence[str]] = look_up
    allowed: Callable[[str], bool] = is_public
    ports: tuple[int, ...] = (80, 443)
    tls: ssl.SSLContext | None = None


@dataclasses.dataclass(slots=True, frozen=True)
class Page:
    """An answer from the web.

    Attributes:
        url: Address after redirects.
        content_type: Such as ``application/json``; empty if the server did not say.
        filename: Name the server suggests; not to be trusted.
        size: Number of bytes, unpacked.
    """

    url: str
    content_type: str
    filename: str
    size: int


@dataclasses.dataclass(slots=True, frozen=True)
class _Target:
    """A checked address."""

    url: str
    secure: bool
    host: str
    port: int
    path: str


def parse_url(url: str) -> _Target:
    """Check the form of an address.

    Raises:
        WebError: If it is not one that can be loaded.
    """
    url = url.strip()
    if len(url) > _MAX_URL:
        raise WebError("The address is too long")
    if not url.isprintable() or " " in url or "\\" in url:
        raise WebError("The address contains characters that are not allowed")
    try:
        parts = urllib.parse.urlsplit(url)
        host, port = parts.hostname, parts.port
        name = host.encode("idna").decode("ascii") if host else ""
    except ValueError:  # also raised for host names that cannot exist
        raise WebError("The address is not valid") from None
    if parts.scheme not in ("http", "https"):
        raise WebError("The address must start with https:// or http://")
    if "@" in parts.netloc:
        raise WebError("The address must not contain a user name or password")
    if not name:
        raise WebError("The address has no host name")
    secure = parts.scheme == "https"
    path = urllib.parse.quote(parts.path or "/", safe=_UNRESERVED)
    if parts.query:
        path += "?" + urllib.parse.quote(parts.query, safe=_UNRESERVED)
    if port is None:
        port = 443 if secure else 80
    return _Target(url.partition("#")[0], secure, name, port, path)


def with_query(url: str, **values: str | int) -> str:
    """Return an address with these parameters instead of others with their names.

    Names are compared without regard to upper and lower case. An empty value only
    removes the parameter.
    """
    parts = urllib.parse.urlsplit(url.strip())
    names = {name.lower() for name in values}
    query = [
        (k, v)
        for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in names
    ]
    query += [(k, str(v)) for k, v in values.items() if v != ""]
    return parts._replace(
        query=urllib.parse.urlencode(query, safe="/:,;"), fragment=""
    ).geturl()


def without_query(url: str) -> str:
    """Return an address for the log; its parameters can hold keys."""
    return url.partition("?")[0].partition("#")[0]


class WebClient:
    """Loads pages and files for one run of a tool; see the module for the rules."""

    def __init__(self, rules: WebRules, context: RunContext) -> None:
        """Start a client.

        Args:
            rules: What it may do; the limits count for all its requests.
            context: Stops the requests if the run is cancelled.
        """
        self._rules = rules
        self._context = context
        self._left = rules.max_bytes
        self._deadline = time.monotonic() + rules.seconds
        self._tls = rules.tls

    def read(
        self, url: str, *, accept: str = "*/*", limit: int = 32 * 1024**2
    ) -> tuple[Page, bytes]:
        """Load a document into memory.

        Args:
            url: The address.
            accept: Wanted types, for the ``Accept`` header.
            limit: Most bytes.

        Raises:
            CancelledError: If the run was cancelled.
            WebError: If it cannot be loaded.
        """
        buffer = io.BytesIO()
        page = self.save(url, buffer, accept=accept, limit=limit)
        return page, buffer.getvalue()

    def save(
        self, url: str, file: BinaryIO, *, accept: str = "*/*", limit: int | None = None
    ) -> Page:
        """Write what an address returns to a file; see :meth:`read`."""
        target = parse_url(url)
        for _ in range(self._rules.redirects + 1):
            result = self._request(target, file, accept, limit)
            if isinstance(result, Page):
                return result
            if target.secure and not result.secure:
                raise WebError("The server redirects to an address without encryption")
            target = result
        raise WebError("The server redirects too often")

    def _request(
        self, target: _Target, file: BinaryIO, accept: str, limit: int | None
    ) -> Page | _Target:
        """Send one request; returns the new address if the server redirects."""
        self._check()
        sock = self._connect(target)
        with contextlib.closing(sock), self._watched(sock):
            connection = http.client.HTTPConnection(target.host, target.port)
            connection.default_port = 443 if target.secure else 80
            connection.sock = self._encrypted(sock, target) if target.secure else sock
            connection.request(
                "GET",
                target.path,
                headers={
                    "Accept": accept,
                    "Accept-Encoding": "identity",
                    "User-Agent": _AGENT,
                    "Connection": "close",
                },
            )
            with contextlib.closing(connection), connection.getresponse() as response:
                if response.status in _REDIRECTS:
                    place = response.headers.get("Location", "")
                    # The bytes of a header are read as Latin-1.
                    with contextlib.suppress(UnicodeError):
                        place = place.encode("latin-1").decode("utf-8")
                    return parse_url(urllib.parse.urljoin(target.url, place))
                if response.status != 200:
                    raise WebError(f"The server answered with error {response.status}")
                size = self._copy(response, file, limit)
                return Page(target.url, *_description(response.headers), size=size)

    def _connect(self, target: _Target) -> socket.socket:
        """Look up a host, check its addresses, and connect to one of them."""
        rules = self._rules
        refused = WebError(
            f"{target.host} cannot be used: there is no such public web server"
        )
        if target.port < 1024 and target.port not in rules.ports:
            raise WebError(f"Port {target.port} cannot be used")
        try:
            addresses = list(rules.resolve(target.host, target.port))
        except (OSError, UnicodeError):
            raise refused from None
        # One that is not public is enough: a mixture is no ordinary web server.
        if not addresses or not all(rules.allowed(a) for a in addresses):
            raise refused
        for address in addresses[:_ADDRESSES]:
            self._check()
            family = socket.AF_INET6 if ":" in address else socket.AF_INET
            sock = socket.socket(family, socket.SOCK_STREAM)
            sock.settimeout(_CONNECT_SECONDS)
            try:
                # This is an IP address, so nothing is looked up again.
                sock.connect((address, target.port))
            except OSError:
                sock.close()
                continue
            sock.settimeout(None)  # from now on, _watched looks at the time
            return sock
        raise WebError(f"{target.host} does not answer")

    def _encrypted(self, sock: socket.socket, target: _Target) -> socket.socket:
        """Start TLS and check that the server is the one with this name."""
        if self._tls is None:
            self._tls = ssl.create_default_context()
        # Works on a copy of the handle, so that _watched can still end it.
        return self._tls.wrap_socket(sock.dup(), server_hostname=target.host)

    def _copy(
        self, response: http.client.HTTPResponse, file: BinaryIO, limit: int | None
    ) -> int:
        """Copy the body, unpacked, and count its bytes."""
        encoding = response.headers.get("Content-Encoding", "identity").strip().lower()
        if encoding not in ("", "identity", "gzip", "x-gzip"):
            raise WebError("The server sent the data in a form that cannot be read")
        unpack = zlib.decompressobj(31) if "gzip" in encoding else None
        limit = self._left if limit is None else min(limit, self._left)
        expected, received, size = response.length, 0, 0
        while data := response.read(_CHUNK):
            received += len(data)
            more = True
            while more:
                # Unpacked in small parts, so that a bomb is noticed in time.
                part = unpack.decompress(data, _CHUNK) if unpack else data
                size += len(part)
                if size > limit:
                    raise WebError(f"The data is larger than {limit / 1e6:,.0f} MB")
                file.write(part)
                data = unpack.unconsumed_tail if unpack else b""
                more = bool(data) or (unpack is not None and len(part) == _CHUNK)
        if (expected is not None and received < expected) or (
            unpack is not None and not unpack.eof
        ):
            raise WebError("The connection ended before all data had arrived")
        self._left -= size
        return size

    def _check(self) -> None:
        self._context.check_cancelled()
        if time.monotonic() > self._deadline:
            raise WebError("Loading the data took too long")

    @contextlib.contextmanager
    def _watched(self, sock: socket.socket) -> Generator[None]:
        """End a connection when the time is over or the run is cancelled.

        A time limit of the socket would not help against a server that sends one
        byte after the other. Errors of the connection become :class:`WebError`.
        """
        done = threading.Event()

        def watch() -> None:
            while not done.wait(_POLL_SECONDS):
                if self._context.cancelled or time.monotonic() > self._deadline:
                    with contextlib.suppress(OSError):
                        sock.shutdown(socket.SHUT_RDWR)
                    return

        thread = threading.Thread(target=watch, daemon=True)
        thread.start()
        try:
            yield
            # An answer without a length can look complete when it was cut off here.
            self._check()
        except ssl.SSLCertVerificationError as exc:
            self._check()
            raise WebError(
                f"The certificate of the server is not valid: {exc.verify_message}"
            ) from None
        except (OSError, http.client.HTTPException, zlib.error, ValueError):
            self._check()
            raise WebError("The connection to the server failed") from None
        finally:
            done.set()
            thread.join()


def _description(headers: email.message.Message) -> tuple[str, str]:
    """Return the type and the suggested file name of an answer."""
    type_ = headers.get("Content-Type", "").partition(";")[0].strip().lower()
    try:
        name = headers.get_filename() or ""
    except (ValueError, LookupError):
        name = ""
    return type_, name
