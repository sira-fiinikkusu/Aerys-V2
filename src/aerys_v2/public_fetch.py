"""Fetch a link somebody gave her, from the internet only (#349).

A link can come from anyone: a guest, a web page, a mail. Her host also sits on the home network, where some pages have no
password, so a plain fetch would let a link (or a public link that redirects) read those pages back to whoever asked.
Every hop is checked before it is fetched, and the connection goes to the very address that was checked, so a name cannot
answer "public" to the check and "home" to the fetch.
"""
from __future__ import annotations

import io
import ipaddress
import socket
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

MAX_HOPS = 6
_V6_INTERNET = ipaddress.ip_network("2000::/3")            # all of the IPv6 internet handed out so far
_HOME_NAMES = (".localhost", ".local", ".lan", ".internal", ".home", ".home.arpa")


class TooBig(Exception):
    """The file is larger than the caller takes. Raised before the rest of it is downloaded."""


@dataclass(frozen=True)
class Fetched:
    status_code: int
    content: bytes
    content_type: str = ""


class NotPublic(Exception):
    """The link, or somewhere it redirects to, is not on the public internet."""


def _public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    mapped = getattr(ip, "ipv4_mapped", None) or getattr(ip, "sixtofour", None)
    if mapped is not None and not (mapped.is_global and not mapped.is_multicast):
        return False
    if ip.version == 6 and ip not in _V6_INTERNET:         # 64:ff9b::192.168.1.1 and other ways to write a home address
        return False
    return ip.is_global and not ip.is_multicast


def addresses(host: str, port: int) -> list[str]:
    """Every address HOST answers with (the seam the tests replace)."""
    return [ai[4][0] for ai in socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)]


def checked_address(url: str, resolve: Callable[[str, int], list[str]] | None = None) -> str:
    """The public address to connect to for URL, or NotPublic. One home address among several refuses them all."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower().rstrip(".")
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        raise NotPublic("not a valid link") from None
    if parts.scheme not in ("http", "https") or not host:
        raise NotPublic("only http and https links can be opened")
    if "\\" in url or any(ord(c) < 32 or ord(c) == 127 for c in url):
        raise NotPublic("not a valid link")
    if host == "localhost" or host.endswith(_HOME_NAMES):
        raise NotPublic("it is on the home network")
    try:
        found = [str(ipaddress.ip_address(host))]
    except ValueError:
        try:
            found = (resolve or addresses)(host, port)
        except OSError:
            raise httpx.ConnectError(f"{host} could not be found") from None
    if not found:
        raise httpx.ConnectError(f"{host} could not be found")
    if not all(_public(a) for a in found):
        raise NotPublic("it is on the home network")
    return next((a for a in found if ":" not in a), found[0])       # IPv4 first: her container has no IPv6


def _body(response: httpx.Response, max_bytes: int) -> bytes:
    """The body as it unpacks, stopped as soon as it is over MAX_BYTES (a small packed file can unpack to a huge one)."""
    said = response.headers.get("content-length", "")
    if said.isascii() and said.isdigit() and int(said) > max_bytes:
        raise TooBig
    data = io.BytesIO()                 # its getvalue() hands the bytes over without a second copy (100 MB each, Stitch 12/26)
    for chunk in response.iter_bytes(65536):
        data.write(chunk)
        if data.tell() > max_bytes:
            raise TooBig
    return data.getvalue()


def get_public(http: httpx.Client, url: str, *, max_bytes: int,
               resolve: Callable[[str, int], list[str]] | None = None) -> Fetched:
    """GET URL, following redirects one checked hop at a time. Raises NotPublic, TooBig, httpx's own errors, or
    ValueError for a link (his or a redirect's) that is no link at all."""
    current = httpx.URL(url)
    for _hop in range(MAX_HOPS):
        address = checked_address(str(current), resolve)
        # Connect to the checked address; the site still sees its own name (Host, and the name on its certificate).
        # Many sites share one address, so nothing is carried from one to the next: no kept connection, no cookie.
        request = http.build_request("GET", current.copy_with(host=address),
                                     headers={"Host": current.netloc.decode("ascii"), "Connection": "close"},
                                     extensions={"sni_hostname": current.raw_host.decode("ascii")})
        request.headers.pop("cookie", None)
        response = http.send(request, follow_redirects=False, stream=True)
        try:
            if not response.has_redirect_location:
                return Fetched(response.status_code, _body(response, max_bytes) if response.status_code < 400 else b"",
                               response.headers.get("content-type", ""))
            current = current.join(response.headers["location"])
        finally:
            response.close()
    raise httpx.TooManyRedirects(f"more than {MAX_HOPS} redirects")
