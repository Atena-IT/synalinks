# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

"""Multimodal content types.

A modality is just a *content part* of a `Message`: the OpenAI/litellm
chat-completion `content` is either a string or a list of parts, and an image
or an audio clip is one of those parts. So multimodal input is plain
chat-completion: `Image` and `Audio` are special types you drop straight into
a `ChatMessage`'s content list, mixed with the text that usually goes with
them:

```python
synalinks.ChatMessage(
    role="user",
    content=[
        "What is in this picture? Answer in one sentence.",
        synalinks.Image(url="https://example.com/cat.png"),
    ],
)
```

`ChatMessage` normalizes each element to its wire part (a plain `str` becomes a
`text` part, an `Image`/`Audio` becomes its own part), so the message stays a
strict chat-completion message and flows through the normal generator path.

## Two ways a source becomes a payload

A `url` or `path` is just a *reference*; at some point the actual bytes have to
be read and inlined as a base64 ``data:`` URI so every provider, including
local ones that cannot fetch a URL themselves, receives the same self-contained
payload. There are two moments that can happen, for two different use cases:

1. **At construction**, when you build an `Image(url=...)` / `Audio(path=...)`
   in Python. The bytes are fetched/read immediately, so an unreachable source
   fails loudly right where it is written and the object is reusable without
   re-fetching. This is the right default for hand-written, interactive use.

2. **Per batch, at inference**, for content built from raw JSON rather than the
   Python constructor: most importantly `Dataset` rows, which go through
   `ChatMessages.model_validate_json(...)`. There the `image_url`/`input_audio`
   parts stay as lightweight **references** (a `url`/`path`), so a dataset of a
   million images never inlines a million payloads into memory. Resolution is
   deferred to `resolve_content_media`, which the language model calls on the
   messages it is about to send; i.e. only the current batch's media is ever
   resolved at once, and it is freed as soon as the request goes out.

A payload already inline (base64 `data`, or a ``data:`` URI) is left untouched
by both paths, so the per-batch resolver is a no-op on construction-resolved
content.

## Media URLs reach public addresses only

A source URL usually comes from data (a dataset row, a tool's output), not from
the program's author, and the bytes it returns are sent to the model's
provider. So an ``http(s)`` source is fetched only when its host resolves to
public addresses: the connection goes to the address checked (a second lookup
cannot move it, DNS rebinding), and every redirect is checked again. A private,
loopback, link-local or shared address raises `PermissionError`. A source is read
up to 50 MiB, litellm's own cap on a media URL, and refused past it. Set
``SYNALINKS_ALLOW_PRIVATE_MEDIA=1`` where every source is trusted (media served
on the local network); it is read at each fetch, from `os.environ`.

Adding a modality (video, documents, ...) is a new `DataModel` here with a
`to_content_part()` method; nothing else in the stack needs to change.
"""

import asyncio
import base64
import ipaddress
import mimetypes
import os
import socket
import time
from typing import Optional

import httpx
from pydantic import Field
from pydantic import model_validator

from synalinks.src.api_export import synalinks_export
from synalinks.src.backend.pydantic.core import DataModel

# Marker key carrying a not-yet-resolved source (url/path) on a content part
# whose wire shape has no natural URL slot (e.g. `input_audio`). The per-batch
# resolver consumes and removes it before the part reaches the provider.
_SOURCE_KEY = "_synalinks_source"

# Directories deferred `file://`/`path` media references may be read from.
_MEDIA_ROOTS = set()


@synalinks_export(
    [
        "synalinks.backend.allow_media_root",
        "synalinks.allow_media_root",
    ]
)
def allow_media_root(root):
    """Allow deferred local media references under `root` to be read.

    Message content built from raw data (dataset rows, user input to a
    deployed program, tool output) may point an `image_url`/`input_audio` part
    at a local file (a ``file://`` URL or a `path`). The language model reads
    and uploads it to the provider just before the call, so such a reference
    is only honoured when it resolves (symlinks followed) inside an allowed
    root; anything else raises `PermissionError`. `ImageFolderDataset` allows
    its own `root`. Media built in Python (`Image(path=...)`) is not affected.

    Example:

    ```python
    synalinks.allow_media_root("./photos")
    ```

    Args:
        root (str): The directory to allow.
    """
    _MEDIA_ROOTS.add(os.path.realpath(root))


# Lifts the public-address rule on media URLs (see the module docstring).
ALLOW_PRIVATE_MEDIA = "SYNALINKS_ALLOW_PRIVATE_MEDIA"
# httpx's own limit when it follows redirects.
_MAX_REDIRECTS = 20
# Each hop on its own connection: a TLS session made for one host carries no other.
_ONE_SHOT = httpx.Limits(max_keepalive_connections=0)
# litellm's own cap on a media URL it downloads; a source is read up to it, no further.
_MAX_MEDIA_BYTES = 50 * 1024 * 1024
# The whole fetch, every hop and the body together: httpx's timeouts bound one
# read at a time, so a server sending a byte per read never ends on its own.
_MAX_MEDIA_SECONDS = 60.0
# Addresses that carry an IPv4 one: a NAT64 gateway (RFC 6052) forwards to it,
# and a host may treat an IPv4-compatible one the same, so each is judged by
# the IPv4 address it holds, not as the global IPv6 address it looks like.
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_IPV4_COMPATIBLE = ipaddress.ip_network("::/96")


def _public(ip):
    """Whether `ip` is a public address, looking through the IPv4 one it may carry."""
    ip = getattr(ip, "ipv4_mapped", None) or ip
    if ip.version == 6 and (ip in _NAT64 or ip in _IPV4_COMPATIBLE):
        return ipaddress.ip_address(int(ip) & 0xFFFFFFFF).is_global
    return ip.is_global


def _pinned(url):
    """The request that fetches `url`, as `(url, headers, extensions)`.

    Unless `SYNALINKS_ALLOW_PRIVATE_MEDIA=1`, the host must resolve to public
    addresses only, and the request goes to the first of them, with the
    original `Host` and TLS name, so no later lookup decides where it lands.

    Raises:
        PermissionError: If the host does not resolve, or resolves to a
            private, loopback, link-local or shared address.
    """
    url = httpx.URL(url)
    if url.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported media source scheme: {url.scheme!r}")
    if os.environ.get(ALLOW_PRIVATE_MEDIA, "").strip() == "1":
        return url, {}, {}
    host = url.raw_host.decode("ascii")
    port = url.port or (443 if url.scheme == "https" else 80)
    try:
        found = [
            i[4][0] for i in socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
        ]
        if not found:
            raise OSError("no address")
    except (OSError, UnicodeError) as e:
        raise PermissionError(f"Media host {host!r} does not resolve") from e
    for address in found:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
        if not _public(ip):
            raise PermissionError(
                f"Media host {host!r} points at a private, loopback or link-local "
                f"address; set {ALLOW_PRIVATE_MEDIA}=1 to allow it"
            )
    headers = {"Host": url.netloc.decode("ascii")}
    extensions = {"sni_hostname": host} if url.scheme == "https" else {}
    return url.copy_with(host=found[0].split("%", 1)[0]), headers, extensions


def _next_url(url, response):
    """Where a redirect `response` to a request for `url` points, or None."""
    if not response.has_redirect_location:
        return None
    return str(httpx.URL(url).join(response.headers["location"]))


def _mime(url, response):
    """A fetched source's mime type, once its status says it was found."""
    response.raise_for_status()
    mime = response.headers.get("content-type") or mimetypes.guess_type(url)[0]
    return mime.split(";")[0].strip() if mime else None


def _kept(body, chunk):
    """Add `chunk` to `body`, refusing a source past `_MAX_MEDIA_BYTES`."""
    body += chunk
    if len(body) > _MAX_MEDIA_BYTES:
        raise ValueError(f"Media source is larger than {_MAX_MEDIA_BYTES} bytes")


def _in_time(deadline):
    """Raise `TimeoutError` once the `time.monotonic()` `deadline` has passed."""
    if time.monotonic() > deadline:
        raise TimeoutError(
            f"Media source took longer than {_MAX_MEDIA_SECONDS:g} seconds to fetch"
        )


def _fetch_url(url):
    """Fetch an ``http(s)`` source synchronously, returning ``(bytes, mime)``.

    Redirects are followed here, not by httpx, so each hop is checked again.
    """
    deadline = time.monotonic() + _MAX_MEDIA_SECONDS
    with httpx.Client(limits=_ONE_SHOT) as client:
        for _ in range(_MAX_REDIRECTS + 1):
            _in_time(deadline)
            target, headers, extensions = _pinned(url)
            with client.stream(
                "GET", target, headers=headers, extensions=extensions
            ) as response:
                if (location := _next_url(url, response)) is None:
                    mime, body = _mime(url, response), bytearray()
                    for chunk in response.iter_bytes():
                        _kept(body, chunk)
                        _in_time(deadline)
                    return bytes(body), mime
            url = location
    raise httpx.TooManyRedirects("Too many redirects fetching a media source")


def _read_file(path):
    """Read a local file, returning ``(bytes, mime)``."""
    with open(path, "rb") as f:
        return f.read(), mimetypes.guess_type(path)[0]


def _read_source(url, path):
    """Resolve a `url`/`path` source to ``(bytes, mime)`` synchronously.

    Returns `None` when there is nothing to fetch: no source, or a `url` that
    is already an inline ``data:`` URI.
    """
    if path is not None:
        return _read_file(os.path.abspath(path))
    if url and url.startswith(("http://", "https://")):
        return _fetch_url(url)
    if url and url.startswith("file://"):
        return _read_file(url[len("file://") :])
    return None


@synalinks_export(
    [
        "synalinks.backend.Image",
        "synalinks.Image",
    ]
)
class Image(DataModel):
    """An image content part for a chat message.

    Provide exactly one source: a `url` (``http(s)://`` or a ``data:`` URI), a
    local file `path`, or raw base64 `data` (with its `mime_type`). Drop it
    into a `ChatMessage`'s content list next to the accompanying text. A
    `url`/`path` is resolved to the actual payload at construction (see the
    module docstring).
    """

    url: Optional[str] = Field(
        default=None,
        description="An http(s) URL or a `data:` URI pointing to the image.",
    )
    path: Optional[str] = Field(
        default=None,
        description="A local file path to the image; read at construction.",
    )
    data: Optional[str] = Field(
        default=None,
        description="Raw base64-encoded image bytes (used with `mime_type`).",
    )
    mime_type: Optional[str] = Field(
        default=None,
        description="The image MIME type, e.g. `image/png` (used with `data`).",
    )

    @model_validator(mode="after")
    def _inline_source(self):
        """Fetch/read a `url`/`path` source and inline it as base64 `data`.

        Runs once, at construction. A source already inline (base64 `data` or
        a ``data:`` URI in `url`) is left untouched.
        """
        if self.data is not None:
            return self
        read = _read_source(self.url, self.path)
        if read is not None:
            raw, mime = read
            self.data = base64.b64encode(raw).decode("ascii")
            if self.mime_type is None:
                self.mime_type = mime
        return self

    def to_content_part(self):
        """Render this image as an OpenAI/litellm `image_url` content part.

        A resolved image emits an inline base64 ``data:`` URI; a bare ``data:``
        URI `url` is passed through as-is.
        """
        if self.data:
            mime = self.mime_type or "image/png"
            return {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{self.data}"},
            }
        return {"type": "image_url", "image_url": {"url": self.url}}


@synalinks_export(
    [
        "synalinks.backend.Audio",
        "synalinks.Audio",
    ]
)
class Audio(DataModel):
    """An audio content part for a chat message.

    Provide a source (a `url`, a local file `path`, or raw base64 `data`) and
    a container `format` (e.g. ``"wav"`` or ``"mp3"``). The chat-completion
    `input_audio` part carries inline base64 only, so a `url`/`path` is fetched
    and inlined at construction.
    """

    url: Optional[str] = Field(
        default=None,
        description="An http(s) URL pointing to the audio; fetched at construction.",
    )
    path: Optional[str] = Field(
        default=None,
        description="A local file path to the audio; read at construction.",
    )
    data: Optional[str] = Field(
        default=None,
        description="Raw base64-encoded audio bytes.",
    )
    format: Optional[str] = Field(
        default=None,
        description="The audio container format, e.g. `wav` or `mp3`.",
    )

    @model_validator(mode="after")
    def _inline_source(self):
        """Fetch/read a `url`/`path` source and inline it as base64 `data`.

        Runs once, at construction. A payload already given as base64 `data` is
        left untouched.
        """
        if self.data is not None:
            return self
        read = _read_source(self.url, self.path)
        if read is not None:
            raw, _ = read
            self.data = base64.b64encode(raw).decode("ascii")
        return self

    def to_content_part(self):
        """Render this audio as an OpenAI/litellm `input_audio` content part."""
        return {
            "type": "input_audio",
            "input_audio": {"data": self.data, "format": self.format},
        }


def _normalize_content_element(element):
    """Map one content-list element to its chat-completion wire part.

    A `str` becomes a `text` part, anything exposing `to_content_part()` (an
    `Image`/`Audio`) becomes its own part, and an already-shaped `dict` is kept
    verbatim.
    """
    if isinstance(element, str):
        return {"type": "text", "text": element}
    to_part = getattr(element, "to_content_part", None)
    if callable(to_part):
        return to_part()
    return element


def normalize_content(content):
    """Normalize a `ChatMessage.content` value to its chat-completion shape.

    A plain string or a non-list value is returned unchanged; a list has each
    element mapped through `_normalize_content_element`.
    """
    if isinstance(content, list):
        return [_normalize_content_element(e) for e in content]
    return content


async def _read_source_async(source):
    """Fetch a not-yet-inlined source, returning ``(raw_bytes, mime_type)``."""
    if source.startswith("file://"):
        path = os.path.realpath(source[len("file://") :])
        if not any(os.path.commonpath([path, root]) == root for root in _MEDIA_ROOTS):
            raise PermissionError(
                f"Media file {path!r} is outside the allowed media roots; "
                "call `synalinks.allow_media_root(directory)` to allow it."
            )
        return _read_file(path)
    if source.startswith(("http://", "https://")):
        deadline = time.monotonic() + _MAX_MEDIA_SECONDS
        async with httpx.AsyncClient(limits=_ONE_SHOT) as client:
            for _ in range(_MAX_REDIRECTS + 1):
                _in_time(deadline)
                target, headers, extensions = await asyncio.to_thread(_pinned, source)
                async with client.stream(
                    "GET", target, headers=headers, extensions=extensions
                ) as response:
                    if (location := _next_url(source, response)) is None:
                        mime, body = _mime(source, response), bytearray()
                        async for chunk in response.aiter_bytes():
                            _kept(body, chunk)
                            _in_time(deadline)
                        return bytes(body), mime
                source = location
        raise httpx.TooManyRedirects("Too many redirects fetching a media source")
    raise ValueError(f"Unsupported media source: {source!r}")


async def _resolve_image_part(part):
    """Inline an `image_url` part whose url is an ``http(s)``/``file://`` ref."""
    url = part.get("image_url", {}).get("url")
    if not url or url.startswith("data:"):
        return part
    raw, mime = await _read_source_async(url)
    encoded = base64.b64encode(raw).decode("ascii")
    part["image_url"]["url"] = f"data:{mime or 'image/png'};base64,{encoded}"
    return part


async def _resolve_audio_part(part):
    """Inline an `input_audio` part carrying a deferred `url`/`path` source.

    The wire `input_audio` shape has only `data`/`format`, so a dataset row
    points at the audio with a `url`, a `path`, or the `_SOURCE_KEY` marker;
    whichever is present is read, base64-encoded into `data`, and removed.
    """
    audio = part.get("input_audio", {})
    if audio.get("data"):
        return part
    path = audio.pop("path", None)
    source = audio.pop("url", None) or audio.pop(_SOURCE_KEY, None)
    if path is not None:
        source = f"file://{os.path.abspath(path)}"
    if not source:
        return part
    raw, _ = await _read_source_async(source)
    audio["data"] = base64.b64encode(raw).decode("ascii")
    return part


async def resolve_content_media(messages):
    """Resolve every deferred media reference in `messages` to an inline payload.

    `messages` is a list of chat-completion wire dicts (one batch's worth). Any
    `image_url` part pointing at an ``http(s)``/``file://`` source, and any
    `input_audio` part carrying a deferred `url`/`path`/marker source, is
    fetched/read and inlined as base64. Parts that are already inline (a
    ``data:`` URI or base64 `data`, e.g. content built from a constructed
    `Image`/`Audio`) are left untouched, so construction-resolved messages and
    text-only conversations pay nothing.
    """
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "image_url":
                await _resolve_image_part(part)
            elif part.get("type") == "input_audio":
                await _resolve_audio_part(part)
    return messages


def place_tool_result_media(messages, native, vision, audio):
    """Put the images and audio of tool results where the provider takes them.

    `messages` is a list of chat-completion wire dicts. A tool message whose
    content lists `image_url` / `input_audio` parts (a tool that returned
    media) keeps its images when the model takes images in a tool result
    (`native`: Claude, Gemini 3) and reads images at all (`vision`). Every
    other part is taken out of the tool result, which
    becomes plain text: media the model takes moves to a `user` message
    right after the run of tool messages (the only role that takes it on
    the OpenAI-style APIs, and the only one litellm maps audio from), media
    it does not take is dropped, with a note in the tool result either way.

    Args:
        messages (list): The chat-completion wire messages.
        native (bool): Whether the model takes images in tool results.
        vision (bool): Whether the model accepts images at all.
        audio (bool): Whether the model accepts audio at all.

    Returns:
        (list): The adapted messages; `messages` itself is left untouched.
    """
    adapted = []
    moved = []
    for message in messages:
        if moved and message.get("role") != "tool":
            adapted.append({"role": "user", "content": moved})
            moved = []
        content = message.get("content")
        if message.get("role") != "tool" or not isinstance(content, list):
            adapted.append(message)
            continue
        images = [part for part in content if part.get("type") == "image_url"]
        clips = [part for part in content if part.get("type") == "input_audio"]
        kept = images if native and vision else []
        if not clips and len(kept) == len(images):
            adapted.append(message)
            continue
        notes = []
        for parts, kind, accepted in (
            ([] if kept else images, "image", vision),
            (clips, "audio clip", audio),
        ):
            if not parts:
                continue
            if accepted:
                if not moved:
                    moved.append(
                        {
                            "type": "text",
                            "text": "The media returned by the tool calls above:",
                        }
                    )
                moved.extend(parts)
                notes.append(f"[{len(parts)} {kind}(s) attached in the next message]")
            else:
                notes.append(
                    f"[{len(parts)} {kind}(s) omitted: this model does not accept them]"
                )
        text = "".join(part.get("text", "") for part in content)
        text = "\n".join([text, *notes])
        adapted.append(
            {
                **message,
                "content": [{"type": "text", "text": text}, *kept] if kept else text,
            }
        )
    if moved:
        adapted.append({"role": "user", "content": moved})
    return adapted
