# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import base64
import contextlib
import functools
import os
import socket
from unittest import mock

import httpx

from synalinks.src import testing
from synalinks.src.backend.pydantic import media
from synalinks.src.backend.pydantic.common import ChatMessage
from synalinks.src.backend.pydantic.common import ChatMessages
from synalinks.src.backend.pydantic.media import _SOURCE_KEY
from synalinks.src.backend.pydantic.media import Audio
from synalinks.src.backend.pydantic.media import Image
from synalinks.src.backend.pydantic.media import _read_source_async
from synalinks.src.backend.pydantic.media import allow_media_root
from synalinks.src.backend.pydantic.media import normalize_content
from synalinks.src.backend.pydantic.media import resolve_content_media

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SAMPLE_IMAGE = os.path.join(_THIS_DIR, "..", "..", "..", "..", "guides", "traced_qa.png")
allow_media_root(os.path.dirname(_SAMPLE_IMAGE))

# A public address (example.com's), for hosts the tests resolve without a network.
_PUBLIC = "93.184.215.14"


def _resolving(hosts):
    """Patch DNS: each host in `hosts` resolves to its address; any other fails."""

    def getaddrinfo(host, port, *args, **kwargs):
        if host not in hosts:
            raise socket.gaierror(socket.EAI_NONAME, "not known")
        family = socket.AF_INET6 if ":" in hosts[host] else socket.AF_INET
        return [(family, socket.SOCK_STREAM, 6, "", (hosts[host], port))]

    return mock.patch("socket.getaddrinfo", getaddrinfo)


@contextlib.contextmanager
def _serving(handler):
    """Both httpx clients answer through `handler(request)`; DNS is the caller's."""
    transport = httpx.MockTransport(handler)
    with (
        mock.patch("httpx.Client", functools.partial(httpx.Client, transport=transport)),
        mock.patch(
            "httpx.AsyncClient", functools.partial(httpx.AsyncClient, transport=transport)
        ),
    ):
        yield


@contextlib.contextmanager
def _patched_httpx(content, content_type="image/png"):
    """Every media fetch, construction-time or per-batch, answers `content`; host
    `x` is public."""

    def handler(request):
        return httpx.Response(
            200, content=content, headers={"content-type": content_type}
        )

    with _serving(handler), _resolving({"x": _PUBLIC}):
        yield


class MediaContentPartTest(testing.TestCase):
    def test_image_part_from_data_uri_url_passes_through(self):
        self.assertEqual(
            Image(url="data:image/png;base64,AAAA").to_content_part(),
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        )

    def test_image_part_from_base64(self):
        self.assertEqual(
            Image(data="AAAA", mime_type="image/jpeg").to_content_part(),
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
        )

    def test_image_from_url_is_inlined_at_construction(self):
        with _patched_httpx(b"\x89PNG\r\n\x1a\n"):
            img = Image(url="http://x/y.png")
        expected = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
        self.assertEqual(img.data, expected)
        self.assertEqual(img.mime_type, "image/png")
        self.assertEqual(
            img.to_content_part(),
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{expected}"},
            },
        )

    def test_image_from_path_is_inlined_at_construction(self):
        img = Image(path=_SAMPLE_IMAGE)
        with open(_SAMPLE_IMAGE, "rb") as f:
            expected = base64.b64encode(f.read()).decode("ascii")
        self.assertEqual(img.data, expected)
        self.assertEqual(img.mime_type, "image/png")
        self.assertEqual(
            img.to_content_part()["image_url"]["url"],
            f"data:image/png;base64,{expected}",
        )

    def test_image_from_file_uri_is_inlined_at_construction(self):
        img = Image(url=f"file://{_SAMPLE_IMAGE}")
        with open(_SAMPLE_IMAGE, "rb") as f:
            expected = base64.b64encode(f.read()).decode("ascii")
        self.assertEqual(img.data, expected)
        self.assertEqual(img.mime_type, "image/png")

    def test_image_keeps_explicit_mime_type_over_detected(self):
        # An explicitly-set mime_type must survive the fetch, not be clobbered
        # by the response's content-type.
        with _patched_httpx(b"\x89PNG\r\n\x1a\n", content_type="image/png"):
            img = Image(url="http://x/y.png", mime_type="image/x-custom")
        self.assertEqual(img.mime_type, "image/x-custom")

    def test_audio_part_from_base64(self):
        self.assertEqual(
            Audio(data="AAAA", format="wav").to_content_part(),
            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
        )

    def test_audio_from_url_is_inlined_at_construction(self):
        with _patched_httpx(b"RIFFxxxx", content_type="audio/wav"):
            audio = Audio(url="http://x/a.wav", format="wav")
        expected = base64.b64encode(b"RIFFxxxx").decode("ascii")
        self.assertEqual(audio.data, expected)
        self.assertEqual(
            audio.to_content_part(),
            {"type": "input_audio", "input_audio": {"data": expected, "format": "wav"}},
        )

    def test_audio_from_path_is_inlined_at_construction(self):
        audio = Audio(path=_SAMPLE_IMAGE, format="wav")
        with open(_SAMPLE_IMAGE, "rb") as f:
            expected = base64.b64encode(f.read()).decode("ascii")
        self.assertEqual(audio.data, expected)


class NormalizeContentTest(testing.TestCase):
    def test_string_stays_string(self):
        self.assertEqual(normalize_content("hello"), "hello")

    def test_mixed_list_maps_each_element(self):
        with _patched_httpx(b"\x89PNG\r\n\x1a\n"):
            out = normalize_content(["question?", Image(url="http://x/y.png")])
        expected = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
        self.assertEqual(
            out,
            [
                {"type": "text", "text": "question?"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{expected}"},
                },
            ],
        )

    def test_existing_dict_parts_pass_through(self):
        parts = [{"type": "text", "text": "hi"}]
        self.assertEqual(normalize_content(parts), parts)

    def test_chat_message_normalizes_multimodal_content(self):
        with _patched_httpx(b"\x89PNG\r\n\x1a\n"):
            m = ChatMessage(
                role="user",
                content=["What is in this picture?", Image(url="http://x/y.png")],
            )
        expected = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
        self.assertEqual(
            m.content,
            [
                {"type": "text", "text": "What is in this picture?"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{expected}"},
                },
            ],
        )

    def test_chat_message_plain_string_unchanged(self):
        self.assertEqual(ChatMessage(role="user", content="hello").content, "hello")


class ResolveContentMediaTest(testing.TestCase):
    """The per-batch resolver: deferred refs in -> inline payloads out."""

    async def test_text_only_is_untouched(self):
        messages = [{"role": "user", "content": "hello"}]
        self.assertEqual(await resolve_content_media(messages), messages)

    async def test_data_uri_image_is_left_inline(self):
        part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        await resolve_content_media([{"role": "user", "content": [part]}])
        self.assertEqual(part["image_url"]["url"], "data:image/png;base64,AAAA")

    async def test_constructed_image_part_is_a_noop(self):
        # Content built from a constructed Image() is already inline; the
        # per-batch resolver must leave it byte-for-byte unchanged.
        part = Image(data="AAAA", mime_type="image/png").to_content_part()
        before = dict(part["image_url"])
        await resolve_content_media([{"role": "user", "content": [part]}])
        self.assertEqual(part["image_url"], before)

    async def test_http_image_ref_is_downloaded_and_inlined(self):
        part = {"type": "image_url", "image_url": {"url": "http://x/y.png"}}
        with _patched_httpx(b"\x89PNG\r\n\x1a\n"):
            await resolve_content_media([{"role": "user", "content": [part]}])
        expected = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
        self.assertEqual(part["image_url"]["url"], f"data:image/png;base64,{expected}")

    async def test_file_image_ref_is_inlined(self):
        part = {"type": "image_url", "image_url": {"url": f"file://{_SAMPLE_IMAGE}"}}
        await resolve_content_media([{"role": "user", "content": [part]}])
        url = part["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/png;base64,"))
        with open(_SAMPLE_IMAGE, "rb") as f:
            expected = base64.b64encode(f.read()).decode("ascii")
        self.assertEqual(url.split(",", 1)[1], expected)

    async def test_file_ref_outside_allowed_roots_is_refused(self):
        secret = os.path.join(self.get_temp_dir(), "id_rsa")
        with open(secret, "w") as f:
            f.write("top secret")
        for url in (f"file://{secret}", f"file://{os.path.dirname(_SAMPLE_IMAGE)}/../x"):
            part = {"type": "image_url", "image_url": {"url": url}}
            with mock.patch(
                "synalinks.src.backend.pydantic.media._MEDIA_ROOTS",
                {os.path.realpath(os.path.dirname(_SAMPLE_IMAGE))},
            ):
                with self.assertRaises(PermissionError):
                    await resolve_content_media([{"role": "user", "content": [part]}])

    async def test_audio_url_ref_is_inlined_and_stripped(self):
        part = {
            "type": "input_audio",
            "input_audio": {"format": "wav", "url": "http://x/a.wav"},
        }
        with _patched_httpx(b"RIFFxxxx", content_type="audio/wav"):
            await resolve_content_media([{"role": "user", "content": [part]}])
        audio = part["input_audio"]
        self.assertEqual(sorted(audio.keys()), ["data", "format"])
        self.assertEqual(audio["data"], base64.b64encode(b"RIFFxxxx").decode("ascii"))

    async def test_audio_path_ref_is_inlined_and_stripped(self):
        part = {
            "type": "input_audio",
            "input_audio": {"format": "wav", "path": _SAMPLE_IMAGE},
        }
        await resolve_content_media([{"role": "user", "content": [part]}])
        audio = part["input_audio"]
        self.assertEqual(sorted(audio.keys()), ["data", "format"])
        with open(_SAMPLE_IMAGE, "rb") as f:
            expected = base64.b64encode(f.read()).decode("ascii")
        self.assertEqual(audio["data"], expected)

    async def test_audio_source_marker_ref_is_inlined_and_stripped(self):
        # The deferred-source marker is how an `input_audio` part smuggles a
        # url/path through a wire shape that has no slot for it.
        part = {
            "type": "input_audio",
            "input_audio": {"format": "wav", _SOURCE_KEY: f"file://{_SAMPLE_IMAGE}"},
        }
        await resolve_content_media([{"role": "user", "content": [part]}])
        self.assertEqual(sorted(part["input_audio"].keys()), ["data", "format"])

    async def test_constructed_audio_part_is_a_noop(self):
        part = Audio(data="AAAA", format="wav").to_content_part()
        before = dict(part["input_audio"])
        await resolve_content_media([{"role": "user", "content": [part]}])
        self.assertEqual(part["input_audio"], before)

    async def test_non_dict_content_parts_are_skipped(self):
        # A content list may carry a stray non-dict element; the resolver
        # must skip it rather than crash.
        messages = [{"role": "user", "content": ["raw string", 42]}]
        self.assertEqual(await resolve_content_media(messages), messages)

    async def test_unsupported_source_scheme_raises(self):
        with self.assertRaises(ValueError):
            await _read_source_async("ftp://example.com/clip.wav")


class MultimodalDatasetRoundTripTest(testing.TestCase):
    """A dataset-built message keeps a lightweight ref until the batch runs."""

    async def test_validated_json_keeps_ref_then_resolves_per_batch(self):
        # This is exactly how `Dataset._make_input` builds a row: render JSON,
        # then `model_validate_json`: no Image() constructor, so the source
        # stays a reference rather than being inlined into the dataset.
        rendered = (
            '{"messages":[{"role":"user","content":['
            '{"type":"text","text":"caption"},'
            '{"type":"image_url","image_url":{"url":"http://x/y.png"}}]}]}'
        )
        msgs = ChatMessages.model_validate_json(rendered)
        part = msgs.messages[0].content[1]
        self.assertEqual(part["image_url"]["url"], "http://x/y.png")  # not inlined

        # The batch is resolved only when it is about to be sent to the LM.
        wire = [m.model_dump() for m in msgs.messages]
        with _patched_httpx(b"\x89PNG\r\n\x1a\n"):
            await resolve_content_media(wire)
        expected = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
        self.assertEqual(
            wire[0]["content"][1]["image_url"]["url"],
            f"data:image/png;base64,{expected}",
        )


class _Drip(httpx.SyncByteStream, httpx.AsyncByteStream):
    """A body of three chunks, read by either client."""

    def __iter__(self):
        yield from (b"1", b"2", b"3")

    async def __aiter__(self):
        for chunk in (b"1", b"2", b"3"):
            yield chunk


class MediaUrlAddressTest(testing.TestCase):
    """A media URL from data reaches public addresses only (SSRF)."""

    def setUp(self):
        super().setUp()
        self.seen = []
        self.enterContext(mock.patch.dict(os.environ))
        os.environ.pop("SYNALINKS_ALLOW_PRIVATE_MEDIA", None)

    def _answer(self, routes):
        """A handler answering each `Host` from `routes`: bytes, or a redirect URL."""

        def handler(request):
            self.seen.append(request)
            answer = routes[request.headers["host"]]
            if isinstance(answer, str):
                return httpx.Response(302, headers={"location": answer})
            return httpx.Response(
                200, content=answer, headers={"content-type": "image/png"}
            )

        return handler

    async def _resolve(self, url):
        part = {"type": "image_url", "image_url": {"url": url}}
        await resolve_content_media([{"role": "user", "content": [part]}])
        return part["image_url"]["url"]

    async def test_private_loopback_link_local_and_cluster_hosts_are_refused(self):
        for address in (
            "127.0.0.1",
            "10.0.3.7",  # a cluster Service name such as `arena-mlflow`
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "::1",
            "fd00::1",
            "fe80::1",
            "::ffff:10.0.0.1",
            "64:ff9b::a00:1",  # NAT64 of 10.0.0.1
            "64:ff9b::a9fe:a9fe",  # NAT64 of 169.254.169.254
            "::a00:1",  # IPv4-compatible 10.0.0.1
        ):
            with self.subTest(address=address):
                with _resolving({"arena-mlflow": address}), _serving(self._answer({})):
                    with self.assertRaises(PermissionError):
                        await self._resolve("http://arena-mlflow:5000/mlflow/ajax-api/")
                self.assertEqual(self.seen, [])

    async def test_a_name_that_does_not_resolve_is_refused(self):
        with _resolving({}), _serving(self._answer({})):
            with self.assertRaises(PermissionError):
                await self._resolve("https://nowhere.invalid/cat.png")
        self.assertEqual(self.seen, [])

    async def test_a_public_host_is_fetched_from_the_address_checked(self):
        with (
            _resolving({"img.example.com": _PUBLIC}),
            _serving(self._answer({"img.example.com": b"\x89PNG"})),
        ):
            url = await self._resolve("https://img.example.com/cat.png?s=1")
        self.assertEqual(
            url, "data:image/png;base64," + base64.b64encode(b"\x89PNG").decode()
        )
        (request,) = self.seen
        self.assertEqual(str(request.url), f"https://{_PUBLIC}/cat.png?s=1")
        self.assertEqual(request.headers["host"], "img.example.com")
        self.assertEqual(request.extensions["sni_hostname"], "img.example.com")

    async def test_a_redirect_into_a_private_address_is_refused(self):
        routes = {"img.example.com": "http://169.254.169.254/latest/meta-data/"}
        hosts = {"img.example.com": _PUBLIC, "169.254.169.254": "169.254.169.254"}
        with _resolving(hosts), _serving(self._answer(routes)):
            with self.assertRaises(PermissionError):
                await self._resolve("https://img.example.com/cat.png")
        self.assertEqual(len(self.seen), 1)

    async def test_a_redirect_to_a_public_host_is_checked_and_followed(self):
        routes = {
            "img.example.com": "https://cdn.example.net/cat.png",
            "cdn.example.net": b"\x89PNG",
        }
        hosts = {"img.example.com": _PUBLIC, "cdn.example.net": "93.184.215.15"}
        with _resolving(hosts), _serving(self._answer(routes)):
            url = await self._resolve("https://img.example.com/cat.png")
        self.assertTrue(url.startswith("data:image/png;base64,"))
        self.assertEqual(str(self.seen[1].url), "https://93.184.215.15/cat.png")

    async def test_a_redirect_loop_stops(self):
        routes = {"img.example.com": "https://img.example.com/again"}
        with _resolving({"img.example.com": _PUBLIC}), _serving(self._answer(routes)):
            with self.assertRaises(httpx.TooManyRedirects):
                await self._resolve("https://img.example.com/cat.png")

    async def test_a_data_uri_is_never_fetched(self):
        with _resolving({}), _serving(self._answer({})):
            self.assertEqual(
                await self._resolve("data:image/png;base64,AAAA"),
                "data:image/png;base64,AAAA",
            )
        self.assertEqual(self.seen, [])

    async def test_allow_private_media_lifts_the_rule(self):
        os.environ["SYNALINKS_ALLOW_PRIVATE_MEDIA"] = "1"
        with _resolving({}), _serving(self._answer({"arena-mlflow:5000": b"\x89PNG"})):
            url = await self._resolve("http://arena-mlflow:5000/img.png")
        self.assertTrue(url.startswith("data:image/png;base64,"))
        self.assertEqual(str(self.seen[0].url), "http://arena-mlflow:5000/img.png")

    def test_construction_time_fetch_is_checked_too(self):
        with _resolving({"meta": "169.254.169.254"}), _serving(self._answer({})):
            with self.assertRaises(PermissionError):
                Image(url="http://meta/latest/meta-data/")
            with self.assertRaises(PermissionError):
                Audio(url="http://meta/a.wav", format="wav")
        self.assertEqual(self.seen, [])

    def test_construction_time_fetch_follows_a_public_redirect(self):
        routes = {
            "img.example.com": "https://cdn.example.net/cat.png",
            "cdn.example.net": b"\x89PNG",
        }
        hosts = {"img.example.com": _PUBLIC, "cdn.example.net": _PUBLIC}
        with _resolving(hosts), _serving(self._answer(routes)):
            image = Image(url="https://img.example.com/cat.png")
        self.assertEqual(image.data, base64.b64encode(b"\x89PNG").decode())

    async def test_a_source_past_the_size_cap_is_refused(self):
        url = "https://img.example.com/big.png"
        routes = {"img.example.com": b"12345"}
        with _resolving({"img.example.com": _PUBLIC}), _serving(self._answer(routes)):
            with mock.patch.object(media, "_MAX_MEDIA_BYTES", 4):
                with self.assertRaisesRegex(ValueError, "larger than"):
                    await self._resolve(url)
                with self.assertRaisesRegex(ValueError, "larger than"):
                    Image(url=url)
            with mock.patch.object(media, "_MAX_MEDIA_BYTES", 5):
                self.assertTrue((await self._resolve(url)).startswith("data:image/png"))
                self.assertEqual(Image(url=url).data, base64.b64encode(b"12345").decode())

    async def test_a_nat64_address_of_a_public_host_is_allowed(self):
        routes = {"img.example.com": b"\x89PNG"}
        with (
            _resolving({"img.example.com": "64:ff9b::5db8:d70e"}),  # 93.184.215.14
            _serving(self._answer(routes)),
        ):
            url = await self._resolve("https://img.example.com/cat.png")
        self.assertTrue(url.startswith("data:image/png;base64,"))

    async def test_a_source_sent_slowly_is_cut_after_the_deadline(self):
        url = "https://img.example.com/slow.png"

        def handler(request):
            return httpx.Response(200, stream=_Drip())

        clock = mock.Mock(monotonic=mock.Mock(side_effect=[0.0, 0.0, 30.0, 61.0]))
        with _resolving({"img.example.com": _PUBLIC}), _serving(handler):
            with mock.patch.object(media, "time", clock):
                with self.assertRaisesRegex(TimeoutError, "took longer"):
                    await self._resolve(url)
        clock = mock.Mock(monotonic=mock.Mock(side_effect=[0.0, 0.0, 30.0, 61.0]))
        with _resolving({"img.example.com": _PUBLIC}), _serving(handler):
            with mock.patch.object(media, "time", clock):
                with self.assertRaisesRegex(TimeoutError, "took longer"):
                    Image(url=url)
