"""Network-free contract tests: codec, miss handling, TLS pool lifetimes."""

import gzip
import io
import json
import random
import ssl
import struct
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from unittest.mock import Mock, patch

from serving import zv1 as z
from serving.gateway import dispatch
from serving.http_transport import BINARY, BASE_MISSING, Client, HTTPSPool


def synthetic(revision=0):
    content = [f"item-{i:05d}: sample data" for i in range(1500 + revision)]
    return json.dumps({"revision": revision, "values": content}).encode()


class CodecTest(unittest.TestCase):
    def test_shift_and_mid_edit(self):
        cache = z.Cache()
        base = random.Random(42).randbytes(128 * 1024)
        cache.add(base)
        changed = b"new header" + base[:50000] + b"edit" + base[50021:] + b"extra"
        frame, matched = z.pack(changed, cache.recent())
        self.assertGreater(matched, len(base) - 256)
        self.assertEqual(changed, z.unpack(frame, cache))

    def test_randomized_round_trip(self):
        rng = random.Random(17)
        cache = z.Cache()
        for _ in range(75):
            base = rng.randbytes(rng.randrange(12000, 80000))
            cache.add(base)
            left = rng.randrange(0, len(base) // 4)
            right = rng.randrange(left, len(base) // 3)
            raw = base[:left] + rng.randbytes(rng.randrange(1024)) + base[right:]
            frame, _ = z.pack(raw, cache.recent())
            self.assertEqual(z.unpack(frame, cache), raw)

    def test_cache_isolation_and_eviction(self):
        now = [0]
        data = synthetic()
        cache = z.Cache(ttl=2, limit=2 * len(data), clock=lambda: now[0])
        token = cache.add(data)
        frame, _ = z.pack(data, cache.recent())
        with self.assertRaises(z.Missing):
            z.unpack(frame, z.Cache())
        cache.add(data)
        cache.add(data)
        with self.assertRaises(z.Missing):
            cache.get(token)
        self.assertEqual(cache.size, 2 * len(data))
        now[0] = 2
        cache.expire()
        self.assertEqual(cache.size, 0)

    def test_concurrent_cache(self):
        cache = z.Cache(max_entries=32)

        def check(i):
            data = synthetic(i)
            ref = cache.add(data)
            changed = data + b" "
            frame, _ = z.pack(changed, [(ref, data)])
            self.assertEqual(z.unpack(frame, cache), changed)

        with ThreadPoolExecutor(6) as executor:
            list(executor.map(check, range(24)))

    def test_frame_limits_and_integrity(self):
        cache = z.Cache()
        frame, _ = z.pack(synthetic(), [])
        h = frame[: z.HEADER.size]
        self.assertEqual(z.HEADER.unpack(h)[1], 1)
        altered = bytearray(frame)
        altered[z.HEADER.size - 1] ^= 1
        cases = [
            frame[:-1],
            bytes(altered),
            frame + gzip.compress(b"x"),
            h + gzip.compress(b"x" * (2 * len(synthetic()))),
            frame[:6],
            b"BAD!" + frame[4:],
            frame[:4] + b"\x02" + frame[5:],
            frame[:5] + struct.pack("!I", z.MAX + 1) + frame[9:],
        ]
        for i, data in enumerate(cases):
            with self.subTest(case=i), self.assertRaises(ValueError):
                z.unpack(data, cache)

    def test_span_bounds(self):
        base = synthetic()
        cache = z.Cache()
        cache.add(base)
        frame, _ = z.pack(base, cache.recent())
        for bad in [(1, 0, len(base)), (0, 0, 0), (0, len(base), 1)]:
            with self.assertRaises(ValueError):
                z.unpack(frame[: z.HEADER.size] + z.SPAN.pack(*bad), cache)

    def test_known_header(self):
        body = b"A" * z.MIN
        frame, matched = z.pack(body, [])
        self.assertEqual(matched, 0)
        self.assertEqual(frame[:11], bytes.fromhex("5a563031 01 00002000 0000"))
        self.assertEqual(frame[11:35], bytes(24))
        self.assertEqual(z.unpack(frame, z.Cache()), body)


class Reply(io.BytesIO):
    def __init__(self, status, headers, body):
        super().__init__(body)
        self.status = status
        self.headers = headers

    def getheader(self, name, default=None):
        return self.headers.get(name, default)


class FakePool:
    def __init__(self):
        self.cache = z.Cache()
        self.paths = []
        self.calls = []
        self.result = (200, {}, b"data: ok\n\ndata: [DONE]\n\n")

    def upstream(self, body):
        self.calls.append(body)
        return self.result

    @contextmanager
    def post(self, path, payload, headers):
        self.paths.append(path)
        if path == z.ENDPOINT:
            answer = dispatch(
                payload,
                content_type=headers["Content-Type"],
                cache=self.cache,
                upstream=self.upstream,
            )
        else:
            answer = self.upstream(payload)
        with Reply(*answer) as r:
            yield r


class ClientTest(unittest.TestCase):
    def setUp(self):
        self.pool = FakePool()
        self.client = Client(self.pool)

    def send(self, raw):
        with self.client.chat(raw, headers={}) as r:
            self.assertEqual(r.status, 200)
            self.assertEqual(r.read(), self.pool.result[2])

    def test_plain_if_small_or_incompressible(self):
        self.send(b"{}")
        self.send(random.Random(5).randbytes(32768))
        self.assertEqual(self.pool.paths, [z.CHAT, z.CHAT])

    def test_full_then_delta_then_miss(self):
        self.send(synthetic(0))
        self.send(synthetic(1))
        self.pool.cache.clear()
        self.send(synthetic(2))
        self.assertEqual(self.pool.paths, [z.ENDPOINT] * 4)
        self.assertEqual(self.pool.calls, [synthetic(i) for i in range(3)])

    def test_no_retry_after_upstream_conflict(self):
        self.send(synthetic())
        self.pool.result = (409, {z.MISS: BASE_MISSING, "Content-Length": "0"}, b"")
        with self.client.chat(synthetic(1), headers={}) as r:
            self.assertEqual(r.status, 409)
            self.assertIsNone(r.getheader(z.MISS))
        self.assertEqual(len(self.pool.calls), 2)

    def test_no_retry_after_timeout(self):
        self.send(synthetic())
        with patch.object(self.pool, "upstream", side_effect=TimeoutError):
            with (
                self.assertRaises(TimeoutError),
                self.client.chat(synthetic(1), headers={}),
            ):
                self.fail("request should not have succeeded")
        self.assertEqual(len(self.pool.paths), 2)

    def test_invalid_frame_never_dispatched(self):
        for kind, status in [(BINARY, 400), ("text/plain", 415)]:
            result = dispatch(
                b"invalid",
                content_type=kind,
                cache=self.pool.cache,
                upstream=self.pool.upstream,
            )
            self.assertEqual(result[0], status)
        self.assertEqual(self.pool.calls, [])

    def test_no_arbitrary_headers(self):
        with (
            self.assertRaises(ValueError),
            self.client.chat(b"{}", headers={"Host": "invalid"}),
        ):
            self.fail("invalid headers")
        self.assertEqual(self.pool.paths, [])


class PoolTest(unittest.TestCase):
    def test_drain_reuse_cancel_and_close(self):
        pool = HTTPSPool("example.invalid", 443)
        self.assertTrue(pool.tls.check_hostname)
        self.assertEqual(pool.tls.verify_mode, ssl.CERT_REQUIRED)
        conn = Mock()
        conn.sock.pending.return_value = 0
        res = Mock()
        res.isclosed.return_value = True
        res.will_close = False
        res.length = 0
        conn.getresponse.return_value = cm = Mock()
        cm.__enter__ = Mock(return_value=res)
        cm.__exit__ = Mock(return_value=False)
        with (
            patch.object(pool, "_connect", return_value=conn) as dial,
            patch("serving.http_transport.select.select", return_value=([], [], [])),
        ):
            with pool.post(z.CHAT, b"{}", {}):
                pass
            with self.assertRaises(InterruptedError), pool.post(z.CHAT, b"{}", {}):
                raise InterruptedError()
            self.assertEqual(dial.call_count, 1)
            self.assertEqual(conn.close.call_count, 1)
            res.isclosed.return_value = False
            with pool.post(z.CHAT, b"{}", {}):
                pass
            self.assertEqual(dial.call_count, 2)
            self.assertEqual(conn.close.call_count, 2)
        pool.close()


if __name__ == "__main__":
    unittest.main()
