"""ZV1: bounded, lossless request-body deltas. Python 3.11 or newer."""

import collections
import hashlib
import hmac
import secrets
import struct
import threading
import time
import zlib

MAX = 20 * 1024 * 1024
MAX_PARTS = 512
HEADER = struct.Struct("!4sBIH24s32s")
SPAN = struct.Struct("!III")
EMPTY = bytes(24)
CHAT = "/v1/chat/completions"
ENDPOINT = "/v1/_zv1/chat/completions"
RECEIPT = "X-ZV-Receipt"
MISS = "X-ZV-No-Dispatch"
MIN = 8192


class Missing(Exception):
    """An unexpired base is unavailable. Only meaningful before dispatch."""


class Cache:
    """Each object is private to a single authenticated provider."""

    def __init__(
        self, ttl=600, limit=48 * 1024 * 1024, max_entries=6, *, clock=time.monotonic
    ):
        if ttl <= 0 or limit <= 0 or max_entries <= 0:
            raise ValueError("cache bounds must be positive")
        self.clock = clock
        self.lock = threading.Lock()
        self.rows = collections.OrderedDict()
        self.ttl, self.limit, self.max_entries = ttl, limit, max_entries
        self.size = 0

    def _expire(self):
        now = self.clock()
        while self.rows and (
            len(self.rows) > self.max_entries
            or self.size > self.limit
            or next(iter(self.rows.values()))[0] <= now
        ):
            _, (_, data) = self.rows.popitem(last=False)
            self.size -= len(data)

    def add(self, data, token=None):
        token = secrets.token_bytes(24) if token is None else token
        if (
            not isinstance(data, bytes)
            or not isinstance(token, bytes)
            or len(token) != 24
            or token == EMPTY
            or not MIN <= len(data) <= MAX
        ):
            raise ValueError("invalid cache item")
        with self.lock:
            if token in self.rows:
                self.size -= len(self.rows.pop(token)[1])
            self.rows[token] = (self.clock() + self.ttl, data)
            self.size += len(data)
            self._expire()
        return token

    def get(self, token):
        with self.lock:
            self._expire()
            if token not in self.rows:
                raise Missing()
            return self.rows[token][1]

    def recent(self, count=2):
        with self.lock:
            self._expire()
            return [(k, self.rows[k][1]) for k in list(reversed(self.rows))[:count]]

    def clear(self):
        with self.lock:
            self.size = 0
            self.rows.clear()

    def expire(self):
        """Optionally call on a timer to reclaim expired bytes while idle."""
        with self.lock:
            self._expire()


def _equal(a, b, x, y, n, back=False):
    # Test contiguous equal slices; binary search only at a changed boundary.
    def match(k):
        if back:
            return a[x - k : x] == b[y - k : y]
        return a[x : x + k] == b[y : y + k]

    if match(n):
        return n
    low, high = 0, n
    while high - low > 1:
        mid = (low + high) // 2
        if match(mid):
            low = mid
        else:
            high = mid
    return low


def matches(new, old):
    """Ordered non-overlapping byte ranges, robust to shifted metadata."""
    spans = []
    x = y = 0
    scan = 0
    # Bounded search even for repetitive data. Missed runs remain literals.
    for _ in range(1024):
        if scan + 64 > len(new) or y + 64 > len(old) or len(spans) == MAX_PARTS:
            break
        expected = y + scan - x
        anchor = new[scan : scan + 64]
        pos = (
            expected
            if old.startswith(anchor, expected)
            else old.find(
                anchor, max(y, expected - 65536), min(len(old), expected + 65536 + 64)
            )
        )
        if pos < 0:
            scan += 8192
            continue
        left = _equal(new, old, scan, pos, min(scan - x, pos - y), True)
        right = _equal(new, old, scan, pos, min(len(new) - scan, len(old) - pos))
        if left + right < 1024:
            scan += 8192
            continue
        spans.append((scan - left, pos - left, left + right))
        x, y = scan + right, pos + right
        scan = x
    return spans


def pack(raw, bases):
    """Return (frame, copied_bytes). Bases are (receipt, bytes) pairs."""
    if not isinstance(raw, bytes) or not MIN <= len(raw) <= MAX:
        raise ValueError()
    best, ref, reused = [], EMPTY, 0
    for token, old in bases:
        if len(token) != len(EMPTY) or token == EMPTY or not MIN <= len(old) <= MAX:
            raise ValueError("invalid base")
        spans = matches(raw, old)
        n = sum(s[2] for s in spans)
        if n > reused:
            best, ref, reused = spans, token, n
        if n > 0.95 * len(raw):
            break
    start = 0
    pieces = []
    for x, y, n in best:
        pieces.append(raw[start:x])
        start = x + n
    literals = b"".join(pieces + [raw[start:]])
    zipped = (
        zlib.compress(literals, level=6, wbits=31) if len(literals) >= 256 else literals
    )
    use_gzip = len(zipped) < len(literals)
    payload = zipped if use_gzip else literals
    head = HEADER.pack(
        b"ZV01", int(use_gzip), len(raw), len(best), ref, hashlib.sha256(raw).digest()
    )
    frame = head + b"".join(SPAN.pack(*s) for s in best) + payload
    return frame, reused


def unpack(frame, cache):
    """Validate and reconstruct bytes. Call only after authentication."""
    if not HEADER.size <= len(frame) <= MAX:
        raise ValueError()
    magic, gz, total, count, ref, digest = HEADER.unpack_from(frame)
    off = HEADER.size + count * SPAN.size
    if (
        magic != b"ZV01"
        or gz not in (0, 1)
        or not MIN <= total <= MAX
        or count > MAX_PARTS
        or off > len(frame)
        or bool(count) != (ref != EMPTY)
    ):
        raise ValueError()
    old = cache.get(ref) if count else b""
    spans = list(SPAN.iter_unpack(frame[HEADER.size : off]))
    a = b = 0
    need = total
    for x, y, n in spans:
        if x < a or y < b or n < 1 or x + n > total or y + n > len(old):
            raise ValueError()
        a, b = x + n, y + n
        need -= n
    literals = memoryview(frame)[off:]
    if gz:
        dec = zlib.decompressobj(31)
        try:
            literals = memoryview(dec.decompress(literals, need + 1))
        except zlib.error as e:
            raise ValueError() from e
        if not dec.eof or dec.unused_data or dec.unconsumed_tail:
            raise ValueError()
    if len(literals) != need:
        raise ValueError()
    out = []
    last = src = 0
    base = memoryview(old)
    for x, y, n in spans:
        gap = x - last
        out.extend((literals[src : src + gap], base[y : y + n]))
        last, src = x + n, src + gap
    out.append(literals[src:])
    data = b"".join(out)
    if len(data) != total or not hmac.compare_digest(
        hashlib.sha256(data).digest(), digest
    ):
        raise ValueError()
    return data
