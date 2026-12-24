"""ZV1 client adapter. One authenticated origin and cache scope per instance."""

import http.client
import re
import select
import ssl
import threading
import time
from contextlib import contextmanager

from . import zv1

BINARY = "application/octet-stream"
JSON = "application/json"
BASE_MISSING = "base-missing-v1"


class HTTPSPool:
    """Lease a connection for the lifetime of one streaming response.

    This bounds idle connections, not application concurrency. The application
    supplies the origin, headers, request deadline and admission policy.
    """

    def __init__(self, host, port, *, timeout=60, max_idle=4, ttl=40):
        if max_idle < 0 or ttl <= 0 or timeout <= 0:
            raise ValueError("invalid pool limits")
        self.host = host
        self.port = port
        self.timeout = timeout
        self.tls = ssl.create_default_context()
        self.ttl = ttl
        self.max_idle = max_idle
        self._idle = []
        self._lock = threading.Lock()

    def _connect(self):
        return http.client.HTTPSConnection(
            self.host, self.port, timeout=self.timeout, context=self.tls
        )

    def _take(self):
        with self._lock:
            while self._idle:
                expiry, conn = self._idle.pop()
                if expiry > time.monotonic() and conn.sock:
                    try:
                        if (
                            not conn.sock.pending()
                            and not select.select([conn.sock], [], [], 0)[0]
                        ):
                            return conn
                    except (ValueError, OSError):
                        pass
                conn.close()
        return self._connect()

    def _put(self, conn):
        with self._lock:
            if conn.sock and len(self._idle) < self.max_idle:
                self._idle.append((time.monotonic() + self.ttl, conn))
                return
        conn.close()

    def close(self):
        with self._lock:
            while self._idle:
                self._idle.pop()[1].close()

    @contextmanager
    def post(self, path, payload, headers):
        """Never replay an ambiguous failure, including a stale socket."""
        conn = self._take()
        reuse = False
        try:
            conn.request("POST", path, body=payload, headers=headers)
            with conn.getresponse() as response:
                yield response
                # The caller must drain the response. Early exit retires the socket.
                reuse = (
                    response.isclosed()
                    and not response.will_close
                    and response.length in (None, 0)
                )
        finally:
            if reuse:
                self._put(conn)
            else:
                conn.close()


class Client:
    """OpenAI-style POST adapter. The caller owns authentication and streaming."""

    def __init__(self, pool):
        self.pool = pool
        self.cache = zv1.Cache()

    @contextmanager
    def chat(self, body, *, headers):
        if not isinstance(body, bytes) or not 0 < len(body) <= zv1.MAX:
            raise ValueError("expected a nonempty bounded byte string")
        # Accept application headers only. Never forward a caller's HTTP framing.
        if any(
            k.lower() not in ("authorization", "accept", "x-api-key") for k in headers
        ):
            raise ValueError("pass only authentication and Accept headers")
        for attempt in range(2):
            path = zv1.CHAT
            content_type = JSON
            payload = body
            copied = 0
            if len(body) >= zv1.MIN:
                bases = [] if attempt else self.cache.recent()
                frame, matched = zv1.pack(body, bases)
                if len(frame) < len(body):
                    path = zv1.ENDPOINT
                    content_type = BINARY
                    payload, copied = frame, matched
            outbound = {
                **headers,
                "Content-Type": content_type,
                "Accept-Encoding": "identity",
            }
            with self.pool.post(path, payload, outbound) as response:
                if (
                    not attempt
                    and copied
                    and response.status == 409
                    and response.getheader(zv1.MISS) == BASE_MISSING
                    and response.getheader("Content-Length") == "0"
                    and response.getheader("Transfer-Encoding") is None
                ):
                    # Only this exact, pre-dispatch rejection can be retried.
                    response.read()
                    continue
                if path == zv1.ENDPOINT and response.status == 200:
                    receipt = response.getheader(zv1.RECEIPT, "")
                    if (
                        re.fullmatch(r"[0-9a-f]{48}", receipt)
                        and receipt != zv1.EMPTY.hex()
                    ):
                        self.cache.add(body, bytes.fromhex(receipt))
                yield response
                return
        raise RuntimeError("unreachable retry state")
