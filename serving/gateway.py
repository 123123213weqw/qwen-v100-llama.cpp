"""Server-side adapter. The host authenticates and bounds the body before entry."""

from . import zv1
from .http_transport import BASE_MISSING, BINARY


def dispatch(frame, *, content_type, cache, upstream):
    """Handle one authenticated ZV1 POST with a principal-specific cache.

    upstream(body) takes reconstructed bytes and returns (status, headers, body).
    Its body may be a stream; this function never reads it. Never pass the
    application/octet-stream request headers through to the model server.
    """
    if content_type != BINARY:
        return 415, {"Content-Length": "0"}, b""
    if len(frame) > zv1.MAX:
        return 413, {"Content-Length": "0"}, b""
    try:
        raw = zv1.unpack(frame, cache)
    except zv1.Missing:
        return 409, {"Content-Length": "0", zv1.MISS: BASE_MISSING}, b""
    except ValueError:
        return 400, {"Content-Length": "0"}, b""

    status, headers, body = upstream(raw)
    # Never let an upstream conflict masquerade as a pre-dispatch miss.
    outgoing = {
        k: v
        for k, v in headers.items()
        if k.lower() not in (zv1.MISS.lower(), zv1.RECEIPT.lower())
    }
    if status == 200:
        outgoing[zv1.RECEIPT] = cache.add(raw).hex()
    return status, outgoing, body
