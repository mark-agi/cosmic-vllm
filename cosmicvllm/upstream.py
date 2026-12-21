"""Stop orphan decode requests while the gateway is waiting for the first bytes."""
from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable

from anyio import CancelScope, move_on_after
from fastapi import HTTPException


async def while_connected(request: Any, query: Awaitable, on_disconnect: Callable[[], None]):
    """Call only after consuming the request body, before starting a StreamingResponse.

    Starlette detects disconnects when streaming a response. Non-streamed calls
    and the wait for streaming headers also need to release the upstream slot.
    Keep the listener scoped to this await; no other consumer sees a stale task.
    """
    async def closed() -> None:
        while True:
            msg = await request.receive()
            if msg["type"] == "http.disconnect":
                return
            # A middleware may replay an empty final request frame once.
            await asyncio.sleep(.015)

    upstream = asyncio.ensure_future(query)
    watch = asyncio.create_task(closed())
    returned = False
    lost = False
    try:
        done, _ = await asyncio.wait((upstream, watch), return_when=asyncio.FIRST_COMPLETED)
        if watch in done:
            # A broken downstream receive path cannot consume a response either.
            lost = True
            raise HTTPException(499, detail="Client disconnected")
        result = upstream.result()
        returned = True
        return result
    except asyncio.CancelledError:
        lost = True
        raise
    finally:
        if lost:
            on_disconnect()
        for task in (watch, upstream):
            if not task.done():
                task.cancel()
        with CancelScope(shield=True):
            _, response = await asyncio.gather(watch, upstream, return_exceptions=True)
            if not returned and hasattr(response, "aclose"):
                await close_stream(response)

async def close_stream(response: Any, read: asyncio.Task | None = None) -> None:
    """Release the upstream connection, even inside a cancelled ASGI task group.

    httpx sets is_closed before awaiting the network close. If an outer cancel
    scope interrupts that await, calling aclose again will silently do nothing.
    Shield both the pending read and the close, with bounded cleanup time.
    """
    with move_on_after(3, shield=True):
        if read is not None:
            if not read.done():
                read.cancel()
            await asyncio.gather(read, return_exceptions=True)
        try:
            await response.aclose()
        except Exception:
            # The model process may have already closed its end.
            pass
