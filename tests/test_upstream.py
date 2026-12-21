import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

from cosmicvllm.upstream import while_connected


@pytest.mark.asyncio
async def test_caller_disconnect_interrupts_slow_decode():
    async def demo():
        started = asyncio.Event()
        ended = asyncio.Event()
        dropped = []
        async def slow():
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                ended.set()
        async def closed():
            await started.wait()
            return {"type": "http.disconnect"}
        with pytest.raises(HTTPException) as err:
            await asyncio.wait_for(while_connected(SimpleNamespace(receive=closed), slow(), lambda: dropped.append(1)), 1)
        assert err.value.status_code == 499
        assert ended.is_set() and dropped == [1]
        assert len(asyncio.all_tasks()) == 1
    await demo()


@pytest.mark.asyncio
async def test_does_not_wait_on_receive_after_payload_and_does_not_close_success():
    async def demo():
        calls = []
        async def more():
            if not calls:
                calls.append(1)
                return {"type": "http.request", "body": b""}
            await asyncio.Event().wait()
        async def ready():
            await asyncio.sleep(.025)
            return httpx.Response(200, text="done")
        out = await while_connected(SimpleNamespace(receive=more), ready(), lambda: pytest.fail("unexpected disconnect"))
        assert out.text == "done" and len(asyncio.all_tasks()) == 1
    await demo()


@pytest.mark.asyncio
async def test_httpx_failure_is_still_an_upstream_failure():
    async def demo():
        async def more():
            await asyncio.Event().wait()
        async def failed():
            raise httpx.ReadTimeout("timeout")
        with pytest.raises(httpx.ReadTimeout):
            await while_connected(SimpleNamespace(receive=more), failed(), lambda: pytest.fail("unexpected disconnect"))
        assert len(asyncio.all_tasks()) == 1
    await demo()


@pytest.mark.asyncio
async def test_external_task_cancellation_closes_resistant_response():
    async def demo():
        ready = asyncio.Event()
        calls = []
        async def more():
            await asyncio.Event().wait()
        async def close():
            calls.append("closed")
        async def request():
            ready.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return SimpleNamespace(aclose=close)
        t = asyncio.create_task(while_connected(SimpleNamespace(receive=more), request(), lambda: calls.append("lost")))
        await ready.wait()
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        assert calls == ["lost", "closed"]
        assert len(asyncio.all_tasks()) == 1
    await demo()


@pytest.mark.asyncio
async def test_close_inside_cancelled_anyio_scope():
    from anyio import CancelScope
    from cosmicvllm.upstream import close_stream

    async def demo():
        events = []
        async def read():
            try:
                await asyncio.sleep(60)
            finally:
                await asyncio.sleep(0)
                events.append("drained")
        async def close():
            await asyncio.sleep(0)
            events.append("closed")
        pending = asyncio.create_task(read())
        await asyncio.sleep(0)
        with CancelScope() as outer:
            outer.cancel()
            await close_stream(SimpleNamespace(aclose=close), pending)
            await asyncio.sleep(0)
        assert events == ["drained", "closed"]
        assert pending.done()
    await demo()
