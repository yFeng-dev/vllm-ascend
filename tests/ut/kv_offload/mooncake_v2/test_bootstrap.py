# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import asyncio
import importlib.util
import itertools
import json
import unittest
from contextlib import AsyncExitStack
from pathlib import Path

import httpx
import vllm

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.bootstrap import (
    AscendMooncakeBootstrapServer,
    allocation_url,
)


class TestBootstrap(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = AscendMooncakeBootstrapServer("127.0.0.1", 0, timeout=2)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.server.app), base_url="http://p:8998")
        self.addAsyncCleanup(self.client.aclose)
        for rank in range(2):
            response = await self.client.post(
                "/register", json=dict(engine_id=f"p{rank}", dp_rank=rank, tp_rank=0, pp_rank=0, addr="tcp://p:1")
            )
            response.raise_for_status()

    async def test_allocation_ordering_identity_and_immutability(self):
        for publish_first in (False, True):
            with self.subTest(publish_first=publish_first):
                transfer = f"xfer-{publish_first}"
                url = allocation_url("http://p:8998", "p1", transfer)
                payload = dict(request_id=transfer, remote_request_id="d-internal", remote_engine_id="d")
                waiters = []
                if not publish_first:
                    waiters = [asyncio.create_task(self.client.get(url)) for _ in range(2)]
                    await asyncio.sleep(0)
                    self.assertTrue(all(not task.done() for task in waiters))
                for _ in range(2):
                    self.assertEqual((await self.client.post(url, json=payload)).status_code, 200)
                if publish_first:
                    waiters = [asyncio.create_task(self.client.get(url)) for _ in range(2)]
                responses = await asyncio.wait_for(asyncio.gather(*waiters), 2)
                self.assertTrue(all(response.json() == payload for response in responses))
                self.assertEqual(
                    (await self.client.post(url, json=dict(payload, remote_engine_id="other"))).status_code, 409
                )
                self.assertEqual((await self.client.post(url, json=dict(payload, request_id="wrong"))).status_code, 400)
        self.assertEqual((await self.client.get(allocation_url("http://p:8998", "missing", "x"))).status_code, 404)

    async def test_missing_allocation_times_out_and_registry_expires(self):
        self.server.timeout = 0.01
        url = allocation_url("http://p:8998", "p0", "missing")
        self.assertEqual((await self.client.get(url)).status_code, 408)
        next_url = allocation_url("http://p:8998", "p1", "next")
        self.assertEqual((await self.client.post(next_url, json=dict(request_id="next"))).status_code, 200)
        self.assertEqual(list(self.server.allocations), [("p1", "next")])

    async def test_server_shutdown_wakes_network_waiters(self):
        server = AscendMooncakeBootstrapServer("127.0.0.1", 0)
        server.start()
        try:
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{server.port}", timeout=3, trust_env=False
            ) as client:
                response = await client.post(
                    "/register", json=dict(engine_id="p", dp_rank=0, tp_rank=0, pp_rank=0, addr="tcp://p:1")
                )
                response.raise_for_status()
                waiter = asyncio.create_task(client.get("/ascend/allocations/p/pending"))
                # Confirm the GET is accepted before asking the server to stop.
                for _ in range(100):
                    if server.allocations:
                        break
                    await asyncio.sleep(0.01)
                self.assertTrue(server.allocations)
                await asyncio.to_thread(server.shutdown)
                self.assertEqual((await waiter).status_code, 503)
                self.assertIsNone(server.server_thread)
        finally:
            await asyncio.to_thread(server.shutdown)

    async def test_unmodified_upstream_router_dispatches_both_sides(self):
        # Editable vLLM checkouts contain the example; wheels may omit examples.
        path = (
            Path(vllm.__file__).resolve().parents[1]
            / "examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py"
        )
        if not path.is_file():
            self.skipTest("Requires a vLLM source checkout containing the upstream router example")
        spec = importlib.util.spec_from_file_location("upstream_mooncake_router", path)
        router = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(router)
        p_entered, p_finished = asyncio.Event(), asyncio.Event()
        received = {}

        async def prefill(request):
            if request.url.path == "/health":
                return httpx.Response(200)
            if request.url.path == "/query":
                return await self.client.get("/query")
            body = json.loads(request.content)
            params = body["kv_transfer_params"]
            rank = int(request.headers["X-data-parallel-rank"])
            received["p"] = params
            received["rank"] = rank
            self.assertEqual(body["max_tokens"], 1)
            p_entered.set()
            # P remains in flight until D allocates: a serial router would hang.
            response = await self.client.get(allocation_url("http://p:8998", f"p{rank}", params["transfer_id"]))
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["remote_request_id"], "d-internal")
            p_finished.set()
            return httpx.Response(200, json={"choices": []})

        async def decode(request):
            params = json.loads(request.content)["kv_transfer_params"]
            received["d"] = params
            await asyncio.wait_for(p_entered.wait(), 2)
            self.assertEqual(params["transfer_id"], received["p"]["transfer_id"])
            url = allocation_url(params["remote_bootstrap_addr"], params["remote_engine_id"], params["transfer_id"])
            response = await self.client.post(
                url, json=dict(request_id=params["transfer_id"], remote_request_id="d-internal", remote_engine_id="d")
            )
            response.raise_for_status()
            await asyncio.wait_for(p_finished.wait(), 2)
            return httpx.Response(200, content=b"data: [DONE]\n\n")

        async with AsyncExitStack() as stack:
            p_client = await stack.enter_async_context(
                httpx.AsyncClient(transport=httpx.MockTransport(prefill), base_url="http://p")
            )
            d_client = await stack.enter_async_context(
                httpx.AsyncClient(transport=httpx.MockTransport(decode), base_url="http://d")
            )
            p_info = dict(client=p_client, url="http://p", bootstrap_addr="http://p:8998", dp_engine_id={})
            router.app.state.ready = asyncio.Event()
            await router.get_prefiller_info([p_info], router.app.state.ready)
            router.app.state.prefill_iterator = router.prefiller_cycle([p_info])
            router.app.state.decode_clients = [dict(client=d_client)]
            router.app.state.decode_iterator = itertools.cycle([0])
            client = await stack.enter_async_context(
                httpx.AsyncClient(transport=httpx.ASGITransport(app=router.app), base_url="http://router")
            )
            for rank, endpoint in enumerate(("/v1/completions", "/v1/chat/completions")):
                with self.subTest(endpoint=endpoint):
                    p_entered.clear()
                    p_finished.clear()
                    body = dict(model="test", stream=True)
                    if endpoint == "/v1/chat/completions":
                        body["messages"] = [{"role": "user", "content": "hello"}]
                    else:
                        body["prompt"] = "hello"
                    response = await asyncio.wait_for(client.post(endpoint, json=body), 3)
                    self.assertEqual(response.content, b"data: [DONE]\n\n")
                    self.assertEqual(received["rank"], rank)
                    self.assertEqual(received["d"]["remote_engine_id"], f"p{rank}")
