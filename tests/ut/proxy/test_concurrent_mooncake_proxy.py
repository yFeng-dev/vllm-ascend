# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import asyncio
import json
import unittest

import httpx

from examples.disaggregated_prefill_v1.concurrent_mooncake_proxy import create_app


class TestConcurrentMooncakeProxy(unittest.IsolatedAsyncioTestCase):
    async def test_both_backends_start_before_destination_and_prefill_completion(self):
        for api, prompt in (("completions", {"prompt": [1, 2]}), ("chat/completions", {"messages": []})):
            for streaming in (False, True):
                with self.subTest(api=api, streaming=streaming):
                    await self._check_dispatch(api, prompt, streaming)

    async def _check_dispatch(self, api, prompt, streaming):
        app = create_app("http://p", "http://d", "http://proxy", timeout=1)
        started = asyncio.Event()
        computed = asyncio.Event()
        lookup = None
        bodies = {}
        params = {"remote_request_id": "d-internal-id", "remote_block_ids": [[5, 6]]}
        response_body = b'data: {"choices":[]}\n\ndata: [DONE]\n\n' if streaming else b'{"choices":[]}'
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:

            async def backend(request):
                nonlocal lookup
                body = bodies[request.url.host] = json.loads(request.content)
                if request.url.host == "p":
                    lookup = asyncio.create_task(client.get(body["kv_transfer_params"]["destination_url"]))
                    started.set()
                    await computed.wait()
                    return httpx.Response(200, json={})
                await started.wait()
                assert lookup is not None and not lookup.done()
                computed.set()
                params["request_id"] = body["kv_transfer_params"]["transfer_id"]
                posted = await client.post("/v1/metaserver", json=params)
                self.assertEqual(posted.status_code, 200)
                self.assertEqual((await lookup).json(), params)
                return httpx.Response(200, content=response_body)

            async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as downstream:
                app.state.client = downstream
                response = await asyncio.wait_for(
                    client.post(f"/v1/{api}", json=dict(prompt, stream=streaming, max_tokens=32)), 3
                )
                self.assertEqual(response.content, response_body)
                self.assertEqual(bodies["p"]["max_tokens"], 1)
                self.assertFalse(bodies["p"]["stream"])
                self.assertEqual(bodies["d"]["max_tokens"], 32)
                self.assertEqual(
                    bodies["p"]["kv_transfer_params"]["transfer_id"],
                    bodies["d"]["kv_transfer_params"]["transfer_id"],
                )
                self.assertEqual((await client.get(lookup.result().request.url)).status_code, 410)

    async def test_prefill_failure_cancels_blocked_decode_and_removes_allocation(self):
        app = create_app("http://p", "http://d", "http://proxy")
        decoding = asyncio.Event()
        cancelled = asyncio.Event()
        destination_url = None

        async def backend(request):
            nonlocal destination_url
            if request.url.host == "p":
                destination_url = json.loads(request.content)["kv_transfer_params"]["destination_url"]
                await decoding.wait()
                return httpx.Response(500)
            decoding.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as downstream:
            app.state.client = downstream
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
                with self.assertRaises(httpx.HTTPStatusError):
                    await asyncio.wait_for(client.post("/v1/completions", json={"prompt": "test"}), 3)
                self.assertTrue(cancelled.is_set())
                self.assertEqual((await client.get(destination_url)).status_code, 410)

    async def test_rejects_multiple_destinations_before_dispatch(self):
        app = create_app("http://p", "http://d", "http://proxy")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
            for body in ({"prompt": ["a", "b"]}, {"prompt": "a", "n": 2}, {"prompt": "a", "best_of": 2}):
                with self.subTest(body=body):
                    self.assertEqual((await client.post("/v1/completions", json=body)).status_code, 400)
