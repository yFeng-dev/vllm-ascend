# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Concurrent P/D example for MooncakeConnectorV2 with use_layerwise=true."""

import argparse
import asyncio
import copy
import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse


@dataclass
class Allocation:
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    params: dict | None = None
    prefill: asyncio.Task | None = None


async def with_prefill(awaitable, prefill: asyncio.Task):
    """Stop a blocked D operation when P fails; preserve caller cancellation."""
    operation = asyncio.ensure_future(awaitable)
    completed = False
    try:
        await asyncio.wait((operation, prefill), return_when=asyncio.FIRST_COMPLETED)
        if prefill.done():
            prefill.result()
        result = await operation
        completed = True
        return result
    finally:
        if not operation.done():
            operation.cancel()
        (outcome,) = await asyncio.gather(operation, return_exceptions=True)
        if not completed and isinstance(outcome, httpx.Response):
            await outcome.aclose()


def create_app(prefill_url: str, decode_url: str, advertised_url: str, timeout: float = 120) -> FastAPI:
    """One proxy process owns both dispatch tasks and allocation rendezvous."""
    allocations: dict[str, Allocation] = {}

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(timeout=timeout, limits=httpx.Limits(max_connections=None)) as client:
            app.state.client = client
            yield

    app = FastAPI(lifespan=lifespan)

    async def prefill(api: str, body: dict, transfer_id: str, headers: dict) -> None:
        payload = copy.deepcopy(body)
        payload.update(stream=False, max_tokens=1, min_tokens=1)
        if "max_completion_tokens" in payload:
            payload["max_completion_tokens"] = 1
        payload.pop("stream_options", None)
        payload["kv_transfer_params"] = {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "transfer_id": transfer_id,
            "destination_url": f"{advertised_url.rstrip('/')}/v1/allocations/{transfer_id}",
        }
        response = await app.state.client.post(f"{prefill_url.rstrip('/')}{api}", json=payload, headers=headers)
        try:
            response.raise_for_status()
        finally:
            await response.aclose()

    @app.get("/v1/allocations/{transfer_id}")
    async def allocation(transfer_id: str):
        state = allocations.get(transfer_id)
        if state is None:
            raise HTTPException(410, "Transfer is no longer active")
        try:
            await asyncio.wait_for(state.ready.wait(), timeout)
        except TimeoutError as error:
            raise HTTPException(504, "D allocation timed out") from error
        if state.params is None:
            raise HTTPException(410, "Transfer was cancelled")
        return state.params

    @app.post("/v1/metaserver")
    async def metaserver(request: Request):
        params = await request.json()
        state = allocations.get(params.get("request_id"))
        if state is None:
            raise HTTPException(410, "Transfer is no longer active")
        if state.params is not None and state.params != params:
            raise HTTPException(409, "A transfer cannot replace its D allocation")
        state.params = params
        state.ready.set()
        assert state.prefill is not None
        try:
            await asyncio.shield(state.prefill)
        except Exception as error:
            raise HTTPException(502, "Prefill failed") from error
        return {"status": "ok"}

    async def handle(request: Request):
        body = await request.json()
        prompt = body.get("prompt")
        if (
            body.get("n", 1) != 1
            or body.get("best_of", 1) != 1
            or (isinstance(prompt, list) and (not prompt or not all(isinstance(token, int) for token in prompt)))
        ):
            raise HTTPException(400, "Concurrent proxy supports one prompt and n=best_of=1 per request")
        if body.get("kv_transfer_params"):
            raise HTTPException(400, "The proxy supplies kv_transfer_params")
        transfer_id = uuid.uuid4().hex
        headers = {"X-Request-Id": transfer_id}
        authorization = request.headers.get("authorization")
        if authorization is None and (key := os.environ.get("OPENAI_API_KEY")):
            authorization = f"Bearer {key}"
        if authorization:
            headers["Authorization"] = authorization
        api = request.url.path
        state = allocations[transfer_id] = Allocation()
        prefill_task = asyncio.create_task(prefill(api, body, transfer_id, headers))
        state.prefill = prefill_task
        payload = copy.deepcopy(body)
        payload["kv_transfer_params"] = {
            "do_remote_decode": False,
            "do_remote_prefill": True,
            "transfer_id": transfer_id,
            "metaserver": f"{advertised_url.rstrip('/')}/v1/metaserver",
        }

        async def cleanup():
            allocations.pop(transfer_id, None)
            state.params = None
            state.ready.set()
            if not prefill_task.done():
                prefill_task.cancel()
            await asyncio.gather(prefill_task, return_exceptions=True)

        response = None
        try:
            downstream = app.state.client.build_request(
                "POST", f"{decode_url.rstrip('/')}{api}", json=payload, headers=headers
            )
            response = await with_prefill(app.state.client.send(downstream, stream=True), prefill_task)
            response.raise_for_status()
        except BaseException:
            if response is not None:
                await response.aclose()
            await cleanup()
            raise
        assert response is not None

        async def stream():
            try:
                chunks = response.aiter_bytes().__aiter__()
                while True:
                    try:
                        chunk = await with_prefill(anext(chunks), prefill_task)
                    except StopAsyncIteration:
                        break
                    yield chunk
                await prefill_task
            finally:
                await response.aclose()
                await cleanup()

        return StreamingResponse(stream(), media_type="text/event-stream" if body.get("stream") else "application/json")

    app.add_api_route("/v1/completions", handle, methods=["POST"])
    app.add_api_route("/v1/chat/completions", handle, methods=["POST"])
    return app


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--prefill-url", required=True)
    parser.add_argument("--decode-url", required=True)
    parser.add_argument("--advertised-url", required=True, help="Proxy HTTP URL reachable from both P and D")
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    uvicorn.run(
        create_app(args.prefill_url, args.decode_url, args.advertised_url, args.timeout),
        host=args.host,
        port=args.port,
    )
