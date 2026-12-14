# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Upstream router discovery and connector-owned allocation rendezvous."""

import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import httpx
from fastapi import HTTPException
from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils import MooncakeBootstrapServer
from vllm.utils.network_utils import make_zmq_path


def allocation_url(bootstrap_addr: str, engine_id: str, transfer_id: str) -> str:
    return f"{bootstrap_addr.rstrip('/')}/ascend/allocations/{quote(engine_id, safe='')}/{quote(transfer_id, safe='')}"


@dataclass
class _Allocation:
    expires_at: float
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    params: dict[str, Any] | None = None


class AscendMooncakeBootstrapServer(MooncakeBootstrapServer):
    """Keep upstream /register and /query; exchange D allocations separately.

    Entries are immutable and retained for all P ranks until the transfer timeout.
    Both GET-before-POST and POST-before-GET are supported. All registry access
    occurs on the HTTP event loop, including shutdown wakeups.
    """

    def __init__(self, host: str, port: int, *, timeout: float | None = None):
        super().__init__(host, port)
        self.timeout = timeout if timeout is not None else envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
        self.allocations: OrderedDict[tuple[str, str], _Allocation] = OrderedDict()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closing = False
        route = "/ascend/allocations/{engine_id}/{transfer_id}"
        self.app.post(route)(self.publish_allocation)
        self.app.get(route)(self.get_allocation)

    def _entry(self, engine_id: str, transfer_id: str) -> _Allocation:
        self._loop = asyncio.get_running_loop()
        if self._closing:
            raise HTTPException(503, "Bootstrap service is stopping")
        if not any(entry.engine_id == engine_id for entry in self.workers.values()):
            raise HTTPException(404, "Unknown producer engine")
        now = time.monotonic()
        while self.allocations:
            oldest = next(iter(self.allocations.values()))
            if oldest.expires_at > now:
                break
            self.allocations.popitem(last=False)
        key = engine_id, transfer_id
        if key not in self.allocations:
            if len(self.allocations) >= 16000:
                raise HTTPException(503, "Allocation registry is full")
            self.allocations[key] = _Allocation(now + self.timeout)
        return self.allocations[key]

    async def publish_allocation(self, engine_id: str, transfer_id: str, params: dict[str, Any]):
        if params.get("request_id") != transfer_id:
            raise HTTPException(400, "Allocation transfer ID mismatch")
        entry = self._entry(engine_id, transfer_id)
        if entry.params is not None and entry.params != params:
            raise HTTPException(409, "Allocation is immutable")
        entry.params = params
        entry.ready.set()
        return {"status": "ok"}

    async def get_allocation(self, engine_id: str, transfer_id: str):
        entry = self._entry(engine_id, transfer_id)
        try:
            await asyncio.wait_for(entry.ready.wait(), max(0, entry.expires_at - time.monotonic()))
        except TimeoutError as exc:
            raise HTTPException(408, "Timed out waiting for D allocation") from exc
        if self._closing:
            raise HTTPException(503, "Bootstrap service is stopping")
        return entry.params

    def shutdown(self):
        def wake_waiters():
            self._closing = True
            for entry in self.allocations.values():
                entry.ready.set()

        loop = getattr(self, "_loop", None)
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(wake_waiters)
        super().shutdown()


def start_bootstrap(worker, port: int) -> tuple[str, AscendMooncakeBootstrapServer | None]:
    """Start one registry per P service and publish each engine's DP identity."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
        get_mooncake_bootstrap_addr,
        should_launch_bootstrap_server,
    )

    host, _ = get_mooncake_bootstrap_addr(worker.vllm_config)
    address = make_zmq_path("http", host, port)
    server = None
    try:
        if worker.pcp_rank == 0 and should_launch_bootstrap_server(worker.vllm_config):
            server = AscendMooncakeBootstrapServer("0.0.0.0", port)
            server.start()
        # The router uses engine IDs only. Register one representative per DP
        # engine; Ascend's existing metadata service supplies the full topology.
        if worker.tp_rank == worker.pp_rank == worker.pcp_rank == 0:
            parallel = worker.vllm_config.parallel_config
            dp_rank = parallel.data_parallel_rank_local if parallel.local_engines_only else parallel.data_parallel_index
            payload = dict(engine_id=worker.engine_id, dp_rank=dp_rank, tp_rank=0, pp_rank=0, addr=address)
            deadline = time.monotonic() + 30
            with httpx.Client(timeout=5) as client:
                while True:
                    try:
                        client.post(address + "/register", json=payload).raise_for_status()
                        break
                    except (httpx.ConnectError, httpx.TimeoutException):
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.1)
    except BaseException:
        if server is not None:
            server.shutdown()
        raise
    return address, server
