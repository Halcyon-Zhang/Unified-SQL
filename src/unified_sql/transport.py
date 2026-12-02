"""Async OpenAI-compatible transport with one sticky endpoint per trajectory."""

from __future__ import annotations

import asyncio
import json
import os
import random
from types import SimpleNamespace

import aiohttp


class InferenceError(RuntimeError):
    """A failure in the endpoint or API contract, independent of SQL quality."""


class Client:
    def __init__(self, endpoint, config):
        self.endpoint = endpoint
        self.config = config
        key = os.environ.get("UNIFIED_SQL_API_KEY")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        limit = config.concurrency_per_endpoint
        self.session = aiohttp.ClientSession(
            headers=headers,
            connector=aiohttp.TCPConnector(limit=limit),
            timeout=aiohttp.ClientTimeout(total=config.request_timeout, connect=25),
        )
        self.slots = asyncio.Semaphore(limit)
        self.active = 0
        self.peak_active = 0

    async def close(self):
        await self.session.close()

    async def complete(self, messages, tools):
        config = self.config
        request = {
            "model": config.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "top_k": config.top_k,
            "max_tokens": config.max_output_tokens,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        for attempt in range(5):
            async with self.slots:
                self.active += 1
                self.peak_active = max(self.peak_active, self.active)
                try:
                    async with self.session.post(
                        self.endpoint + "/chat/completions", json=request
                    ) as response:
                        body = await response.read()
                        status = response.status
                    if status == 200:
                        try:
                            result = json.loads(body)
                            choices = [
                                SimpleNamespace(
                                    message=x["message"],
                                    finish_reason=x.get("finish_reason"),
                                )
                                for x in result["choices"]
                            ]
                            if not choices or not isinstance(choices[0].message, dict):
                                raise ValueError
                        except (ValueError, KeyError, TypeError) as exc:
                            raise InferenceError(
                                "Endpoint returned an invalid chat completion"
                            ) from exc
                        return SimpleNamespace(
                            choices=choices,
                            usage=result.get("usage"),
                            model=result.get("model"),
                            id=result.get("id"),
                        )
                    error = f"Endpoint HTTP {status}"
                    if status not in (408, 429) and status < 500:
                        raise InferenceError(error)
                except (aiohttp.ClientError, TimeoutError) as exc:
                    error = type(exc).__name__
                finally:
                    self.active -= 1
            if attempt < 4:
                await asyncio.sleep(min(30, 2**attempt) + random.random() * 2)
        raise InferenceError(error)

    async def doctor(self):
        async with self.session.get(self.endpoint + "/models") as response:
            data = await response.json()
            if response.status != 200 or self.config.model not in {
                x["id"] for x in data.get("data", [])
            }:
                raise InferenceError("Configured model is missing from the endpoint")
        sample_tool = {
            "type": "function",
            "function": {
                "name": "report_number",
                "parameters": {
                    "type": "object",
                    "properties": {"answer": {"type": "integer"}},
                    "required": ["answer"],
                },
            },
        }
        r = await self.complete(
            [
                {
                    "role": "user",
                    "content": "Calculate 7 plus 5 and call report_number with the answer.",
                }
            ],
            [sample_tool],
        )
        m = r.choices[0].message
        if not any(
            c.get("function", {}).get("name") == "report_number"
            for c in (m.get("tool_calls") or [])
        ):
            raise InferenceError("A native function call was not returned")
        return {
            "model": r.model,
            "native_function_call": True,
            "thinking_returned": bool(
                m.get("reasoning_content")
                or (r.usage or {})
                .get("completion_tokens_details", {})
                .get("reasoning_tokens")
            ),
        }
