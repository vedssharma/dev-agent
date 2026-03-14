"""
FastAPI server for the Personal Dev Agent.
Streams agent events via Server-Sent Events (SSE).
"""

import json
import asyncio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from agent import run_agent

app = FastAPI(title="Personal Dev Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TaskRequest(BaseModel):
    task: str


@app.post("/run")
async def run_task(request: TaskRequest):
    """Stream agent events as SSE."""

    async def event_stream():
        loop = asyncio.get_event_loop()
        queue = asyncio.Queue()

        def on_event(event):
            loop.call_soon_threadsafe(queue.put_nowait, event)

        # Run agent in thread pool to avoid blocking
        async def run_in_thread():
            await loop.run_in_executor(None, run_agent, request.task, on_event)
            queue.put_nowait(None)  # Sentinel

        asyncio.create_task(run_in_thread())

        while True:
            event = await queue.get()
            if event is None:
                break
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/health")
async def health():
    return {"status": "ok"}
