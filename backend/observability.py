"""
Observability for the Personal Dev Agent.
Logs every run to:
  1. W&B — traces, metrics, and a full event table per run
  2. JSONL — local flat file for offline inspection / replay
"""

import json
import os
import time
import uuid
from pathlib import Path
from datetime import datetime, timezone

# W&B is optional — agent still works without it
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "dev-agent")
LOGS_DIR = Path(os.environ.get("AGENT_LOGS_DIR", "./logs"))


class RunTracker:
    """
    Tracks a single agent run.
    Call .start() before the loop, .log_event() for each event,
    and .finish() when done.
    """

    def __init__(self, task: str):
        self.task = task
        self.run_id = str(uuid.uuid4())[:8]
        self.started_at = datetime.now(timezone.utc)
        self.events: list[dict] = []
        self.tool_calls: list[dict] = []
        self.iterations = 0
        self.status = "running"
        self._wandb_run = None
        self._start_time = time.time()

    def start(self):
        """Initialize W&B run and local log file."""
        LOGS_DIR.mkdir(parents=True, exist_ok=True)

        if WANDB_AVAILABLE and os.environ.get("WANDB_API_KEY"):
            try:
                self._wandb_run = wandb.init(
                    project=WANDB_PROJECT,
                    name=f"run-{self.run_id}",
                    config={
                        "task": self.task,
                        "run_id": self.run_id,
                        "model": "claude-opus-4-5",
                        "max_iterations": 10,
                    },
                    tags=["dev-agent"],
                    reinit=True,
                )
            except Exception as e:
                print(f"[observability] W&B init failed: {e}")
                self._wandb_run = None

        self._log_jsonl({"type": "run_start", "task": self.task, "run_id": self.run_id})
        return self

    def log_event(self, event: dict):
        """Record a single agent event (thinking / tool_call / tool_result / done)."""
        enriched = {
            **event,
            "run_id": self.run_id,
            "elapsed_s": round(time.time() - self._start_time, 2),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.events.append(enriched)
        self._log_jsonl(enriched)

        event_type = event.get("type")

        if event_type == "tool_call":
            self.tool_calls.append({
                "iteration": event.get("iteration"),
                "tool": event.get("tool"),
                "input": json.dumps(event.get("input", {})),
            })
            self.iterations = max(self.iterations, event.get("iteration", 0))

        if event_type == "done":
            self.status = "done"

        # Stream step metrics to W&B
        if self._wandb_run:
            try:
                step = len(self.events)
                metrics = {"event_type": event_type, "elapsed_s": enriched["elapsed_s"]}
                if event_type == "tool_call":
                    metrics["tool"] = event.get("tool")
                    metrics["iteration"] = event.get("iteration")
                self._wandb_run.log(metrics, step=step)
            except Exception:
                pass

    def finish(self):
        """Finalize the run — log summary metrics and close W&B."""
        duration = round(time.time() - self._start_time, 2)

        # Count tool usage
        tool_counts: dict[str, int] = {}
        for tc in self.tool_calls:
            tool_counts[tc["tool"]] = tool_counts.get(tc["tool"], 0) + 1

        summary = {
            "type": "run_summary",
            "run_id": self.run_id,
            "status": self.status,
            "duration_s": duration,
            "total_iterations": self.iterations,
            "total_events": len(self.events),
            "total_tool_calls": len(self.tool_calls),
            "tool_usage": tool_counts,
            "task": self.task,
        }

        self._log_jsonl(summary)

        if self._wandb_run:
            try:
                # Log summary metrics
                self._wandb_run.summary.update({
                    "duration_s": duration,
                    "total_iterations": self.iterations,
                    "total_tool_calls": len(self.tool_calls),
                    "status": self.status,
                    **{f"tool/{k}": v for k, v in tool_counts.items()},
                })

                # Log full event table
                if self.events:
                    table = wandb.Table(
                        columns=["timestamp", "type", "tool", "iteration", "elapsed_s", "preview"],
                        data=[
                            [
                                e.get("timestamp", ""),
                                e.get("type", ""),
                                e.get("tool", "") or None,
                                e.get("iteration", "") if isinstance(e.get("iteration"), int) else None,
                                e.get("elapsed_s", ""),
                                _preview(e),
                            ]
                            for e in self.events
                        ]
                    )
                    self._wandb_run.log({"events": table})

                # Log tool call table
                if self.tool_calls:
                    tc_table = wandb.Table(
                        columns=["iteration", "tool", "input"],
                        data=[[tc["iteration"], tc["tool"], tc["input"]] for tc in self.tool_calls]
                    )
                    self._wandb_run.log({"tool_calls": tc_table})

                self._wandb_run.finish()
            except Exception as e:
                print(f"[observability] W&B finish error: {e}")

        return summary

    def _log_jsonl(self, record: dict):
        """Append a record to the local JSONL log file."""
        log_file = LOGS_DIR / f"{self.started_at.strftime('%Y-%m-%d')}.jsonl"
        try:
            with open(log_file, "a") as f:
                f.write(json.dumps(record) + "\n")
        except Exception as e:
            print(f"[observability] JSONL write error: {e}")


def _preview(event: dict) -> str:
    """Generate a short human-readable preview of an event for the W&B table."""
    t = event.get("type", "")
    if t == "thinking":
        text = event.get("text", "")
        return text[:120] + "..." if len(text) > 120 else text
    elif t == "tool_call":
        inp = event.get("input", {})
        first_val = next(iter(inp.values()), "") if inp else ""
        return f"{event.get('tool')}({str(first_val)[:80]})"
    elif t == "tool_result":
        result = event.get("result", "")
        return result[:120] + "..." if len(result) > 120 else result
    elif t == "done":
        text = event.get("text", "")
        return text[:120] + "..." if len(text) > 120 else text
    return ""