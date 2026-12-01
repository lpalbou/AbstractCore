"""A call stopped while it waited for a busy shared Hugging Face model never generates (2026-12-01).

`_InstanceGenerationWorker` runs every operation on one provider instance's model on one worker thread.
A shared instance (a host pool serving two runs, the server lending a resident model) makes a call
wait behind another run. A caller that stopped meanwhile (its cancel event set: a client that left)
used to start its generation anyway once the worker was free. Now the queued call raises
`GenerationCancelledError` without running, streamed (`stream`) and not (`run`). No model.
"""
from __future__ import annotations

import threading

import pytest

from abstractcore.exceptions import GenerationCancelledError
from abstractcore.providers.huggingface_provider import _InstanceGenerationWorker
from tests.timing import patient

LIMIT = patient(20.0)


def _hold(worker: _InstanceGenerationWorker):
    """Another run holds the worker until the returned event is set (deterministic: no sleeps)."""
    released, holding = threading.Event(), threading.Event()

    def run():
        holding.set()
        released.wait(LIMIT)

    holder = threading.Thread(target=lambda: worker.run(run), daemon=True)
    holder.start()
    assert holding.wait(LIMIT)
    return released, holder


@pytest.mark.parametrize("streamed", [False, True], ids=["run", "stream"])
def test_a_call_cancelled_while_queued_never_runs(streamed):
    worker = _InstanceGenerationWorker("test-cancel-queued")
    released, holder = _hold(worker)
    ran, outcome = [], {}
    cancel = threading.Event()

    def call():
        ran.append(1)
        return iter(["x"]) if streamed else "x"

    def caller():
        try:
            result = worker.stream(call, cancel_event=cancel) if streamed else worker.run(call, cancel_event=cancel)
            outcome["result"] = list(result) if streamed else result
        except GenerationCancelledError as exc:
            outcome["cancelled"] = exc

    t = threading.Thread(target=caller, daemon=True)
    t.start()
    cancel.set()  # the caller stops while the holder still has the model (queued or about to queue)
    released.set()
    holder.join(LIMIT)
    t.join(LIMIT)
    assert ran == [] and "cancelled" in outcome, outcome


@pytest.mark.parametrize("streamed", [False, True], ids=["run", "stream"])
def test_a_call_not_cancelled_still_runs_after_the_holder(streamed):
    worker = _InstanceGenerationWorker("test-not-cancelled")
    released, holder = _hold(worker)
    out = {}

    def caller():
        result = worker.stream(lambda: iter(["x"])) if streamed else worker.run(lambda: "x")
        out["result"] = list(result) if streamed else result

    t = threading.Thread(target=caller, daemon=True)
    t.start()
    released.set()
    t.join(LIMIT)
    holder.join(LIMIT)
    assert out["result"] == (["x"] if streamed else "x")
