"""Pipeline abstraction for training loops.

A `Pipeline` is a sequence of `Stage`s, each annotated by where it runs:

  - ProcessStage:        N worker processes, shared input/output mp.Queues
  - ThreadStage:         one daemon thread (e.g. for `jax.device_get` to overlap
                         TPU->host DMA with the next train step)
  - AcceleratorStage:    invoked synchronously from the main thread; JAX dispatches
                         async so `Pipeline.step()` returns immediately

Stages are connected by queues; adjacent accelerator stages pass items
directly. An accelerator stage may not feed a process stage directly (pickling
lazy JAX arrays would block dispatch). Worker stages run autonomously; the main
loop drives accelerator stages via `Pipeline.step(side_inputs)`.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import threading
from typing import Any, Callable


class Stage:
    """Base for all pipeline stages.  Subclasses set `kind`."""

    name: str
    kind: str  # "process" | "thread" | "accelerator"


class ProcessStage(Stage):
    """N worker processes share one input mp.Queue and one output mp.Queue.

    The `target` callable runs in each worker with the signature
    ``target(input_queue, output_queue, shutdown_event, worker_id, num_workers, **args)``.
    If the stage is the head of the pipeline (no upstream stage), `input_queue`
    is None and the worker should ignore it (acting as a source).
    """

    kind = "process"

    def __init__(
        self,
        name: str,
        *,
        target: Callable,
        args: dict | None = None,
        num_workers: int,
        queue_size: int | None = None,
    ):
        self.name = name
        self.target = target
        self.args = args or {}
        self.num_workers = num_workers
        self.queue_size = queue_size
        # Set by Pipeline.setup()
        self._up_q: mp.Queue | queue.Queue | None = None
        self._down_q: mp.Queue | queue.Queue | None = None


class ThreadStage(Stage):
    """One daemon thread runs ``fn(item) -> item'`` over the input queue."""

    kind = "thread"

    def __init__(
        self,
        name: str,
        *,
        fn: Callable,
        queue_size: int | None = None,
    ):
        self.name = name
        self.fn = fn
        self.queue_size = queue_size
        self._up_q: queue.Queue | None = None
        self._down_q: queue.Queue | None = None


class AcceleratorStage(Stage):
    """A function called from the main thread inside `Pipeline.step()`.

    `fn(item, **side_inputs)` should return either:
      - ``(downstream_item, output_dict)`` — `downstream_item` flows to the next
        stage (or is dropped if no downstream); `output_dict` is returned to the
        caller of `step()` keyed under this stage's name.
      - just ``output_dict`` — equivalent to ``(None, output_dict)``.

    `build_jit` may be set to a callable that wraps `fn` for JIT compilation on
    first invocation.  It receives the first call's `(item, side_inputs_dict)`
    and must return a callable to use in place of `fn`.  If None, `fn` is called
    directly (the user can pre-jit it themselves).
    """

    kind = "accelerator"

    def __init__(
        self,
        name: str,
        *,
        fn: Callable,
        build_jit: Callable | None = None,
    ):
        self.name = name
        self.fn = fn
        self.build_jit = build_jit
        # Set by Pipeline.setup() and Pipeline.step()
        self._up_q: queue.Queue | mp.Queue | None = None
        self._down_q: queue.Queue | mp.Queue | None = None
        self._input_source: str = "queue"   # "queue" | "direct" | "none"
        self._output_sink: str = "queue"    # "queue" | "direct" | "none"
        self._compiled_fn: Callable | None = None


class Pipeline:
    """Wires a list of stages with appropriate queues and owns worker lifecycle.

    Lifecycle::

        pipeline = Pipeline([...stages...], queue_size=4)
        pipeline.setup()                         # spawn workers, start threads
        pipeline.put(item)                       # push to head input queue (if any)
        item = pipeline.get()                    # pop from tail output queue
        out = pipeline.step({stage_name: ..., ...})  # drive accelerator stages
        pipeline.shutdown()
    """

    def __init__(self, stages: list[Stage], queue_size: int = 4):
        self.stages = list(stages)
        self.queue_size = queue_size
        self.stages_by_name: dict[str, Stage] = {}
        for s in self.stages:
            if s.name in self.stages_by_name:
                raise ValueError(f"duplicate stage name: {s.name!r}")
            self.stages_by_name[s.name] = s
        self._shutdown_event: mp.synchronize.Event = mp.Event()
        self._worker_processes: list[mp.Process] = []
        self._threads: list[threading.Thread] = []
        self._acc_stages: list[AcceleratorStage] = []
        self._setup_done = False

    # -- setup -------------------------------------------------------------

    def _qsize(self, stage: Stage) -> int:
        return stage.queue_size if getattr(stage, "queue_size", None) else self.queue_size

    def setup(self):
        if self._setup_done:
            raise RuntimeError("Pipeline.setup() called twice")

        # 1) Validate adjacency.
        for i in range(len(self.stages) - 1):
            a, b = self.stages[i], self.stages[i + 1]
            if a.kind == "accelerator" and b.kind == "process":
                raise ValueError(
                    f"Stage '{a.name}' (accelerator) cannot directly feed "
                    f"'{b.name}' (process). Insert a ThreadStage between "
                    "them — lazy JAX arrays force materialization across mp.Queue."
                )

        # 2) Build queues between adjacent stages.
        for i in range(len(self.stages) - 1):
            a, b = self.stages[i], self.stages[i + 1]
            if a.kind == "accelerator" and b.kind == "accelerator":
                continue  # direct passing, no queue
            qsize = max(self._qsize(a), self._qsize(b))
            q: mp.Queue | queue.Queue
            if a.kind == "process" or b.kind == "process":
                q = mp.Queue(maxsize=qsize)
            else:
                q = queue.Queue(maxsize=qsize)
            a._down_q = q
            b._up_q = q

        # 3) Allocate head/tail queues where the loop needs one.
        head = self.stages[0]
        tail = self.stages[-1]
        if head is not tail or head.kind != "accelerator":
            # Head input queue: ThreadStage needs an input queue to read from;
            # ProcessStage as head is a "source" so leaves None.
            if head.kind == "thread":
                if head._up_q is None:
                    head._up_q = queue.Queue(maxsize=self._qsize(head))
            # Tail output queue: every worker stage as tail needs an output queue
            # for the user to .get() from.
            if tail.kind != "accelerator" and tail._down_q is None:
                if tail.kind == "thread":
                    tail._down_q = queue.Queue(maxsize=self._qsize(tail))
                else:
                    tail._down_q = mp.Queue(maxsize=self._qsize(tail))

        # 4) Set up each stage.
        for s in self.stages:
            if isinstance(s, ProcessStage):
                self._setup_process(s)
            elif isinstance(s, ThreadStage):
                self._setup_thread(s)
            # AcceleratorStage: nothing to set up; main thread drives via step().

        # 5) Compute per-acc-stage routing for step().
        self._acc_stages = [s for s in self.stages if s.kind == "accelerator"]
        for s in self._acc_stages:
            i = self.stages.index(s)
            prev = self.stages[i - 1] if i > 0 else None
            nxt = self.stages[i + 1] if i + 1 < len(self.stages) else None
            s._input_source = (
                "none" if prev is None
                else "direct" if prev.kind == "accelerator"
                else "queue"
            )
            s._output_sink = (
                "none" if nxt is None
                else "direct" if nxt.kind == "accelerator"
                else "queue"
            )

        self._setup_done = True

    def _setup_process(self, stage: ProcessStage):
        in_q, out_q = stage._up_q, stage._down_q
        for worker_id in range(stage.num_workers):
            p = mp.Process(
                target=stage.target,
                kwargs=dict(
                    input_queue=in_q,
                    output_queue=out_q,
                    shutdown_event=self._shutdown_event,
                    worker_id=worker_id,
                    num_workers=stage.num_workers,
                    **stage.args,
                ),
            )
            p.start()
            self._worker_processes.append(p)

    def _setup_thread(self, stage: ThreadStage):
        in_q, out_q = stage._up_q, stage._down_q
        fn = stage.fn
        shutdown = self._shutdown_event

        def loop():
            while not shutdown.is_set():
                try:
                    item = in_q.get(timeout=1.0)
                except queue.Empty:
                    continue
                result = fn(item)
                while not shutdown.is_set():
                    try:
                        out_q.put(result, timeout=1.0)
                        break
                    except queue.Full:
                        continue

        t = threading.Thread(target=loop, daemon=True)
        t.start()
        self._threads.append(t)

    # -- runtime -----------------------------------------------------------

    def input_queue(self, stage_name: str):
        """The queue from which `stage_name` reads its input."""
        return self.stages_by_name[stage_name]._up_q

    def output_queue(self, stage_name: str):
        """The queue into which `stage_name` writes its output."""
        return self.stages_by_name[stage_name]._down_q

    def put(self, item):
        """Push `item` to the head stage's input queue."""
        head = self.stages[0]
        if head._up_q is None:
            raise RuntimeError(
                f"Pipeline head stage '{head.name}' has no input queue. "
                "Source-style ProcessStages have no input by design."
            )
        head._up_q.put(item)

    def get(self):
        """Pop one item from the tail stage's output queue."""
        tail = self.stages[-1]
        if tail._down_q is None:
            raise RuntimeError(
                f"Pipeline tail stage '{tail.name}' has no output queue. "
                "Accelerator tail stages emit their outputs via Pipeline.step()."
            )
        return tail._down_q.get()

    def step(self, side_inputs: dict[str, dict] | None = None) -> dict[str, Any]:
        """Drive every accelerator stage once, in pipeline order.

        For each accelerator stage:
          - pull `item` from upstream (queue, or direct from a previous acc stage,
            or `None` if it's a source)
          - call `fn(item, **side_inputs.get(stage.name, {}))`
          - if `fn` returned a 2-tuple ``(downstream_item, output_dict)``, push
            `downstream_item` to the next queue (or pass directly to next acc);
            otherwise treat the return value as `output_dict` with no downstream.

        Returns a dict mapping stage name to its `output_dict`.
        """
        if not self._setup_done:
            raise RuntimeError("Pipeline.setup() must be called before step()")
        side_inputs = side_inputs or {}
        outputs: dict[str, Any] = {}
        direct_value: Any = None

        for s in self._acc_stages:
            if s._input_source == "direct":
                item = direct_value
            elif s._input_source == "queue":
                item = s._up_q.get()
            else:
                item = None

            kw = side_inputs.get(s.name, {})

            fn = s._compiled_fn
            if fn is None:
                if s.build_jit is not None:
                    fn = s.build_jit(item, kw)
                else:
                    fn = s.fn
                s._compiled_fn = fn

            result = fn(item, **kw)
            if isinstance(result, tuple) and len(result) == 2:
                downstream, output_dict = result
            else:
                downstream, output_dict = None, result
            outputs[s.name] = output_dict

            if s._output_sink == "direct":
                direct_value = downstream
            elif s._output_sink == "queue":
                s._down_q.put(downstream)

        return outputs

    # -- shutdown ----------------------------------------------------------

    def shutdown(self):
        if not self._setup_done:
            return
        self._shutdown_event.set()

        # Drain queues so worker feeder threads in this process don't block exit.
        seen_qs: set[int] = set()

        def _maybe_cancel(q):
            if q is None or id(q) in seen_qs:
                return
            seen_qs.add(id(q))
            if hasattr(q, "cancel_join_thread"):
                q.cancel_join_thread()

        for s in self.stages:
            _maybe_cancel(getattr(s, "_up_q", None))
            _maybe_cancel(getattr(s, "_down_q", None))

        for t in self._threads:
            t.join(timeout=10)
        for p in self._worker_processes:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        self._worker_processes.clear()
        self._threads.clear()
        self._setup_done = False

    def __enter__(self):
        if not self._setup_done:
            self.setup()
        return self

    def __exit__(self, *exc):
        self.shutdown()
