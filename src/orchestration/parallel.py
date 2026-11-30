"""Process pool for multi-item pipeline runs.

ARIMA fitting holds the GIL, so threads cannot run items in parallel; worker
processes can. Each worker builds its own :class:`PipelineRunner` over the
same SQLite database once, then runs whole items and returns the
:class:`PipelineResult` (traces are written by the worker, persistence is left
to the caller). Items are independent and every model is deterministic, so
results match a sequential run.
"""

from __future__ import annotations

import logging as std_logging
import multiprocessing
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

from src.agents.llm_client import LLMClient
from src.agents.schemas import PipelineResult
from src.config.settings import Settings
from src.logging.logger import get_logger

logger = get_logger(__name__)

ItemCallback = Callable[[str, PipelineResult | None, Exception | None], None]

_worker_runner = None


def _init_worker(settings: Settings, llm: LLMClient | None, log_level: int) -> None:
    global _worker_runner
    from src.db.repository import SQLiteRepository
    from src.logging.logger import configure_logging
    from src.orchestration.runner import PipelineRunner

    configure_logging(settings.outputs.logs_dir, level=std_logging.getLevelName(log_level))
    _worker_runner = PipelineRunner(settings, repository=SQLiteRepository(settings), llm=llm)


def _run_item(item_id: str, overrides: dict[str, float] | None) -> PipelineResult:
    return _worker_runner.run_item(item_id, overrides)


class PipelinePool:
    """Lazily started pool of pipeline worker processes (reused across batches)."""

    def __init__(self, settings: Settings, llm: LLMClient | None, workers: int) -> None:
        self.settings = settings
        self.llm = llm
        self.workers = workers
        self._executor: ProcessPoolExecutor | None = None

    def _pool(self) -> ProcessPoolExecutor:
        if self._executor is None:
            self._executor = ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_worker,
                initargs=(self.settings, self.llm, std_logging.getLogger().level),
            )
        return self._executor

    def run(self, item_ids: Sequence[str], on_item: ItemCallback,
            overrides: dict[str, float] | None = None) -> list[str]:
        """Run ``item_ids`` in the workers, calling ``on_item`` as each one finishes.

        Returns:
            Item ids that were not run because the pool broke (the caller may run
            them in-process).
        """
        try:
            pool = self._pool()
            futures = {pool.submit(_run_item, item, overrides): item for item in item_ids}
        except (OSError, NotImplementedError, RuntimeError) as exc:
            # e.g. hosts without POSIX semaphores: run everything in-process instead.
            logger.warning("pipeline_pool_unavailable", error=str(exc))
            self.shutdown()
            return list(item_ids)
        unfinished = set(item_ids)
        try:
            for future in as_completed(futures):
                item = futures[future]
                try:
                    result = future.result()
                except BrokenProcessPool:
                    raise
                except Exception as exc:  # noqa: BLE001 - one bad item must not stop the batch
                    on_item(item, None, exc)
                else:
                    on_item(item, result, None)
                unfinished.discard(item)
        except BrokenProcessPool:
            logger.exception("pipeline_pool_broken", remaining=len(unfinished))
            self.shutdown()
        return [i for i in item_ids if i in unfinished]

    def shutdown(self) -> None:
        """Cancel queued items and wait for the workers to exit (no orphaned processes)."""
        executor, self._executor = self._executor, None
        if executor is None:
            return
        try:
            executor.shutdown(wait=True, cancel_futures=True)
        except Exception:  # noqa: BLE001 - a half-started or broken pool may fail to stop cleanly
            logger.warning("pipeline_pool_shutdown_failed")
            for process in list((getattr(executor, "_processes", None) or {}).values()):
                if process.is_alive():
                    process.terminate()
