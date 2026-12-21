"""Shared admission budget for OpenRouter's hosted Parallel searches."""

import fcntl
import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


SEARCH_LIMIT = 600
SEARCH_WINDOW_SECONDS = 60
DEFAULT_SEARCHES_PER_REQUEST = 20
MIN_PENDING_SECONDS = 240
LEGACY_PENDING_SECONDS = 900
_THREAD_LOCK = threading.Lock()


class ParallelSearchBudget:
    def __init__(self, path: Path, limit: int = SEARCH_LIMIT, window: float = SEARCH_WINDOW_SECONDS):
        self.path = path
        self.limit = limit
        self.window = window
        self._changed = threading.Condition()

    @contextmanager
    def _locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Lock a separate inode because the ledger itself is atomically replaced.
        with _THREAD_LOCK, self.path.with_suffix(".lock").open("a+b") as lock:
            # Blocking NFS locks can take seconds to wake on a short transaction.
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.025)
            # Use the filesystem clock so all workers agree.
            os.utime(lock.fileno(), None)
            now = os.fstat(lock.fileno()).st_mtime
            try:
                state = json.loads(self.path.read_text())
            except FileNotFoundError:
                state = {}
            yield state, now

    def _save(self, state):
        with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as file:
            tmp = Path(file.name)
            try:
                json.dump(state, file, separators=(",", ":"))
                file.flush()
                os.fsync(file.fileno())
                os.replace(tmp, self.path)
            finally:
                tmp.unlink(missing_ok=True)

    def reserve(self, searches: int, *, request_timeout: float = 0,
                wait_timeout: float = LEGACY_PENDING_SECONDS + 2 * SEARCH_WINDOW_SECONDS) -> str:
        if not 1 <= searches <= self.limit:
            raise ValueError(f"Parallel search reservation must be between 1 and {self.limit}.")
        deadline = time.monotonic() + wait_timeout
        with self._changed:
            while True:
                with self._locked() as (state, now):
                    legacy = [key for key, (_, expiry) in state.items() if expiry is None]
                    for key in legacy:
                        state[key][1] = now + LEGACY_PENDING_SECONDS + self.window
                    state = {key: pair for key, pair in state.items() if pair[1] > now}
                    if sum(pair[0] for pair in state.values()) + searches <= self.limit:
                        ticket = uuid4().hex
                        state[ticket] = [searches, now + max(request_timeout, MIN_PENDING_SECONDS) + self.window]
                        self._save(state)
                        return ticket
                    if legacy:
                        self._save(state)
                    next_expiry = min(pair[1] for pair in state.values())
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(f"Timed out waiting for the shared Parallel search budget at {self.path}.")
                # Completions wake local waiters. Other processes discover changes by polling.
                self._changed.wait(min(5, remaining, next_expiry - now))

    def finish(self, ticket: str, *, used: int | None = None) -> None:
        with self._changed, self._locked() as (state, now):
            previous = state.get(ticket)
            if previous is None and not used:
                return
            # If a response arrives after its lease was pruned, charge its known usage anyway.
            reserved = previous[0] if previous is not None else (used or 0)
            count = reserved if used is None else used
            if not 0 <= count <= reserved:
                raise ValueError(f"Invalid settled search count: {count} of {reserved}.")
            if count:
                # Individual search timestamps are hidden, so keep the settled count
                # for a full window after the final response.
                state[ticket] = [count, now + self.window]
            else:
                state.pop(ticket, None)
            self._save(state)
            if count < reserved:
                self._changed.notify_all()


PARALLEL_SEARCH_BUDGET = ParallelSearchBudget(Path.home() / ".cache/decision-assistants/parallel-search-budget.json")
