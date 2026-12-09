import asyncio
import threading

from contextlib import asynccontextmanager
from dataclasses import dataclass


@dataclass
class _LockEntry:
    lock: asyncio.Lock
    users: int = 0


_entries: dict[str, _LockEntry] = {}
_entries_guard = threading.Lock()


@asynccontextmanager
async def lock_project(project_id: str):
    with _entries_guard:
        entry = _entries.get(project_id)
        if entry is None:
            entry = _LockEntry(asyncio.Lock())
            _entries[project_id] = entry
        entry.users += 1

    try:
        async with entry.lock:
            yield
    finally:
        with _entries_guard:
            entry.users -= 1
            if entry.users == 0 and _entries.get(project_id) is entry:
                del _entries[project_id]
