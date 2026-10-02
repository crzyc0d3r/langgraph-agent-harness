"""Long-term memory that only accepts verified conclusions."""

from __future__ import annotations

import json
from pathlib import Path


class MemoryStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.items: list[dict] = []

    def write(self, conclusion: str, *, request: str, verified: bool) -> bool:
        if not verified:          # the only rule that matters: no unverified writes
            return False
        item = {"conclusion": conclusion, "request": request}
        self.items.append(item)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(item) + "\n")
        return True
