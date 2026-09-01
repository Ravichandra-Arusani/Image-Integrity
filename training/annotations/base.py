from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class AnnotationInspector(ABC):
    @abstractmethod
    def inspect(self, path: Path) -> dict: ...
