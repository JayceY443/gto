"""Persistence adapters for saving and loading strategy data."""

import json
import pickle
from pathlib import Path
from typing import Any


class JsonAdapter:
    def save(self, data: dict[str, Any], path: str) -> None:
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        with open(path_obj, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def load(self, path: str) -> dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


class PickleAdapter:
    def save(self, data: dict[str, Any], path: str) -> None:
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        with open(path_obj, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    def load(self, path: str) -> dict[str, Any]:
        with open(path, "rb") as f:
            return pickle.load(f)
