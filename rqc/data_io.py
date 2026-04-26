from __future__ import annotations

from pathlib import Path
import json

import numpy as np


def save_npz_with_metadata(path: Path, arrays: dict[str, np.ndarray], metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(arrays)
    payload["metadata_json"] = np.array(json.dumps(metadata), dtype=object)
    np.savez_compressed(path, **payload)


def load_npz_with_metadata(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    data = np.load(path, allow_pickle=True)
    arrays = {k: data[k] for k in data.files if k != "metadata_json"}
    metadata = json.loads(str(data["metadata_json"].item()))
    return arrays, metadata
