"""Stock prices from the repository of the MOSEK tutorials.

They are not part of this repository, because their origin is not stated there. The file (23 MB) is downloaded on first
use, checked against a hash and kept in data/cache.
"""

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"
SOURCE = "https://raw.githubusercontent.com/MOSEK/Tutorials/3546744c54495bf44da0bc863e935540992d10ed/stochastic-risk"
FILES = {
    "allPrices.txt": "632c39a297f14ea4e3ef200fb8a0c91de5f8014cbe3aee074f785fb7d2ba70c0",
}


def fetch(name: str) -> Path:
    url, target = f"{SOURCE}/{name}", CACHE / Path(name).name
    if not target.exists():
        with urllib.request.urlopen(url, timeout=120) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != FILES[name]:
            raise RuntimeError(f"{url} has changed since the reference values were recorded")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as file:
            file.write(content)
        os.replace(file.name, target)  # atomic, because several tests may download at the same time
    return target
