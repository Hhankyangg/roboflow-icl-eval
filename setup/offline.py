"""Install a dedicated layout-only test root. It cannot pass capture/run."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

root = Path(os.environ["ROBOICL_DATA_ROOT"])
base = Path(os.environ["BASE_DATA"])
root.mkdir(parents=True, exist_ok=True)
for name in ["runtime-data", "selected"]:
    link = root / name
    if not link.is_symlink():
        link.symlink_to(base / name, target_is_directory=True)
    if link.resolve() != (base / name).resolve():
        raise ValueError("Offline workspace already bound to another data root")
lock = json.loads(Path("configs/data.lock.json").read_text())["assets"]
manifest = dict(lock, scope="explicit-files", files=[])
for name, expected in json.loads(
    Path("configs/offline_layouts.json").read_text()
).items():
    out = root / name
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        endpoint = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        url = f"{endpoint}/datasets/{lock['repo_id']}/resolve/{lock['revision']}/{name}"
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            p = Path(tmp) / "layout.json"
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--max-time",
                    "90",
                    "-o",
                    str(p),
                    url,
                ],
                check=True,
            )
            if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
                raise ValueError(name)
            p.replace(out)
    if hashlib.sha256(out.read_bytes()).hexdigest() != expected:
        raise ValueError(name)
    manifest["files"].append(dict(path=name, size=out.stat().st_size, sha256=expected))
(root / ".roboicl-assets.json").write_text(json.dumps(manifest))
