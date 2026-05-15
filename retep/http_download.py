from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlparse, unquote

import requests


def _filename_from_response(url: str, resp: requests.Response) -> str:
    cd = resp.headers.get("Content-Disposition") or ""
    m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', cd, re.I)
    if m:
        return unquote(m.group(1).strip())
    path = urlparse(url).path
    name = Path(path).name
    return name or "download.bin"


def download_url(url: str, out_dir: Path, *, timeout: int = 120) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        fname = _filename_from_response(url, r)
        dest = out_dir / fname
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
        tmp.replace(dest)
    return dest
