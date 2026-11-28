"""Where uploaded originals are kept. Search never reads them (chunk text and vectors are in the database);
they are kept so a box can be re-indexed later, for example with a new embedding model.

Backends:
  local     - backend/data/uploads/<user>/<box>/<file>. Fine on one machine; lost on hosts whose disk is
              wiped on every deploy.
  supabase  - a Supabase Storage bucket. Set ATRIUM_SUPABASE_URL, ATRIUM_SUPABASE_SERVICE_KEY and
              ATRIUM_STORAGE_BUCKET. The service key stays on the server; the bucket should be private.
"""
import os
import shutil
from urllib.parse import quote

import httpx

from .config import settings


def _path(user_id: str, box_id: str, filename: str = "") -> str:
    return "/".join(p for p in (user_id, box_id, os.path.basename(filename)) if p)


def _supabase() -> tuple[str, dict]:
    base = f"{settings.supabase_url.rstrip('/')}/storage/v1/object"
    key = settings.supabase_service_key
    return base, {"Authorization": f"Bearer {key}", "apikey": key}


async def save(user_id: str, box_id: str, filename: str, data: bytes, content_type: str = "application/octet-stream") -> None:
    if settings.storage == "supabase":
        base, headers = _supabase()
        url = f"{base}/{settings.storage_bucket}/{quote(_path(user_id, box_id, filename))}"
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(url, content=data, headers={**headers, "Content-Type": content_type, "x-upsert": "true"})
        resp.raise_for_status()
        return
    folder = os.path.join(settings.data_dir, "uploads", user_id, box_id)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, os.path.basename(filename)), "wb") as f:
        f.write(data)


async def delete_box(user_id: str, box_id: str, filenames: list[str]) -> None:
    """Remove a box's originals. Best effort: a storage hiccup never blocks deleting the box itself."""
    try:
        if settings.storage == "supabase":
            base, headers = _supabase()
            async with httpx.AsyncClient(timeout=60) as client:
                await client.request("DELETE", f"{base}/{settings.storage_bucket}", headers=headers,
                                     json={"prefixes": [_path(user_id, box_id, f) for f in filenames]})
            return
        shutil.rmtree(os.path.join(settings.data_dir, "uploads", user_id, box_id), ignore_errors=True)
    except httpx.HTTPError:
        pass
