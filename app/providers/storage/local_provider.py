import asyncio
from pathlib import Path

from app.config import settings
from app.providers.storage.base import StorageProvider


class LocalStorageProvider(StorageProvider):
    """Dev/test fallback -- saves under a local directory. Not what KVM4 production uses
    (see R2StorageProvider), but keeps the service runnable with zero cloud credentials."""

    def __init__(self) -> None:
        self.root = Path(settings.storage_local_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    async def upload(self, key: str, content: bytes, content_type: str | None = None) -> str:
        dest = self.root / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, dest.write_bytes, content)
        return str(dest)

    async def download(self, key: str) -> bytes:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, (self.root / key).read_bytes)
