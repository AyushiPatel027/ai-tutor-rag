from abc import ABC, abstractmethod


class StorageProvider(ABC):
    @abstractmethod
    async def upload(self, key: str, content: bytes, content_type: str | None = None) -> str:
        """Uploads content under `key`, returning a reference to it.

        For local storage this is a filesystem path; for R2 it's the object key (not a
        signed URL -- retrieval goes back through `download`, not a public link, unless
        R2_PUBLIC_BASE_URL is configured for a bucket with public access, see r2_provider.py).
        """

    @abstractmethod
    async def download(self, key: str) -> bytes:
        """Fetches the content previously stored under `key`."""
