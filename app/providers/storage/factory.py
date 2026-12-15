from functools import lru_cache

from app.config import settings
from app.providers.storage.base import StorageProvider


@lru_cache
def get_storage_provider() -> StorageProvider:
    provider = settings.storage_provider.lower()
    if provider == "local":
        from app.providers.storage.local_provider import LocalStorageProvider

        return LocalStorageProvider()
    if provider == "r2":
        from app.providers.storage.r2_provider import R2StorageProvider

        return R2StorageProvider()
    raise ValueError(f"Unknown STORAGE_PROVIDER: {settings.storage_provider}")
