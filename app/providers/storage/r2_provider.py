import asyncio

import boto3

from app.config import settings
from app.providers.storage.base import StorageProvider


class R2StorageProvider(StorageProvider):
    """Cloudflare R2 -- S3-compatible object storage, used for the KVM4 production deploy.

    R2 has no AWS region concept; boto3 still requires *a* value, so "auto" (R2's documented
    placeholder) is passed. Credentials are R2 API tokens (Cloudflare dashboard -> R2 ->
    "Manage API tokens"), not Cloudflare account API tokens -- those are a different thing
    and won't authenticate here.
    """

    def __init__(self) -> None:
        self.bucket = settings.r2_bucket_name
        self.client = boto3.client(
            "s3",
            endpoint_url=f"https://{settings.r2_account_id}.r2.cloudflarestorage.com",
            aws_access_key_id=settings.r2_access_key_id,
            aws_secret_access_key=settings.r2_secret_access_key,
            region_name="auto",
        )

    async def upload(self, key: str, content: bytes, content_type: str | None = None) -> str:
        loop = asyncio.get_running_loop()
        kwargs = {"Bucket": self.bucket, "Key": key, "Body": content}
        if content_type:
            kwargs["ContentType"] = content_type
        await loop.run_in_executor(None, lambda: self.client.put_object(**kwargs))
        return key

    async def download(self, key: str) -> bytes:
        loop = asyncio.get_running_loop()

        def _get() -> bytes:
            return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()

        return await loop.run_in_executor(None, _get)
