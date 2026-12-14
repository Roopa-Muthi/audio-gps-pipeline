"""
Ships validated, hashed events to S3.

Uploads run in a thread pool executor (boto3 is synchronous) so they
never block the asyncio event loop driving audio/GPS/LangGraph.
Failures are swallowed-and-logged rather than raised, since a slow/broken
S3 upload should never take down the live pipeline — that's a background
concern, not a hot-path one.
"""
import asyncio
import json
import logging

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from app.config import settings

logger = logging.getLogger("s3_uploader")


class S3Uploader:
    def __init__(self):
        self._client = boto3.client("s3", region_name=settings.S3_REGION)

    def _put_sync(self, key: str, body: bytes):
        self._client.put_object(
            Bucket=settings.S3_BUCKET,
            Key=key,
            Body=body,
            ContentType="application/json",
        )

    async def upload_event(self, event: dict):
        if not settings.S3_BUCKET:
            logger.warning("S3_BUCKET not configured — skipping upload for %s", event.get("event_id"))
            return
        key = f"{settings.S3_PREFIX}{event['event_id']}.json"
        body = json.dumps(event).encode("utf-8")
        loop = asyncio.get_event_loop()
        try:
            await loop.run_in_executor(None, self._put_sync, key, body)
        except (BotoCoreError, ClientError) as e:
            logger.error("S3 upload failed for %s: %s", key, e)
