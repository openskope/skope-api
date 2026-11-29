"""Verify the mounted Redis secret as the API runtime user."""

import argparse
import asyncio

from redis.exceptions import AuthenticationError

from app.config import get_settings
from app.store.jobs import RedisJobStore, read_redis_password


async def verify_auth():
    settings = get_settings()
    if not settings.redis_url or settings.redis_password_file is None:
        raise SystemExit("Redis URL and password secret are required")
    store = RedisJobStore(
        settings.redis_url, password_file=settings.redis_password_file
    )
    try:
        await store.healthcheck()
    except AuthenticationError:
        raise SystemExit(
            "The Redis password was rejected. To rotate it, follow the drain and "
            "recreate procedure in the deployment runbook."
        ) from None
    finally:
        await store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authenticate", action="store_true")
    if parser.parse_args().authenticate:
        asyncio.run(verify_auth())
    else:
        read_redis_password(get_settings().redis_password_file)
