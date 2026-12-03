"""Verify the mounted Redis secret as the API runtime user."""

import argparse
import asyncio
import sys

from redis.exceptions import AuthenticationError, ConnectionError, TimeoutError

from app.config import get_settings
from app.store.jobs import RedisJobStore, read_redis_password


async def verify_auth(*, allow_unavailable: bool):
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
    except (ConnectionError, TimeoutError):
        if not allow_unavailable:
            raise
        print(
            "Current Redis is unavailable. The deploy will verify authentication after startup.",
            file=sys.stderr,
        )
    finally:
        await store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authenticate", action="store_true")
    parser.add_argument("--allow-unavailable", action="store_true")
    args = parser.parse_args()
    if args.authenticate:
        asyncio.run(verify_auth(allow_unavailable=args.allow_unavailable))
    else:
        read_redis_password(get_settings().redis_password_file)
