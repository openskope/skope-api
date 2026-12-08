#!/usr/bin/env python3
"""Provision a host-local file for SKOPE's Redis Compose secret."""

import argparse
import fcntl
import os
import re
import secrets
import stat
import sys
import tempfile
from pathlib import Path

DEFAULT_PATH = Path("/etc/skope-api/redis-password")
REPO_ROOT = Path(__file__).resolve().parents[1]
PASSWORD_PATTERN = re.compile(rb"[0-9a-f]{64}\n")


def validate_existing(directory_fd: int, name: str) -> bool:
    try:
        fd = os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd
        )
    except FileNotFoundError:
        return False
    with os.fdopen(fd, "rb") as existing:
        metadata = os.fstat(existing.fileno())
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or metadata.st_nlink != 1
            or stat.S_IMODE(metadata.st_mode) != 0o444
        ):
            raise ValueError("existing secret must be an owned, regular 0444 file")
        if PASSWORD_PATTERN.fullmatch(existing.read(66)) is None:
            raise ValueError(
                "existing secret must contain 64 lowercase hex digits and a newline"
            )
    return True


def write_secret(path: Path, *, rotate: bool) -> None:
    if not path.is_absolute() or path.resolve().is_relative_to(REPO_ROOT):
        raise ValueError("specify an absolute secret path outside the checkout")

    if not rotate:
        path.parent.mkdir(mode=0o700, exist_ok=True)
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        parent = os.fstat(directory_fd)
        if parent.st_uid != os.geteuid() or stat.S_IMODE(parent.st_mode) != 0o700:
            raise ValueError(
                "secret directory must be owned by the writer and have mode 0700"
            )
        fcntl.flock(directory_fd, fcntl.LOCK_EX)
        exists = validate_existing(directory_fd, path.name)
        if not rotate and exists:
            print(f"Redis secret already initialized at {path}")
            return
        if rotate and not exists:
            raise ValueError("Redis secret is missing; run make init-redis-secret first")

        fd, temporary = tempfile.mkstemp(prefix=".redis-password-", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as output:
                output.write(secrets.token_hex(32).encode("ascii") + b"\n")
                output.flush()
                os.fchmod(output.fileno(), 0o444)
                os.fsync(output.fileno())
            if rotate:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    print(f"Redis secret {'rotated' if rotate else 'initialized'} at {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "rotate"))
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()
    try:
        write_secret(args.path, rotate=args.action == "rotate")
    except (OSError, RuntimeError, ValueError) as err:
        print(f"Redis secret: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
