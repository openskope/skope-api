#!/bin/sh
set -eu

password=$(cat /run/secrets/redis_password)
if [ -z "$password" ]; then
    echo 'Redis password secret is empty' >&2
    exit 1
fi

digest=$(printf '%s' "$password" | sha256sum)
digest=${digest%% *}
unset password

umask 077
acl_file=/etc/skope-redis.acl
{
    printf '%s\n' 'user default reset'
    # Allow the redis-py handshake and the job store's reads and transactions.
    printf 'user skope reset on #%s %s %s\n' "$digest" \
        '~job:* ~submission:* ~extraction:admission ~extraction:lease:*' \
        '+ping +hello +client|setinfo +get +set +mget +del +watch +unwatch +multi +exec +discard'
} > "$acl_file"
chgrp redis "$acl_file"
chmod 0640 "$acl_file"

exec docker-entrypoint.sh redis-server --protected-mode yes --save "" --appendonly no --aclfile "$acl_file"
