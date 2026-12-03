#!/bin/sh
set -eu

secret_file=/run/secrets/redis_password
password=$(cat "$secret_file")
case "$password" in
    *[!0123456789abcdef]*) password= ;;
esac
if [ "${#password}" -ne 64 ] || ! cmp -s "$secret_file" - <<EOF
$password
EOF
then
    echo 'Redis password secret must contain 64 lowercase hex digits and a trailing newline' >&2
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

exec docker-entrypoint.sh redis-server /usr/local/etc/redis/redis.conf \
    --protected-mode yes --aclfile "$acl_file"
