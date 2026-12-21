#!/usr/bin/env bash
# Install files only. Run from the repository checkout as the target user.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
home="$HOME/.local/share/amatsukaze"
units="$HOME/.config/systemd/user"
mkdir -p "$home/gateway" "$units"
for file in gateway.py context.py muse.sh ../../scripts/fusion/portable/{encoders.py,lock.json}; do
    install -m 600 "$file" "$home/gateway/"
done
for unit in mio-{muse,swarm,memory}.service; do
    install -m 600 "$unit" "$units/"
done
systemctl --user daemon-reload
