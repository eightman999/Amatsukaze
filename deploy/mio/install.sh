#!/usr/bin/env bash
# Install files only. Run from the repository checkout as the target user.
set -euo pipefail
umask 077
if [[ -n "${MIO_RECALL_BIN:-}" && "$MIO_RECALL_BIN" != /* ]]; then
    MIO_RECALL_BIN="$PWD/$MIO_RECALL_BIN"
fi
if [[ -n "${MIO_RECALL_BIN:-}" ]]; then
    test -s "$MIO_RECALL_BIN"
fi
cd "$(dirname "$0")"
home="$HOME/.local/share/amatsukaze"
units="$HOME/.config/systemd/user"
mkdir -p "$home/gateway" "$units"
for file in gateway.py auto_route.py context.py swarm_scale.py gguf_widx.py answer.py read_tools.py edit_tools.py code_tasks.py decision.py multi_tools.py evidence.py deliberation.py retry.py shadow.py muse_stream.py muse.sh ../../scripts/fusion/portable/{encoders.py,plan.py,lock.json}; do
    install -m 600 "$file" "$home/gateway/"
done
if [[ -n "${MIO_RECALL_BIN:-}" ]]; then
    install -m 700 "$MIO_RECALL_BIN" "$home/gateway/mio-recall"
fi
for unit in mio-{muse,swarm,memory}.service; do
    install -m 600 "$unit" "$units/"
done
systemctl --user daemon-reload
