"""Generate six user services in a staging directory. Does not enable or start them."""
from pathlib import Path
import sys

ROOT = "%h/.local/share/amatsukaze"
UNITS = {
    "amatsukaze": ([], "bin/amatsukaze-api --cuda --gateway --home . --port 18763", None),
    "amatsukaze-resident": (["amatsukaze"], f"bin/kamimusuhi serve --config {ROOT}/config/resident.json", "providers"),
    "amatsukaze-edge": (["amatsukaze"], f"/usr/bin/python3 -I -B {ROOT}/edge.py {ROOT}/config", None),
    "amatsukaze-discord": (["amatsukaze-resident"], "bin/amatsukaze-discord", "discord"),
    "amatsukaze-slack": (["amatsukaze-resident"], "bin/amatsukaze-slack", "slack"),
    "amatsukaze-cloudflared": (["amatsukaze-edge"], "bin/cloudflared tunnel --no-autoupdate run", "cf_tunnel"),
}


def unit(name, deps, command, env):
    rows = ["[Unit]", f"Description={name}"]
    for dep in deps:
        rows += [f"After={dep}.service", f"Wants={dep}.service"]
    rows += ["", "[Service]", "Type=simple", "UMask=0077", "LimitCORE=0",
             "NoNewPrivileges=true", f"WorkingDirectory={ROOT}", "TimeoutStopSec=120",
             "Restart=on-failure", "RestartSec=8"]
    if env:
        rows.append(f"EnvironmentFile={ROOT}/config/{env}.env")
    if env in ("slack", "discord"):
        rows.append("Environment=AMATSUKAZE_LOCAL=1")
    if env == "discord":
        rows.append(f"Environment=STATE_DIRECTORY={ROOT}/discord")
    if env == "cf_tunnel":
        rows.append("Restart=always")
    if name == "amatsukaze":
        # Never create a replacement individual on a missing mount.
        rows.append(f"ExecStartPre=/usr/bin/test -s {ROOT}/individual/identity-manifest.json")
    exe = command if command.startswith("/") else f"{ROOT}/{command}"
    return "\n".join(rows + [f"ExecStart={exe}", "", "[Install]", "WantedBy=default.target", ""])


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(mode=0o700, exist_ok=False)
    for name, args in UNITS.items():
        (dest / (name + ".service")).write_text(unit(name, *args))
