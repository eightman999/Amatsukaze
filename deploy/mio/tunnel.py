"""Write a per-user launchd job for an existing verified SSH alias."""
import os
import plistlib
import re
import sys
from pathlib import Path


def render(alias, uid):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", alias) or not uid.isdecimal():
        raise ValueError("Expected SSH alias and remote UID")
    return {
        "Label": "local.amatsukaze.mio-tunnel",
        "ProgramArguments": ["/usr/bin/ssh", "-NT", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                             "-o", "ForwardAgent=no", "-o", "ForwardX11=no", "-o", "ExitOnForwardFailure=yes",
                             "-o", "ServerAliveInterval=25", "-o", "ServerAliveCountMax=3", "-o", "ConnectTimeout=10",
                             "-L", f"127.0.0.1:18768:/run/user/{uid}/mio-swarm/api.sock", alias],
        "KeepAlive": True, "ThrottleInterval": 20, "RunAtLoad": True,
    }


if __name__ == "__main__":
    os.umask(0o077)
    job = render(*sys.argv[1:])
    path = Path.home() / "Library/LaunchAgents" / (job["Label"] + ".plist")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        plistlib.dump(job, f)
    print(path)
