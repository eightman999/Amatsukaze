"""The installed gateway must import in isolation without the source tree."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class Installation(unittest.TestCase):
    def test_staged_gateway(self):
        installer = Path(__file__).resolve().with_name("install.sh")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            systemctl = root / "systemctl"
            systemctl.write_text('#!/bin/sh\n[ "$*" = "--user daemon-reload" ]\n')
            systemctl.chmod(0o700)
            env = {"HOME": tmp, "PATH": tmp + os.pathsep + os.defpath}
            subprocess.run(["bash", str(installer)], env=env, cwd=root, check=True)
            home = root / ".local/share/amatsukaze"
            subprocess.run([sys.executable, "-I", "-B", "-c",
                            "import runpy; runpy.run_path('gateway/gateway.py'); "
                            "import swarm_scale, gguf_widx"], cwd=home, env=env, check=True)
            for unit in ("muse", "memory", "swarm"):
                self.assertTrue((root / f".config/systemd/user/mio-{unit}.service").is_file())
