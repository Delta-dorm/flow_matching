import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASH=shutil.which("bash")
if not BASH and Path("C:/Program Files/Git/bin/bash.exe").is_file():
    BASH="C:/Program Files/Git/bin/bash.exe"

@unittest.skipUnless(BASH,"bash is unavailable")
class ScriptTests(unittest.TestCase):
    def test_preflight_and_training_receive_same_overrides(self):
        with tempfile.TemporaryDirectory() as temp:
            tmp=Path(temp); wrapper=tmp/"python-wrapper.sh"; log=tmp/"calls.txt"
            wrapper.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$LOG_FILE"\n',encoding="utf-8",newline="\n")
            wrapper.chmod(0o755)
            env=dict(os.environ,PYTHON=wrapper.as_posix(),LOG_FILE=log.as_posix())
            subprocess.run([BASH,"learning_lab/scripts/server_run.sh","learning_lab/configs/server.json","runs/script-test","--device","cpu","--steps","4"],cwd=ROOT,env=env,check=True)
            calls=log.read_text().splitlines()
            self.assertEqual(len(calls),2)
            self.assertIn("--preflight-only",calls[0])
            for call in calls:
                self.assertIn("--device cpu",call)
                self.assertIn("--steps 4",call)
if __name__=="__main__":
    unittest.main()
