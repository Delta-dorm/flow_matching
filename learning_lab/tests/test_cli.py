import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
class CLITests(unittest.TestCase):
    def command(self,*args,ok=True):
        p=subprocess.run([sys.executable,"-m","learning_lab.run",*map(str,args)],cwd=ROOT,text=True,capture_output=True)
        if ok:
            self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        else:
            self.assertNotEqual(p.returncode,0)
        return p
    def test_cpu_artifacts_overwrite_and_resume_equivalence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); config=root/"test.json"
            config.write_text(json.dumps(dict(seed=7,steps=12,batch_size=32,hidden=16,lr=.001,eval_samples=32,eval_nfes=[4],log_every=4,device="cpu")),encoding="utf-8")
            full,partial=root/"full",root/"partial"
            self.command("--config",config,"--run-dir",full)
            self.command("--config",config,"--run-dir",partial,"--steps",6)
            self.command("--config",config,"--run-dir",partial,"--resume",partial/"checkpoint.pt")
            a=torch.load(full/"checkpoint.pt",weights_only=True,map_location="cpu")
            b=torch.load(partial/"checkpoint.pt",weights_only=True,map_location="cpu")
            self.assertEqual(a["step"],12); self.assertEqual(b["step"],12)
            for key in a["model"]:
                torch.testing.assert_close(a["model"][key],b["model"][key],rtol=0,atol=0)
            for name in ["config.json","environment.json","loss.csv","metrics.json","samples.png","trajectories.png","loss.png","checkpoint.pt"]:
                self.assertTrue((full/name).is_file(),name)
            metrics=json.loads((full/"metrics.json").read_text())
            self.assertEqual(len(metrics["samplers"]),2)
            self.command("--config",config,"--run-dir",full,ok=False)
            self.command("--config",config,"--run-dir",partial,"--resume",partial/"checkpoint.pt","--seed",99,ok=False)
if __name__=="__main__":
    unittest.main()
