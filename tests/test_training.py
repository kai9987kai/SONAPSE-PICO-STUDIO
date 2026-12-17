"""Optional CPU companion regressions. Run using Python's unittest discover."""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import train
from train import np, torch, pico, GRUAgent


class Training(unittest.TestCase):
    teacher = ROOT / "models" / "ascent.pico"

    def test_pinned_codec_and_identical_controllers(self):
        catalog = json.loads((ROOT/"fixtures/catalog.json").read_bytes())
        hashes = catalog["github"][0]["sha256"]
        for name in ("pico.py", "env.py", "policy.py"):
            src = ROOT/"python/ascent"/name
            self.assertEqual(sha256(src.read_bytes()).hexdigest(), hashes["src/ascent/"+name])
        a, b = self.teacher.read_bytes(), (ROOT/"models/aion.pico").read_bytes()
        self.assertNotEqual(a, b)
        first, second = train.decode(a), train.decode(b)
        for key in pico.GRU_TENSORS:
            np.testing.assert_array_equal(first[key], second[key])

    def test_forward_matches_exported_numpy_recurrence(self):
        source = train.decode(self.teacher.read_bytes())
        projected = train.project(source, 9)
        pruned = train.prune(projected, 0.1)
        self.assertTrue(np.count_nonzero(pruned["w_hh"]) < pruned["w_hh"].size)
        rng = np.random.default_rng(646)
        x = rng.normal(size=(2, 8, 55)).astype(np.float32)
        for bits in (4, 8, 16, 32):
            params = {k: torch.tensor(v) for k,v in pruned.items()}
            logits = train.forward(params, torch.tensor(x), bits).numpy()
            control = GRUAgent(train.decode(train.encode(pruned, bits)))
            control.reset(batch=2)
            for t in range(x.shape[1]):
                control.step(x[:,t])
                np.testing.assert_allclose(logits[:,t], control.logits, rtol=0, atol=1e-5)

    def test_reject_bad_checksum_shape_overlap_and_unsupported_architecture(self):
        raw = self.teacher.read_bytes()
        for sample in (raw[:-1], b"PK", (ROOT/"models/connectome.pico").read_bytes()):
            with self.assertRaises(ValueError):
                train.decode(sample)
        for key, value in [(b'"in_dim":55', b'"in_dim":54'), (b'"offset":168', b'"offset":100')]:
            mutated = raw[:-32].replace(key,value,1)
            self.assertNotEqual(raw[:-32], mutated)
            with self.assertRaises(ValueError):
                train.decode(mutated + sha256(mutated).digest())

    def test_resume_is_exact_and_native_trace_matches(self):
        with tempfile.TemporaryDirectory() as temp:
            resumed, direct = Path(temp)/"a", Path(temp)/"b"
            args = ["--teacher", str(self.teacher), "--train", "3", "--eval", "2",
                    "--hidden", "7", "--prune", ".08", "--qat"]
            train.main(args + ["--out",str(resumed),"--epochs","1"])
            with self.assertRaises(ValueError):
                train.main(args + ["--out",str(resumed),"--epochs","2","--resume","--bits","8"])
            a = train.main(args + ["--out",str(resumed),"--epochs","2","--resume"])
            b = train.main(args + ["--out",str(direct),"--epochs","2"])
            for key in ("id", "losses", "models", "validationByNoise", "studentTraceSha256"):
                self.assertEqual(a[key], b[key])
            self.assertEqual(len(list(resumed.glob("report-*.json"))),2)
            trace, student = resumed/"student.ptrc", resumed/"student.pico"
            self.assertEqual(struct.unpack_from("<4sIII", trace.read_bytes()), (b"PTRC",2,55,4))
            self.assertEqual(a["models"]["student"]["sha256"], sha256(student.read_bytes()).hexdigest())
            checkpoint = resumed/"checkpoint.bin"
            checkpoint.write_bytes(checkpoint.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                train.main(args + ["--out",str(resumed),"--epochs","3","--resume"])
            cli = ROOT/"native/build"/("pico_cli.exe" if os.name == "nt" else "pico_cli")
            if cli.exists():
                out = subprocess.check_output([cli,"verify",student,trace,"--rom","--compact","--json"])
                self.assertEqual(json.loads(out)["status"],"PASS")

    def test_paired_effect(self):
        rows = [[5,60],[4,60],[5,21],[2,60]]
        control = [[5,31],[5,57],[3,60],[2,60]]
        self.assertEqual(train.paired(rows, control), {"wins":1, "losses":1, "ties":2, "successDifference":0.})


if __name__ == "__main__":
    unittest.main()
