import argparse
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import tts_cpu as mod

class WorkerTests(unittest.TestCase):
    def test_split_and_balance(self):
        chunks = mod.split_text("word " * 500)
        self.assertTrue(all(0 < len(c) <= 220 for c in chunks))
        self.assertEqual(" ".join(chunks), ("word " * 500).strip())
        parts = {f"part{i}": ["x" * 220] * (1+i%7) for i in range(43)}
        bins, loads = mod.balanced_assign(parts, 20)
        self.assertEqual(sorted(x for b in bins for x in b), sorted(parts))
        self.assertEqual(len(bins), 20)
        self.assertLessEqual(max(loads) - min(loads), max(map(mod.weight, parts.values())))

    def test_batch_output_preserves_original_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path.cwd()
            try:
                os.chdir(tmp)
                Path("texts").mkdir()
                Path("texts/part474.txt").write_text("a"*200+". "+"b"*150+". "+"c"*210+".")
                args = argparse.Namespace(text_dir="texts",shard=None,parts=["part474"],
                    budget_minutes=5,auto_tune=False,threads=1,batch=2,ref="dummy",steps=16)
                def fake_generate(model, prompt, texts, steps):
                    return [bytes([ord(t[0])]) for t in texts]
                with patch.object(mod,"init_model",return_value=(None,None)), patch.object(mod,"generate",side_effect=fake_generate), patch.object(mod,"atomic_audio",side_effect=lambda p,a:p.write_bytes(a)):
                    self.assertEqual(mod.worker(args),0)
                with zipfile.ZipFile("out/part474_chunks.zip") as z:
                    self.assertEqual(z.namelist(),["0000.wav","0001.wav","0002.wav"])
                    self.assertEqual([z.read(n) for n in z.namelist()],[b"a",b"b",b"c"])
            finally:
                os.chdir(old)

if __name__ == "__main__":
    unittest.main()
