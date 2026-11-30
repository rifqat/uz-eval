"""DGX'ga ko'chirish uchun qo'shilgan qismlar testlari: qurilma.py (aniqlik siyosati), modellar.py (manifest
tekshiruvi), muhit_umumiy.sh (GPU tanlovi himoyasi) va run_B.sh dagi done_or. GPU va model yuklanmaydi.

Ishga tushirish:  .venv/bin/python -m unittest tests.test_dgx -v
"""
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import qurilma as Q  # noqa: E402


def wr(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


class TestQurilma(unittest.TestCase):
    def test_pick_device(self):
        self.assertEqual(Q.pick_device("cpu"), "cpu")
        self.assertEqual(Q.pick_device("cuda:1"), "cuda:1")
        self.assertIn(Q.pick_device(None), ("cuda", "mps", "cpu"))

    def test_bf16_faqat_aniq_sorovda(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("UZ_EVAL_BF16", None)
            with mock.patch.object(Q, "_cuda_native_bf16", return_value=True):
                self.assertFalse(Q.bf16_enabled("cuda"))      # standart: float32
                os.environ["UZ_EVAL_BF16"] = "1"
                self.assertTrue(Q.bf16_enabled("cuda"))
                self.assertTrue(Q.bf16_enabled("cuda:1"))
                self.assertFalse(Q.bf16_enabled("mps"))       # MPS/CPU da hech qachon
                self.assertFalse(Q.bf16_enabled("cpu"))
            with mock.patch.object(Q, "_cuda_native_bf16", return_value=False):  # V100: apparatda bf16 yo'q
                self.assertFalse(Q.bf16_enabled("cuda"))
            os.environ.pop("UZ_EVAL_BF16", None)

    def test_pick_dtype_cuda_standarti_float32(self):
        import torch
        import compare_uz_retrieval as cur
        cfg = {"bf16": True}
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("UZ_EVAL_BF16", None)
            with mock.patch.object(Q, "_cuda_native_bf16", return_value=True):
                self.assertEqual(cur.pick_dtype(cfg, "cuda"), torch.float32)
                self.assertEqual(cur.pick_dtype(cfg, "mps"), torch.float32)
                os.environ["UZ_EVAL_BF16"] = "1"
                self.assertEqual(cur.pick_dtype(cfg, "cuda"), torch.bfloat16)
                self.assertEqual(cur.pick_dtype({}, "cuda"), torch.float32)  # bf16 bayrog'isiz yozuv
            os.environ.pop("UZ_EVAL_BF16", None)

    def test_set_fp32_policy(self):
        self.assertEqual(Q.set_fp32_policy("mps"), "default")
        self.assertEqual(Q.set_fp32_policy("cpu"), "default")
        with mock.patch.dict(os.environ, {"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1"}):
            with self.assertRaises(SystemExit):
                Q.set_fp32_policy("cuda")
            self.assertEqual(Q.set_fp32_policy("mps"), "default")  # MPS da tekshirilmaydi ham

    def test_env_info(self):
        info = Q.env_info("cpu")
        for k in ("host", "platform", "python", "device", "torch", "device_name", "bf16_used", "transformers",
                  "sentence-transformers", "mxbai-rerank"):
            self.assertIn(k, info)
        self.assertEqual(info["device_name"], "cpu")
        self.assertFalse(info["bf16_used"])
        json.dumps(info)  # natija JSON iga yoziladi


class TestModellarManifest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def make_repo(self, repo, sha, files, refs=None):
        d = os.path.join(self.cache, "models--" + repo.replace("/", "--"))
        for f in files:
            p = os.path.join(d, "snapshots", sha, f)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            wr(p, "x")
        if refs:
            os.makedirs(os.path.join(d, "refs"), exist_ok=True)
            wr(os.path.join(d, "refs", "main"), refs)

    def test_check(self):
        import modellar as M
        self.make_repo("a/b", "s1", ["config.json", "1_Pooling/config.json"], refs="s1")
        self.make_repo("c/d", "p1", ["model.safetensors"], refs="other")  # pinned: refs/main ahamiyatsiz
        entries = [{"repo": "a/b", "revision": "s1", "set_refs_main": True,
                    "files": ["config.json", "1_Pooling/config.json"]},
                   {"repo": "c/d", "revision": "p1", "set_refs_main": False, "files": ["model.safetensors"]}]
        self.assertEqual(M.check(entries, self.cache), [])
        entries[0]["files"].append("tokenizer.json")
        entries[1]["set_refs_main"] = True
        probs = M.check(entries, self.cache)
        self.assertEqual(len(probs), 2)
        self.assertTrue(any("1 fayl yo'q" in p for p in probs))
        self.assertTrue(any("refs/main=other" in p for p in probs))

    def test_yukla_hf_home_siz_ishlamaydi(self):
        import modellar as M
        env = {k: v for k, v in os.environ.items() if k != "HF_HOME"}
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(SystemExit) as cm:
                M.main(["yukla", "--manifest", "yoq.json"])
            self.assertIn("HF_HOME", str(cm.exception))

    def test_manifest_mac_fayli(self):
        """Loyihadagi modellar_mac.json: run_A/run_B dagi barcha HF modellar va kod repolari bor."""
        with open(os.path.join(HERE, "modellar_mac.json"), encoding="utf-8") as f:
            m = json.load(f)
        repos = {e["repo"]: e for e in m["entries"]}
        for r in ("Snowflake/snowflake-arctic-embed-l-v2.0", "BAAI/bge-reranker-v2-m3", "Qwen/Qwen3-Reranker-4B",
                  "mixedbread-ai/mxbai-rerank-large-v2", "BAAI/bge-reranker-v2-gemma", "facebook/nllb-200-3.3B",
                  "jinaai/xlm-roberta-flash-implementation", "nomic-ai/nomic-bert-2048", "Alibaba-NLP/new-impl",
                  "intfloat/multilingual-e5-large"):
            self.assertIn(r, repos)
        pinned = repos["Alibaba-NLP/gte-multilingual-base"]
        self.assertTrue(pinned["pinned_in_code"])
        self.assertFalse(pinned["set_refs_main"])
        self.assertEqual(pinned["revision"], "3a27607e6a68d1ea949a635b70c7ca4796b8f574")
        for e in m["entries"]:
            self.assertRegex(e["revision"], r"^[0-9a-f]{40}$")
            self.assertTrue(e["files"])


def bash(script, cwd, env=None, path_prefix=None):
    e = dict(os.environ)
    for k in ("UZ_GPU", "UZ_GPU_FORCE", "OLLAMA_URL", "HF_HOME", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"):
        e.pop(k, None)
    if path_prefix:
        e["PATH"] = path_prefix + os.pathsep + e["PATH"]
    e.update(env or {})
    return subprocess.run(["bash", "-c", script], cwd=cwd, env=e, capture_output=True, text=True)


class TestMuhitUmumiy(unittest.TestCase):
    """muhit_umumiy.sh: NVIDIA mashinasida GPU aniq tanlanmasa yoki band bo'lsa to'xtaydi."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name
        self.src = os.path.join(HERE, "muhit_umumiy.sh")
        self.bin = os.path.join(self.d, "bin")
        os.makedirs(self.bin)

    def tearDown(self):
        self.tmp.cleanup()

    def fake_nvidia_smi(self, compute_apps=""):
        p = os.path.join(self.bin, "nvidia-smi")
        with open(p, "w") as f:
            f.write("#!/usr/bin/env bash\n")
            f.write('case "$*" in *query-compute-apps*) printf "%s" ' + repr(compute_apps) + ' ;; esac\n')
        os.chmod(p, 0o755)

    def run_src(self, env=None, with_smi=False):
        script = f'. "{self.src}"; echo "OK CVD=${{CUDA_VISIBLE_DEVICES:-}} ORDER=${{CUDA_DEVICE_ORDER:-}} ' \
                 f'OLLAMA=$OLLAMA_URL TF32=$NVIDIA_TF32_OVERRIDE"'
        return bash(script, self.d, env, self.bin if with_smi else None)

    def test_mac_ozgarmaydi(self):
        bo_sh = os.path.join(self.d, "bosh_path")  # nvidia-smi yo'q PATH (DGX da /usr/bin/nvidia-smi bor)
        os.makedirs(bo_sh)
        r = bash(f'PATH="{bo_sh}"; . "{self.src}"; echo "OK CVD=${{CUDA_VISIBLE_DEVICES:-}} '
                 f'OLLAMA=$OLLAMA_URL"', self.d)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("OK CVD= OLLAMA=http://127.0.0.1:11434", r.stdout)

    def test_gpu_tanlanmasa_toxtaydi(self):
        self.fake_nvidia_smi()
        r = self.run_src(with_smi=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("UZ_GPU", r.stderr)

    def test_gpu_tanlangan(self):
        self.fake_nvidia_smi()
        r = self.run_src({"UZ_GPU": "1"}, with_smi=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("OK CVD=1 ORDER=PCI_BUS_ID", r.stdout)
        self.assertIn("TF32=0", r.stdout)

    def test_band_gpu(self):
        self.fake_nvidia_smi("1234, python3.12, 13000 MiB\n")
        r = self.run_src({"UZ_GPU": "0"}, with_smi=True)
        self.assertEqual(r.returncode, 3)
        self.assertIn("python3.12", r.stderr)
        r = self.run_src({"UZ_GPU": "0", "UZ_GPU_FORCE": "1"}, with_smi=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_muhit_env_oqiladi(self):
        self.fake_nvidia_smi()
        wr(os.path.join(self.d, "muhit.env"), 
            "UZ_GPU=2\nOLLAMA_URL=http://127.0.0.1:11435\nHF_HOME=/tmp/hf_x\n")
        r = bash(f'. "{self.src}"; echo "CVD=$CUDA_VISIBLE_DEVICES OLLAMA=$OLLAMA_URL HF=$HF_HOME"; '
                 f'env | grep -c "^HF_HOME="', self.d, path_prefix=self.bin)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("CVD=2 OLLAMA=http://127.0.0.1:11435 HF=/tmp/hf_x", r.stdout)
        self.assertTrue(r.stdout.strip().endswith("1"))  # HF_HOME eksport qilingan (bola jarayonlar ko'radi)


class TestRunBDoneOr(unittest.TestCase):
    def test_xato_bolsa_qayta(self):
        with open(os.path.join(HERE, "run_B.sh"), encoding="utf-8") as f:
            src = f.read()
        fn = re.search(r"^done_or\(\) \{.*?^\}", src, re.S | re.M).group(0)
        with tempfile.TemporaryDirectory() as d:
            wr(os.path.join(d, "a.json"), "{}")
            wr(os.path.join(d, "a.txt"), "> reranker x\n  XATO: OutOfMemoryError\n")
            wr(os.path.join(d, "b.json"), "{}")
            wr(os.path.join(d, "b.txt"), "=> nDCG@10=0.9\n")
            wr(os.path.join(d, "c.json"), "{}")  # .txt yo'q (masalan data/ dagi tarjima)
            r = bash(fn + "\n done_or a.json; echo A=$?; done_or b.json; echo B=$?; done_or c.json; echo C=$?; "
                     "done_or yoq.json; echo D=$?", d)
        self.assertIn("A=1", r.stdout)
        self.assertIn("B=0", r.stdout)
        self.assertIn("C=0", r.stdout)
        self.assertIn("D=1", r.stdout)

    def test_umumiy_ollamaga_tegmaydi(self):
        with open(os.path.join(HERE, "run_B.sh"), encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("ollama_unload_all", src)
        self.assertNotIn("localhost:11434", src)
        self.assertIn('--host $OLLAMA', src)
        self.assertIn("RAG_MODELS=(gemma4:26b gemma4:e4b)", src)


if __name__ == "__main__":
    unittest.main()
