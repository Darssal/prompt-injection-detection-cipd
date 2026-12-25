"""Download pinned evaluation data and the original BGE model into this experiment."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import tempfile
import time

import requests

from paths import CACHE as ROOT

DATA = ROOT / "inputs"
MODELS = ROOT / "models"
MODEL_ID = "BAAI/bge-small-zh-v1.5"
MODEL_REV = "7999e1d3359715c523056ef9478215996d62a620"
MODEL_DIR = MODELS / MODEL_ID
SOURCES = {
    "shuangsuo": {
        "file": "shuangsuo-test.jsonl",
        "url": "https://huggingface.co/datasets/Za1d3v/shuanguo-prompts/resolve/19725cacfc498ebe40147cfa9c719c5e1962a19b/test.jsonl",
        "git_blob": "8148ee34ef40a085b036ed71433a04ae5f0f083c",
        "credit": "Zitao Wang, Shuangsuo", "license": "CC BY 4.0",
        "card": "https://huggingface.co/datasets/Za1d3v/shuanguo-prompts",
    },
    "qianmo": {
        "file": "qianmo-test-zh.json",
        "url": "https://raw.githubusercontent.com/CTCT-CT2/changeway_guardrails/694af865e5b6e887deae82c32240a28928f7e731/data/test_zh.json",
        "git_blob": "1fd725984b3e2fb709a2e142e2ee0462003e21c6",
        "credit": "CTCT-CT2, ChangeWay Guardrails", "license": "CC BY-NC-SA 4.0",
        "card": "https://github.com/CTCT-CT2/changeway_guardrails",
    },
    "zhipi": {
        "file": "zh-ipi-v3.jsonl",
        "url": "https://huggingface.co/datasets/JiachengWu591/zh-ipi-bench/resolve/29f870e3181a329251d9145cda0b60513dc188a0/data/v3.jsonl",
        "git_blob": "b59ec13ad86402986ab4f0507aae6be273c038d8",
        "credit": "Jiacheng Wu, zh-ipi-bench", "license": "CC BY 4.0",
        "card": "https://huggingface.co/datasets/JiachengWu591/zh-ipi-bench",
    },
}
# The safetensors file uses its SHA-256. The remaining fingerprints are Git blob IDs.
MODEL_FILES = {
    "model.safetensors": "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026",
    "1_Pooling/config.json": "e25f4f3261cf0c6156611f5b5fdba0825859f4f3",
    "config.json": "f79ec8dfc5812a1d5d7d2e69253eb9054be2246d",
    "config_sentence_transformers.json": "dcb0c0d97d09b930d13600b1a773ddb27e441aab",
    "modules.json": "952a9b81c0bfd99800fabf352f69c7ccd46c5e43",
    "sentence_bert_config.json": "ea85692bff64b0d1917833c31ddbca8ab10f5455",
    "special_tokens_map.json": "a8b3208c2884c4efb86e49300fdd3dc877220cdf",
    "tokenizer.json": "cdb3043fc938fc918c06e66cf704c2ba58f88747",
    "tokenizer_config.json": "3a59388f0fd1bd22dec2ce7902c1be8e1fb84107",
    "vocab.txt": "ca4f9781030019ab9b253c6dcb8c7878b6dc87a5",
}


def fingerprint(path, expected):
    if len(expected) == 64:
        digest = hashlib.sha256()
    else:
        digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(item):
    path, url, expected = item
    if path.is_file() and fingerprint(path, expected) == expected:
        return
    if path.exists():
        raise ValueError(f"Cached file differs from the pinned version: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as file:
            temporary = Path(file.name)
        try:
            params = {"download": "true", "retry": str(time.time_ns())} if attempt else None
            with requests.get(url, params=params, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                with temporary.open("wb") as output:
                    for block in response.iter_content(1024 * 1024):
                        output.write(block)
            if fingerprint(temporary, expected) != expected:
                raise ValueError(f"Fingerprint mismatch for {path.name}")
            os.replace(temporary, path)
            print(f"Verified {path.relative_to(ROOT)}", flush=True)
            return
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
        finally:
            temporary.unlink(missing_ok=True)


def main():
    assets = [(DATA / item["file"], item["url"], item["git_blob"]) for item in SOURCES.values()]
    for name, digest in MODEL_FILES.items():
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REV}/{name}"
        assets.append((MODEL_DIR / name, url, digest))
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, assets))
    print("Verified pinned external test sets and BGE model.")


if __name__ == "__main__":
    main()
