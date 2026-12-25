"""One independent name per Glimmer forward pass. No generation or scoring.

Stage this script, run.sh and names.json (sorted keys of pieces.json).
Launch run.sh GPU_UUID names under orch-ro02. Keep exports out of Git.
"""
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler, Request

import numpy as np


def embed(client, url, name, mode="names"):
    text = "Name: " + name + "\n" if mode == "names" else name
    body = json.dumps(dict(input=text, model="glimmer", encoding_format="float")).encode()
    req = Request(url + "/v1/embeddings", body, {"Content-Type": "application/json"})
    with client.open(req, timeout=90) as response:
        result = json.load(response)["data"]
    if len(result) != 1:
        raise ValueError("expected one pooled row")
    vector = np.asarray(result[0]["embedding"], dtype=np.float32)
    if vector.ndim != 1 or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-8:
        raise ValueError("bad embedding")
    return vector


def main(model, mode="names"):
    if mode not in ("names", "pairs"):
        raise ValueError(mode)
    names = json.loads(Path(mode+".json").read_text())
    if names != sorted(set(names)):
        raise ValueError("expected sorted unique inputs")
    if mode == "names" and (len(names) != 371 or not all(n.isalpha() for n in names)):
        raise ValueError("expected exactly 371 unique single names")
    if mode == "pairs" and (len(names) != 516 or not all(n.endswith("\nAnswer:") for n in names)):
        raise ValueError("expected 516 unanswered prompts")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    client = build_opener(ProxyHandler({}))
    with open("out/server.log", "w") as log:
        proc = subprocess.Popen(["build/bin/llama-server", "-m", model, "-ngl", "999", "-fa", "on",
                                 "-c", "2048", "-np", "1", "--host", "127.0.0.1", "--port", str(port),
                                 "--embedding", "--pooling", "last", "--alias", "glimmer"],
                                stdout=log, stderr=log)
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError("local server exited before ready")
                try:
                    with client.open(url+"/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("local server startup")
            rows = np.stack([embed(client, url, name, mode) for name in names])
            repeat = embed(client, url, names[0], mode)
            similarity = np.dot(rows[0], repeat) / (np.linalg.norm(rows[0])*np.linalg.norm(repeat))
            if similarity < .999 or len(np.unique(rows, axis=0)) != len(names):
                raise ValueError("unstable or duplicate rows")
            np.savez("out/"+mode+".npz", names=names, vectors=rows)
            print(mode, rows.shape, "first row replay cosine", similarity)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=45)


if __name__ == "__main__":
    main(*sys.argv[1:])
