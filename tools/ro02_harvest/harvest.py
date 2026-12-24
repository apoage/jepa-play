"""One-time Glimmer generation. No candidate list. Loopback only."""
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler, Request

PREFIX = """Complete this table in English. Use the usual short capital name and nationality adjective.
Country | Capital | Nationality adjective
Spain | Madrid | Spanish
Finland | Helsinki | Finnish
Japan | Tokyo | Japanese
"""
SETTINGS = dict(temperature=0, seed=14, n_predict=32, stop=["\n"], cache_prompt=True)


def main(model):
    countries = json.loads(Path("countries.json").read_text())
    assert len(set(countries)) == len(countries) and not set(countries) & {"Spain", "Japan", "Finland"}
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    client = build_opener(ProxyHandler({}))
    with open("out/server.log", "w") as log:
        proc = subprocess.Popen(["build/bin/llama-server", "-m", model, "-ngl", "999", "-fa", "on",
                                 "-c", "2048", "-np", "1", "--host", "127.0.0.1", "--port", str(port)],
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
            with open("out/facts.jsonl", "w") as out:
                for country in countries:
                    body = json.dumps(dict(SETTINGS, prompt=PREFIX+country+" |")).encode()
                    req = Request(url+"/completion", body, {"Content-Type": "application/json"})
                    with client.open(req, timeout=90) as response:
                        row = json.load(response)
                    print(json.dumps(dict(country=country, completion=row["content"],
                                          tokens=row.get("tokens_predicted"))), file=out, flush=True)
            print("saved", len(countries), "completions")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=45)


if __name__ == "__main__":
    main(sys.argv[1])
