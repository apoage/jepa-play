"""T-SREF2 | G9 | build: parent-bound processes and header-only final validation."""
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import zipfile


def parent_bound_exec(parent, argv):
    """Set before exec, then close the fork/prctl race using the expected parent."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # Linux PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), "PR_SET_PDEATHSIG failed")
    if os.getppid() != parent:
        raise SystemExit(143)
    os.execvp(argv[0], argv)


def validate_final(filename, steps):
    """Read every NPY header, not multi-GB tensor payloads; not a CRC audit."""
    import numpy as np

    path = Path(filename)
    try:
        json.loads((path.parent / "config.json").read_text())
        meta = json.loads(path.with_suffix(".json").read_text())
        if type(meta["step"]) is not int or meta["step"] != steps:
            raise ValueError("sidecar step differs from final step")
        with zipfile.ZipFile(path) as archive:
            if not archive.infolist():
                raise ValueError("empty checkpoint archive")
            for entry in archive.infolist():
                if not entry.filename.endswith(".npy"):
                    raise ValueError("non-NPY checkpoint member")
                with archive.open(entry) as stream:
                    version = np.lib.format.read_magic(stream)
                    readers = {(1, 0): np.lib.format.read_array_header_1_0,
                               (2, 0): np.lib.format.read_array_header_2_0}
                    shape, _, dtype = readers[version](stream)
                    if dtype.hasobject:
                        raise ValueError("object checkpoint array")
                    size = dtype.itemsize
                    for dimension in shape:
                        size *= dimension
                    if entry.file_size != stream.tell() + size:
                        raise ValueError("truncated checkpoint array")
    except Exception as error:
        print(f"INVALID {path}: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


def monitor(index):
    print(f"RUN {time.strftime('%Y-%m-%dT%H:%M:%S%z')} gpu={index}", flush=True)
    while True:
        timestamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        try:
            result = subprocess.run(
                ["nvidia-smi", "-i", index, "--query-gpu=index,utilization.gpu,memory.used",
                 "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
            if result.returncode:
                raise RuntimeError(f"exit={result.returncode} {result.stderr.strip()}")
            if not result.stdout.strip():
                raise RuntimeError("empty sample")
            for line in result.stdout.splitlines():
                print(f"{timestamp}, {line}", flush=True)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            print(f"{timestamp}, NVIDIA_SMI_FAILED gpu={index}: {error}", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    if sys.argv[1] == "exec":
        parent_bound_exec(int(sys.argv[2]), sys.argv[3:])
    elif sys.argv[1] == "validate":
        raise SystemExit(validate_final(sys.argv[2], int(sys.argv[3])))
    elif sys.argv[1] == "monitor":
        monitor(sys.argv[2])
    else:
        raise SystemExit("unknown guard command")
