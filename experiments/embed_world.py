"""Embed the world corpus of M4 with the teacher: questions, answers and pictures, chunked and resumable.

    XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv-teacher-gpu/bin/python -m experiments.embed_world \\
        --corpus .data/world/small --splits train,dev

Reads the corpus `experiments/build_world.py` wrote and adds to every <split>.npz:
    answer_vec  float32 [N, dim]  the teacher's embedding of the answer text
    input_vec   float32 [N, dim]  the teacher's picture embedding for input_kind 1, zeros otherwise
and writes beside the spec's arrays:
    _work/<split>.question_vec.npz  the teacher's embedding of the question text (not in the spec; for M2 and
                                    for reading the picture items, whose caption is the question)
    embed.json                     the teacher record, the device, items per second, package versions

Protocol (M4C): an `eval_*` split is refused unless `--allow-eval` is given, and only the lead's RO02 job gives
it, after the plan has passed its review. `--splits` names the splits to embed; without it, every split that is
not `eval_*` is embedded (train and dev), so a bare call never touches an eval split.

Answers are embedded once (answers.json is small). Questions and pictures go split by split in chunks of
`--chunk`; a chunk whose vectors are on disk under _work/ is not embedded again, so a killed run resumes.
A missing vector file, a wrong shape or a NaN stops the run; nothing is zeroed in place of a vector.
The teacher's own cache (.data/teacher) is used as well, so a repeated chunk costs nothing.
"""
import argparse
import importlib.metadata
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EVAL_PREFIX = "eval_"


def _chunks(n, size):
    return [(i, min(i + size, n)) for i in range(0, n, size)]


def _load_done(path):
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            return saved["vectors"]
    return None


def _keep(path, vectors, dim, what):
    if vectors.shape[1] != dim or not np.isfinite(vectors).all():
        raise RuntimeError(f"{what}: shape {vectors.shape} or not finite")
    np.savez(path, vectors=vectors.astype(np.float32))
    return vectors


def choose_splits(meta, splits=None, allow_eval=False):
    """The splits to embed, in meta order. Refuses an `eval_*` name without `allow_eval`."""
    names = list(meta["splits"])
    if splits:
        wanted = [s for one in splits for s in one.split(",") if s]  # "train,dev" or "train dev"
        unknown = [s for s in wanted if s not in names]
        if unknown:
            raise SystemExit(f"unknown splits {unknown}; the corpus has {names}")
        order = [s for s in names if s in wanted]
    else:
        order = [s for s in names if not s.startswith(EVAL_PREFIX)]
    refused = [s for s in order if s.startswith(EVAL_PREFIX) and not allow_eval]
    if refused:
        raise SystemExit(f"refusing to embed {refused}: an eval_* split is embedded only by the lead's RO02 job "
                         f"after the plan has passed its review (--allow-eval)")
    return order


def embed(corpus, batch_text=8, batch_image=4, chunk=512, teacher="embeddinggemma-2", splits=None, allow_eval=False):
    from jepa_play.teachers import embed_image, embed_text, make_record

    corpus = Path(corpus)
    meta = json.loads((corpus / "meta.json").read_text())
    if meta["teacher"] != teacher:
        raise RuntimeError(f"the corpus was made for {meta['teacher']}, not {teacher}")
    order = choose_splits(meta, splits, allow_eval)
    answers = json.loads((corpus / "answers.json").read_text())
    questions = json.loads((corpus / "questions.json").read_text())
    dim = meta["dim"]
    work = corpus / "_work"
    work.mkdir(exist_ok=True)
    import jax
    device = str(jax.devices()[0].device_kind)

    started = time.perf_counter()
    answer_path = work / "answers.npz"
    answer_vec = _load_done(answer_path)
    if answer_vec is None or answer_vec.shape != (len(answers), dim):
        answer_vec, _ = embed_text(teacher, answers, batch_size=batch_text)
        answer_vec = _keep(answer_path, answer_vec, dim, "answers")

    done_text, done_image, seconds_text, seconds_image = 0, 0, 0.0, 0.0
    for split in order:
        n = meta["splits"][split]
        texts = questions[split]
        if len(texts) != n:
            raise RuntimeError(f"{split}: meta says {n} items, questions.json has {len(texts)}")
        with np.load(corpus / f"{split}.npz", allow_pickle=False) as saved:
            arrays = {key: saved[key] for key in saved.files}
        if len(arrays["answer_id"]) != n:
            raise RuntimeError(f"{split}: meta says {n} items, the npz has {len(arrays['answer_id'])}")
        picture_rows = np.flatnonzero(arrays["input_kind"] == 1)

        parts = []
        for a, b in _chunks(n, chunk):
            path = work / f"{split}.text.{a}-{b}.npz"
            vectors = _load_done(path)
            if vectors is None:
                clock = time.perf_counter()
                vectors, _ = embed_text(teacher, texts[a:b], batch_size=batch_text)
                seconds_text += time.perf_counter() - clock
                done_text += b - a
                vectors = _keep(path, vectors, dim, f"{split} text {a}-{b}")
            parts.append(vectors)
        question_vec = np.concatenate(parts)
        np.savez(work / f"{split}.question_vec.npz", vectors=question_vec)

        input_vec = np.zeros((n, dim), np.float32)
        if len(picture_rows):
            # the picture items of the split: every one, or a share of train and dev beside text items
            with np.load(corpus / "pictures" / f"{split}.npz", allow_pickle=False) as saved:
                pictures, rows = saved["pictures"], saved["rows"]
            if len(pictures) != len(picture_rows) or not np.array_equal(rows, picture_rows):
                raise RuntimeError(f"{split}: pictures/{split}.npz does not match the input_kind 1 rows")
            parts = []
            for a, b in _chunks(len(pictures), chunk):
                path = work / f"{split}.image.{a}-{b}.npz"
                vectors = _load_done(path)
                if vectors is None:
                    clock = time.perf_counter()
                    vectors, _ = embed_image(teacher, [pictures[i] for i in range(a, b)], batch_size=batch_image)
                    seconds_image += time.perf_counter() - clock
                    done_image += b - a
                    vectors = _keep(path, vectors, dim, f"{split} image {a}-{b}")
                parts.append(vectors)
            input_vec[picture_rows] = np.concatenate(parts)
        arrays["answer_vec"] = answer_vec[arrays["answer_id"]]
        arrays["input_vec"] = input_vec
        np.savez(corpus / f"{split}.npz", **arrays)
        print(f"{split}: {n} items, {len(picture_rows)} pictures", flush=True)

    seconds = time.perf_counter() - started
    info = {
        "teacher": teacher, "device": device, "dim": dim, "batch_text": batch_text, "batch_image": batch_image,
        "chunk": chunk, "splits": order, "seconds_this_call": seconds, "texts_embedded_this_call": done_text,
        "pictures_embedded_this_call": done_image, "seconds_text": seconds_text, "seconds_image": seconds_image,
        "texts_per_second": done_text / seconds_text if seconds_text else None,
        "pictures_per_second": done_image / seconds_image if seconds_image else None,
        "records": {"text": make_record(teacher, "text"), "image": make_record(teacher, "image")},
        "made_with": {name: importlib.metadata.version(name) for name in ("jax", "numpy", "meristax", "equinox", "pillow")},
    }
    (corpus / "embed.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps({k: v for k, v in info.items() if k not in ("records", "made_with")}), flush=True)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", default=str(ROOT / ".data" / "world" / "small"))
    parser.add_argument("--batch-text", type=int, default=8)
    parser.add_argument("--batch-image", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--splits", nargs="*", default=None,
                        help="the splits to embed, e.g. --splits train,dev; default: every non-eval split")
    parser.add_argument("--allow-eval", action="store_true",
                        help="allow eval_* splits; only the lead's RO02 job gives this, after the review")
    a = parser.parse_args()
    embed(a.corpus, a.batch_text, a.batch_image, a.chunk, splits=a.splits, allow_eval=a.allow_eval)
