"""One response per generated sentence, one immutable conditioning-state tile per response."""
import json
from pathlib import Path
import tempfile
from threading import Event
from time import perf_counter

import numpy as np

from jepa_play import lm_mouth
from jepa_play.expression import LatentVisualRenderer
from jepa_play.expression_live import ExpressionStream


class Responses:
    """One FIFO across all cells and batches. Only close after the last text and decision."""

    def __init__(self, mode, width, out=None):
        if mode not in ("on", "off", "blocked"):
            raise ValueError(mode)
        self.mode = mode
        self.blocks = []
        self.release = Event()
        self.entered = Event()
        self.peak_pending = 0
        self.first = self.last = None
        self.stream = None
        replay = Path(tempfile.mkdtemp(prefix=f"lmouth_{mode}_", dir=out))
        self.index_path = replay / "index.jsonl"
        self.index_path.touch()
        self.index = str(self.index_path if out is None else self.index_path.relative_to(Path(out).absolute()))
        if mode != "off":
            renderer = LatentVisualRenderer(width)

            def deliver(tile):
                if mode == "blocked":
                    self.entered.set()
                    self.release.wait()
                block = self.blocks[tile.query_id]
                path = replay / "tiles" / str(tile.query_id) / f"{tile.segment_index}.npy"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, tile.rgb, allow_pickle=False)
                # Publish only complete files. All offsets share the scorer clock.
                ready = perf_counter() - self.start
                entry = dict(block, path=str(path.relative_to(replay)), digest=tile.digest,
                             tile_s=ready, latency_s=ready - block["text_s"])
                with self.index_path.open("a", encoding="utf-8") as sink:
                    sink.write(json.dumps(entry) + "\n")

            self.stream = ExpressionStream(renderer.render, keep_tiles=False, sink=deliver)
        self.start = perf_counter()

    def speak(self, pack, prompts, latents, cell, arm, rows, sources=None):
        texts = pack.speak(prompts, latents)
        for i, (text, row, latent) in enumerate(zip(texts, rows, latents, strict=True)):
            response = len(self.blocks)
            self.last = perf_counter() - self.start
            if self.first is None:
                self.first = self.last
            self.blocks.append({"response": response, "segment": 0, "cell": cell, "arm": arm,
                                "row": int(row), "source": None if sources is None else int(sources[i]),
                                "text": text, "text_s": self.last})
            if self.stream is not None:
                if lm_mouth.send_to_stream(self.stream, [latent], query_id=response) != 1:
                    raise RuntimeError("missing sentence snapshot")
                self.peak_pending = max(self.peak_pending, self.stream.pending_count)
        return texts

    def close(self):
        pending = self.stream.pending_count if self.stream else 0
        # Any scheduling wait here is after text production, never in the producer.
        start = perf_counter()
        if self.mode == "blocked" and self.blocks and not self.entered.wait(timeout=5):
            self.release.set()
            self.stream.close()
            raise RuntimeError("consumer never entered the stall")
        self.release.set()
        tiles = self.stream.close() if self.stream else []
        if self.mode == "off":
            # Keep baseline I/O out of text generation and decision timing.
            with self.index_path.open("w", encoding="utf-8") as sink:
                for block in self.blocks:
                    entry = dict(block, path=None, digest=None, tile_s=None, latency_s=None)
                    sink.write(json.dumps(entry) + "\n")
        drain = perf_counter() - start
        if self.stream:
            for block, tile in zip(self.blocks, tiles, strict=True):
                if (block["response"], block["segment"]) != (tile.query_id, tile.segment_index):
                    raise RuntimeError("reordered sentence tile")
                block["digest"] = tile.digest
        return {"renderer": self.mode, "blocks": self.blocks, "tiles": len(tiles),
                "index": self.index,
                "first_text_s": self.first, "final_text_s": self.last, "drain_s": drain,
                "blocks_per_s": len(self.blocks) / self.last if self.last else None,
                "peak_pending": self.peak_pending, "pending_before_drain": pending}
