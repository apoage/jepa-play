"""Register-v0 revise/replay CLI with the shared live response adapter."""

from importlib.util import module_from_spec
import sys

from demos import register_v0
from jepa_play.expression_live import ExpressionStream
from jepa_play.response import emit_response_segment


def emit(query, segments, stream, write):
    count = 0
    for index, (text, latent) in enumerate(segments):
        emit_response_segment(stream, response_id=int(query), segment_index=index, text=text,
                              latent=latent, source='register', authorship='host',
                              deliver=lambda seg: write(f"[{query}.{seg.segment_index}] {seg.text}"))
        count += 1
    return count


def main(argv=None):
    # The sealed CLI looks up emit globally. Give it a private namespace so
    # ordinary imports keep the historical emitter, even during live output.
    spec = register_v0.__spec__
    demo = module_from_spec(spec)
    spec.loader.exec_module(demo)
    demo.emit = emit
    demo.ExpressionStream = ExpressionStream
    original = sys.argv
    try:
        if argv is not None:
            sys.argv = [original[0] + ' --register', *argv]
        demo.main()
    finally:
        sys.argv = original
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
