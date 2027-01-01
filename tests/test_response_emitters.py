"""MV1-2: planted state oracles, not a checkpoint replay or a speed claim."""
from contextlib import redirect_stdout
from io import StringIO
import json
import shutil
import subprocess
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from demos import register_v0, register_v0_live
from experiments import (ask_example, bundle_modes, compact_evidence, conflict_stream, dual_stream,
                         live_expression, lmouth_honesty as honesty, lmouth_pretrained as pretrained,
                         menu_demo, offline_bundle, reason_stream, train_lm_mouth as training)
from jepa_play import lm_mouth as mouth
from jepa_play import response
from jepa_play.expression import LatentVisualRenderer, tile_digest
from jepa_play.expression_live import ExpressionStream
from jepa_play.response import render_state, response_output
import test_ask_example as ask
import test_menu_demo as menu
import test_dual_stream as dual


def check(run, states, ids=None):
    expected = [tile_digest(LatentVisualRenderer(len(z)).render(z)) for z in states]
    transcripts = []
    for mode in ('off', 'on', 'blocked'):
        release, entered = Event(), Event()

        def gated(z):
            entered.set()
            assert release.wait(5), 'producer waited on renderer'
            return render_state(z)

        sink_index = []
        def sink(tile):
            sink_index.append((tile.query_id, tile.segment_index))
        stream = None if mode == 'off' else ExpressionStream(
            gated if mode == 'blocked' else render_state, sink=sink)
        blocks = []
        try:
            with response_output(stream, blocks.append):
                result = run(stream)
            transcripts.append((result, [(b.text, b.source, b.authorship) for b in blocks]))
            if ids is None:
                keys = [(b.response_id, b.segment_index) for b in blocks]
                assert keys == [(keys[0][0] - i, 0) for i in range(len(expected))]
            else:
                keys = ids
            if mode == 'blocked':
                assert entered.wait(1) and not stream.results()
        finally:
            release.set()
            tiles = stream.close() if stream else []
        if stream:
            assert [(t.query_id, t.segment_index) for t in tiles] == keys == sink_index
            assert [t.digest for t in tiles] == expected
    assert transcripts[0] == transcripts[1] == transcripts[2]
    return transcripts[0]


@pytest.fixture
def planted(monkeypatch):
    # Two distinct held-out rows: the only valid donor is the other row.
    pairs = dict(latents=np.array([[1, 0], [0, 1], [.9, .1], [.2, .8]], np.float32),
                 texts=np.array(['cat', 'dog', 'cat', 'dog']), prompts=np.array(['ask'] * 4),
                 sentences=np.array(['cat left', 'dog right', 'cat right', 'dog left']),
                 objects=np.array(['cat', 'dog']), sides=np.array(['left', 'right']),
                 object=np.array([0, 1, 0, 1]), side=np.array([0, 1, 1, 0]), level=np.full(4, 2),
                 group=np.array(['train'] * 2 + ['new_combination'] * 2))
    monkeypatch.setattr(mouth, 'ID_TO_WORD', mouth.ID_TO_WORD.copy())
    # Fixed cannot-tell wording, exercising greedy decode and all real pack calls.
    def logits(model, prompt, latent, answer):
        return np.tile(np.eye(7)[[4, 5, mouth.EOS]], (len(prompt), 1, 1))
    monkeypatch.setattr(mouth, '_answer_logits', logits)
    packs = {arm: honesty.LmMouthPack(mouth.Config(7, 2, soft_tokens=int(arm != 'prompt_only'),
                                                   prompt_length=2, sentence_length=5), None,
                                     {'cannot': 4, 'tell': 5, 'cat': 6, 'dog': 3}) for arm in training.ARMS}
    return pairs, packs


def test_cells_and_lazy_controls(planted, tmp_path):
    pairs, packs = planted
    train, own = np.split(pairs['latents'], 2)
    prompts = np.array([[6, 0], [3, 0]])
    mean, std = train.mean(0), train.std(0) + 1e-9
    rng = np.random.default_rng(4007)
    noise = [(mean + scale * std * rng.standard_normal((2, 2))).astype('f4') for scale in (.5, 1)]
    states = np.vstack([own, own, prompts, train, np.ones((2, 2)), own[::-1], own[::-1], prompts,
                        own[::-1], own[::-1], prompts,  # M1 both_differ diagnostic
                        np.zeros_like(own), [mean, mean], *noise])

    def run(_):
        result = honesty.run_cells(pairs, packs, 7, log=lambda _: None, out=tmp_path)
        # M1's separate scorer stream excludes lazy controls. Compare its
        # persistent keys, not per-run clocks or temporary directory names.
        scorer = result.pop('stream')
        index = (tmp_path / scorer['index']).read_text().splitlines()
        entries = [json.loads(line) for line in index]
        assert [(e['response'], e['segment']) for e in entries] == [
            (i, 0) for i in range(len(states) - 4)]
        return result, [e['text'] for e in entries]

    _, blocks = check(run, states)
    assert [b[0] for b in blocks] == ['cannot tell'] * 6 + ['cat left', 'dog right', 'cat left', 'cat left'] + ['cannot tell'] * 20


def test_training_evaluation(planted, monkeypatch):
    pairs, packs = planted
    train = dict(pairs, prompts=np.ones((4, 2), int), answers_in=np.ones((4, 3), int),
                 targets=np.tile([4, 5, mouth.EOS], (4, 1)))
    monkeypatch.setattr(training, '_token_losses', lambda *args: np.zeros_like(args[-1]))
    result, _ = check(lambda _: training.evaluate(None, packs['mouth'].config, train, [1, 0]), train['latents'][[1, 0]])
    assert result == (1., 1.)


def test_pretrained_samples(planted, monkeypatch):
    from experiments import qwen_decide, qwen_reader
    import jax.numpy as jnp
    pairs, _ = planted
    tokenizer = pretrained.MockTokenizer(pairs)
    config, raw = pretrained.toy_decoder(7)
    weights = {k: jnp.asarray(v, jnp.float32) for k, v in raw.items()}
    monkeypatch.setattr(qwen_reader, 'reader', lambda _: SimpleNamespace(config=config, keys=lambda: []))
    monkeypatch.setattr(qwen_decide, 'load_tokenizer', lambda _: tokenizer)
    monkeypatch.setattr(pretrained, 'load_pairs', lambda _: pairs)
    monkeypatch.setattr(pretrained, 'load_weights', lambda *args: weights)
    monkeypatch.setattr(pretrained, 'check_against_reference', lambda *args: 0.)

    def pack(arm, *args, **kwargs):
        projector = None if arm == 'prompt_only' else lambda z: jnp.tile(z, (1, 16))
        return pretrained.PretrainedPack(config, weights, tokenizer, projector,
                                         prompt_length=2, sentence_length=2, eos_id=63), None
    monkeypatch.setattr(pretrained, 'train_pack', pack)

    def run(_):
        with redirect_stdout(StringIO()) as out:
            pretrained.run('.', 'fixture', memcheck=True)
        return out.getvalue()
    states = [*pairs['latents'], *pack('prompt_only')[0].encode(pairs['texts'])]
    text, blocks = check(run, states)
    assert 'mouth says:' in text and 'prompt_only says:' in text and len(blocks) == 8


def test_register():
    states = np.eye(2)
    def run(stream):
        lines = []
        assert register_v0_live.emit(9, zip(['yes', 'No unique start.'], states), stream, lines.append) == 2
        return lines
    assert check(run, states, [(9, 0), (9, 1)])[0] == ['[9.0] yes', '[9.1] No unique start.']


def test_register_live_entrypoint(monkeypatch, capsys):
    original = register_v0.emit
    calls = []
    def observe(*args, **kwargs):
        calls.append(response.emit_response_segment(*args, **kwargs))
    monkeypatch.setattr(register_v0_live, 'emit_response_segment', observe)
    record = SimpleNamespace(query=7, segments=lambda: [('reply', np.ones(64))])
    monkeypatch.setattr('experiments.register_questions.load_replay', lambda *a, **kw: record)
    monkeypatch.setattr('sys.argv', ['live_expression', '--register', 'replay', 'a', 'b', 'c'])
    assert live_expression.main() == 0
    assert calls == [response.ResponseSegment(7, 0, 'reply', 'register', 'host')]
    assert '[7.0] reply' in capsys.readouterr().out
    assert register_v0.emit is original


@pytest.mark.parametrize('stage', ['single', 'goal', 'source', 'middle', 'answer'])
def test_omitted_conflict_stream(stage):
    system = dual._make_dummy_system()
    request_fn = conflict_stream.run_conflict_aware_request if stage == 'single' else dual_stream.run_dual_stream_request
    store = {(0, 'goalx'): 'p0', (1, 'p0'): 'goalx', (0, 'srcx'): 's0', (1, 's0'): 'srcx'}
    guards = {}
    if stage in ('middle', 'answer'):
        guards[stage + '_guard'] = lambda *_: {'allow': False}
    else:
        name = 'srcx' if stage == 'source' else 'goalx'
        store.update({(2, name): 'p1', (3, 'p1'): name})
    def run(_):
        ans, steps, *_, info = request_fn(system, 'srcx', 'goalx', query_id=3,
            base_lookup=lambda a, x: store.get((a, x)), inverse_map={0: 1, 1: 0, 2: 3, 3: 2},
            base_plans_by_goal={0: [(1, (0,), 1)], 1: [(1, (2,), 0)]},
            action_candidates={i: frozenset({i // 2}) for i in range(4)}, suffix_index={},
            basis=np.eye(3, dtype='f4'), n_actions=4, **guards)
        assert ans is None and len(steps) == 1 and steps[0].is_unknown
        assert info['goal_status'] == 'conflict' if stage == 'single' else info['conflict_stage'] == stage
        return steps
    check(run, [system.navigator.codes[2]], [(3, 0)])


@pytest.mark.parametrize('target', ['Paris', 'unknown'])
def test_omitted_live_stream(target):
    system = ask._make_fake_system()
    check(lambda _: live_expression.query_live(system, 'France', target, query_id=8),
          [system.navigator.codes[1 if target == 'Paris' else 3]], [(8, 0)])


def test_explicit_query_cannot_restart_or_collide_with_wrapper(monkeypatch):
    system = ask._make_fake_system()
    monkeypatch.setattr(live_expression, 'fit_system', lambda **kw: system)
    with ExpressionStream(render_state) as stream, response_output(stream):
        live_expression.query_live(system, 'France', 'Paris', query_id=0)
        with pytest.raises(ValueError, match='response 0: expected segment 1'):
            live_expression.query_live(system, 'France', 'Paris', query_id=0)
        live_expression.run_demo('France', 'Paris')
    assert [(t.query_id, t.segment_index) for t in stream.results()] == [(0, 0), (1, 0), (1, 1)]


def test_missing_second_read():
    system = ask._make_fake_system()
    system.local_familiar = ask._FakeFamiliar({(0, 'France'): 'Paris'})
    answer, steps = check(lambda _: live_expression.query_live(system, 'France', 'French', query_id=8),
                          system.navigator.codes[[1, 3]], [(8, 0), (8, 1)])[0]
    assert answer is None and steps[-1].is_unknown and 'missing' in steps[-1].text


@pytest.mark.parametrize('reason', reason_stream.ABSTENTION_TEXTS)
def test_reason_refusals(reason):
    state = np.array([3, 1, 4], dtype='f4')
    def run(stream):
        steps = []
        reason_stream.emit_decision(42, reason, [], reason_stream._BufferingStream(), state, stream, steps.append)
        assert len(steps) == 1 and steps[0].text == reason_stream.ABSTENTION_TEXTS[reason]
        return steps
    check(run, [state], [(42, 0)])


def test_unscoped_default_is_live_and_distinct(planted, monkeypatch):
    pairs, packs = planted
    system = ask._make_fake_system()
    with ExpressionStream(render_state) as stream:
        monkeypatch.setattr(response, '_default', stream)
        packs['mouth'].speak(np.array([[6, 0]]), pairs['latents'][:1])
        steps = [live_expression.query_live(system, 'France', 'Paris')[1][0] for _ in range(2)]
    tiles = stream.results()
    assert len({t.query_id for t in tiles}) == len(tiles) == 3
    assert [t.query_id for t in tiles[1:]] == [s.query_id for s in steps]
    assert [t.digest for t in tiles] == [tile_digest(LatentVisualRenderer(len(z)).render(z))
                                       for z in [pairs['latents'][0], *system.navigator.codes[[1, 1]]]]


@pytest.mark.parametrize('module', [live_expression, offline_bundle, compact_evidence, bundle_modes])
@pytest.mark.parametrize('target', ['Paris', 'unknown'])
def test_final_answer(module, target, monkeypatch, tmp_path):
    system = ask._make_fake_system()
    monkeypatch.setattr(live_expression, 'fit_system', lambda **kw: system)
    monkeypatch.setattr(offline_bundle, 'load_bundle', lambda _: SimpleNamespace(system=system, depth=2))
    monkeypatch.setattr(compact_evidence, 'load_evidence', lambda *_: {})
    monkeypatch.setattr(compact_evidence, 'CompiledEvidenceMemory', lambda *_: None)
    monkeypatch.setattr(compact_evidence.own_reads, 'make_opaque_env', lambda *_: None)
    monkeypatch.setattr(compact_evidence, 'make_state_adapters', lambda _: (None, None))
    facts = tmp_path / 'facts.json'
    facts.write_text('[]')
    def run(_):
        with redirect_stdout(StringIO()) as out:
            if module is offline_bundle:
                module.run_demo_from_bundle(tmp_path, 'France', target, None)
            elif module is compact_evidence:
                module.run_demo('France', target, tmp_path, facts_path=facts)
            elif module is bundle_modes:
                module.run_demo(tmp_path, 'France', target)
            else:
                module.run_demo('France', target)
        lines = out.getvalue().splitlines()
        assert len(lines) == 3 and lines[1] == ('answer=Paris' if target == 'Paris' else 'answer=None')
        return lines
    def twice(stream):
        first, second = run(stream), run(stream)
        assert first[0].startswith('[0:0]') and second[0].startswith('[1:0]')
        return first, second
    check(twice, [system.navigator.codes[1 if target == 'Paris' else 3]] * 4,
          [(0, 0), (0, 1), (1, 0), (1, 1)])


def test_repeated_retries_survive_session_rebinding():
    system = ask._make_fake_system()
    ids = []
    with ExpressionStream(render_state) as stream:
        for _ in range(2):
            with response_output(stream):
                result = ask_example.run_ask_example(
                    system, 'Albanian', 'Algiers', connected_ctx=ask._make_connected_ctx(),
                    input_fn=lambda _: 'Luanda', out=StringIO(), plain=True)
                ids.extend(result['seg_ids'])
    responses = [key for key, index in ids if index == 0]
    assert len(set(responses)) == len(responses) == 4
    assert ids == [(key, index) for key in responses for index in range(3)]
    assert ids == [(t.query_id, t.segment_index) for t in stream.results()]


@pytest.mark.parametrize('choice', ['1', '', 'bad', None])
def test_menu_exchange_and_result(monkeypatch, choice):
    def run(_):
        ctx = menu._make_fake_ctx(monkeypatch)
        ctx['missing_code'] = np.eye(4)[3]
        out = StringIO()
        def pick(prompt):
            assert 'Which example' in out.getvalue()
            out.write(prompt + '\n')
            if choice is None:
                raise EOFError
            return choice
        result = menu_demo.run_menu_demo(menu._make_fake_system(), 'Albania', 'Algerian',
                                         connected_ctx=ctx, input_fn=pick, out=out, plain=True)
        assert 'result:' in out.getvalue() and len(out.getvalue().splitlines()) == 5
        assert result['seg_ids'] == ids and result['seg_texts'] == out.getvalue().splitlines()[1:]
        return result, out.getvalue()
    retry = menu_demo.RETRY_STREAM_OFFSET
    states = [np.eye(4)[3]] * 4
    ids = [(0, i) for i in range(4)]
    if choice == '1':
        states[2:] = [np.zeros(4)] * 2
        ids[2:] = [(retry, 0), (retry, 1)]
    check(run, states, ids)


@pytest.mark.parametrize('choice', ['Luanda', '', None])
def test_ask_clarification_and_result(choice):
    system = ask._make_fake_system()
    def run(_):
        out = StringIO()
        def pick(prompt):
            assert 'source exists' in out.getvalue()
            out.write(prompt + '\n')
            if choice is None:
                raise EOFError
            return choice
        result = ask_example.run_ask_example(system, 'Albanian', 'Algiers', connected_ctx=ask._make_connected_ctx(),
                                              input_fn=pick, out=out, plain=True)
        assert 'result:' in out.getvalue() and len(out.getvalue().splitlines()) == len(ids) + 1
        assert result['seg_ids'] == ids and result['seg_texts'] == out.getvalue().splitlines()[1:]
        return result, out.getvalue()
    retry = ask_example.RETRY_STREAM_OFFSET
    ids = [(0, 0), (0, 1), (0, 2)] + ([(retry, i) for i in range(3)] if choice else [(0, 3), (0, 4)])
    check(run, system.navigator.codes[[3, 3, 3, 1, 2, 2] if choice else [3] * 5], ids)


@pytest.mark.skipif(not shutil.which('node'), reason='Node required for browser worker fixtures')
def test_browser_workers():
    subprocess.run(['node', 'tests/response_browser.cjs'], check=True, timeout=20)
