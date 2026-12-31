from tools import research_tree as t

SOURCE = (t.ROOT / "research-tree.md").read_text()
HEADER = "| ID | Question | State | Prerequisites | Evidence | Main limit |\n|---|---|---|---|---|---|"


def branch(letter, states):
    rows = "".join(f"| {letter}{i} | Does it? | {state} | — | [Spine](ideas/00-spine.md) | Limit. |\n"
                   for i, state in enumerate(states))
    return f"## {letter} Title\n\n{HEADER}\n{rows}"


def test_committed_tree_parses_and_builds():
    branches, nodes = t.parse(SOURCE)
    assert list(branches) == list(t.BRANCHES)
    open_nodes = [key for key, row in nodes.items() if row[1] == "open"]
    html = t.build(SOURCE)
    assert f"{len(open_nodes)} open questions guide" in html
    for key in open_nodes:
        assert f'<article id="{key}" class="open"' in html
    assert "ideas/00-spine.md" in html


def test_every_branch_is_required_in_order():
    start, end = SOURCE.index("## G Spine"), SOURCE.index("## What counts as a change")
    try:
        t.parse(SOURCE[:start] + SOURCE[end:])
    except ValueError as error:
        assert "expected 7 branches" in str(error)
    else:
        raise AssertionError("a tree without branch G parsed")


def test_the_lead_sentence_follows_the_open_count():
    one = "\n".join([branch("A", ["open", "works"])] + [branch(b, []) for b in "BCDEFG"])
    assert "One open question guides" in t.build(one)
    two = "\n".join([branch("A", ["open", "open"])] + [branch(b, []) for b in "BCDEFG"])
    assert "2 open questions guide" in t.build(two)
