"""Build the offline research tree from the six-column tables in research-tree.md."""
from html import escape
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
STATES = ("open", "works", "unclear", "dead", "locked")
BRANCHES = "ABCDEFG"


def parse(source):
    branches, nodes = {}, {}
    branch = None
    for line in source.splitlines():
        if line.startswith("## "):
            section = re.fullmatch(r"## ([" + BRANCHES[0] + "-" + BRANCHES[-1] + r"]) (.+)", line)
            branch = section[1] if section else None
            if section:
                if branch in branches:
                    raise ValueError(f"duplicate branch {branch}")
                branches[branch] = section[2]
        if not line.startswith("| ") or line.startswith("| ID "):
            continue
        key, question, state, needs, link, limit = (s.strip() for s in line.strip("|").split("|"))
        if (key in nodes or not branch or not re.fullmatch(branch + r"\d+[a-z]?", key)
                or state not in STATES or not question.endswith("?") or not limit):
            raise ValueError(line)
        evidence = re.fullmatch(r"\[([^]]+)\]\(([\w./#-]+)\)", link)
        if not evidence or ".." in evidence[2] or evidence[2].startswith("/"):
            raise ValueError(link)
        if not (ROOT / evidence[2].split("#")[0]).is_file():
            raise ValueError(f"missing evidence for {key}")
        nodes[key] = (question, state, [] if needs == "—" else needs.split(", "),
                      evidence[1], evidence[2], limit)
    if list(branches) != list(BRANCHES):
        raise ValueError(f"expected {len(BRANCHES)} branches in owner order")
    seen = set()

    def visit(key, path):
        if key in seen:
            return
        if key not in nodes or key in path:
            raise ValueError(f"missing or circular prerequisite {key}")
        _, state, needs, *_ = nodes[key]
        for prior in needs:
            visit(prior, path | {key})
        if (state == "locked") != any(nodes[n][1] != "works" for n in needs):
            raise ValueError(f"check prerequisite states for {key}")
        seen.add(key)

    for key in nodes:
        visit(key, set())
    return branches, nodes


def build(source):
    branches, nodes = parse(source)
    goalposts = [key for key, row in nodes.items() if row[1] == "open"]
    nav, sections, calls = [], [], []
    for key in goalposts:
        calls.append(f'<a href="#{key}"><strong>{key} ↗</strong>{escape(nodes[key][0])}</a>')
    for branch, title in branches.items():
        cards = []
        nav.append(f'<a href="#{branch}"><b>{branch}</b>{escape(title)}</a>')
        for key, (question, state, needs, label, href, limit) in nodes.items():
            if key[0] != branch:
                continue
            links = ", ".join(f'<a href="#{p}">{p}</a>' for p in needs) or "None"
            cards.append(f"""<article id="{key}" class="{state}" data-state="{state}">
<div class="row"><strong>{key}</strong><span>{state}</span></div>
<h3>{escape(question)}</h3><p>{escape(limit)}</p>
<footer><div>Requires {links}</div><a href="{escape(href)}">{escape(label)} ↗</a></footer>
</article>""")
        sections.append(f'<section id="{branch}"><h2><b>{branch}</b>{escape(title)}</h2>'
                        f'<div class="grid">{"".join(cards)}</div></section>')
    filters = "".join(f'<button type="button" aria-pressed="false" data-filter="{s}">{s}</button>'
                      for s in STATES)
    count = len(goalposts)
    lead = "One open question guides" if count == 1 else f"{count} open questions guide"
    return (PAGE.replace("@@nav@@", "".join(nav)).replace("@@cards@@", "\n".join(sections))
            .replace("@@calls@@", "".join(calls)).replace("@@filters@@", filters)
            .replace("@@lead@@", lead).replace("@@count@@", str(len(nodes))))


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Knot · Research tree</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172e32;--muted:#506568;--line:#d3dcd9;--a:#066b60;--paper:#f6f7f3}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
a{color:var(--a);text-underline-offset:3px}
a:hover{text-decoration-thickness:2px}
:focus-visible{outline:3px solid #c06f04;outline-offset:3px}
header{background:#102e32;color:#fff;padding:1.55rem 0 2.2rem}
.wrap{width:min(1210px,92%);margin:auto}
.top,.row,footer,.filters{display:flex;align-items:center;justify-content:space-between;gap:.7rem;flex-wrap:wrap}
.top{font-size:.84rem;letter-spacing:.1em}
.top a{color:#c6e4da;letter-spacing:0}
.logo{display:inline-flex;align-items:center;gap:.65rem}
h1{font-size:clamp(2.3rem,5vw,4.2rem);line-height:1.1;letter-spacing:-.05em;margin:1.7rem 0 .6rem}
header p{max-width:67ch;color:#cee0de;margin:0 0 1.5rem}
.calls,.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem}
.calls a{padding:.8rem 1rem 1rem;border:1px solid #487071;border-radius:10px;color:white;text-decoration:none;background:#193e41}
.calls a:hover{background:#275253}
.calls strong{display:block;color:#9be2c8;margin-bottom:.3rem}
.layout{display:grid;grid-template-columns:210px minmax(0,1fr);gap:2.2rem;padding:2rem 0}
nav{position:sticky;top:1rem;align-self:start;display:grid;gap:.35rem}
nav a{text-decoration:none;display:flex;gap:.55rem;align-items:center;padding:.5rem 0;font-weight:600;font-size:.92rem}
nav a:hover{text-decoration:underline}
b{background:#dfebe5;color:#165548;display:inline-grid;place-items:center;min-width:1.8rem;height:1.8rem;border-radius:7px;font:600 .94rem ui-monospace,monospace}
nav p,.note{font-size:.86rem;color:var(--muted)}
.filters{justify-content:flex-start;gap:.4rem}
button{color:var(--ink);border:1px solid #c8d6d1;border-radius:24px;padding:.42rem .85rem;font:600 .85rem system-ui;cursor:pointer;background:white;text-transform:capitalize}
button[aria-pressed=true]{background:var(--ink);color:white;border-color:var(--ink)}
output{margin-left:auto;font-size:.9rem;color:var(--muted)}
section{scroll-margin:1rem}
h2{display:flex;align-items:center;gap:.75rem;font-size:1.45rem;letter-spacing:-.025em;margin:2.1rem 0 .75rem}
.grid{grid-template-columns:repeat(2,minmax(0,1fr))}
article{--tone:#126354;display:flex;flex-direction:column;background:#fff;border:1px solid var(--line);border-radius:11px;padding:1.1rem 1.2rem;scroll-margin:1rem}
article:target{outline:3px solid #258c7e;outline-offset:3px}
.row{color:var(--tone);font:.9rem ui-monospace,monospace}
.row span{text-transform:uppercase;letter-spacing:.06em;font-weight:700;font-size:.73rem}
.row span:before{content:'●';margin-right:.4rem}
.open{--tone:#145fb0;border-color:#94bce0}
.dead{--tone:#a43b29}
.unclear{--tone:#925507}
.locked,.locked a,.locked p{color:#606967}
.locked{--tone:#606967;background:#e6e9e7;border:1px dashed #b6bfbb}
h3{font-size:1.12rem;line-height:1.34;letter-spacing:-.016em;margin:.75rem 0 .45rem}
article p{font-size:.94rem;color:var(--muted);margin:0 0 1.1rem}
footer{margin-top:auto;border-top:1px solid var(--line);padding-top:.75rem;font-size:.82rem}
footer a{font-weight:600;overflow-wrap:anywhere}
[hidden]{display:none!important}
@media(max-width:980px){.layout{grid-template-columns:1fr;gap:1rem}nav{position:static;display:flex;flex-wrap:wrap;column-gap:1rem}nav p{display:none}}
@media(max-width:690px){.calls,.grid{grid-template-columns:1fr}nav a{font-size:.84rem}output{width:100%}article{padding:1rem}}
@media print{.filters,nav{display:none}.layout{display:block}article{break-inside:avoid}header,.calls a{background:white;color:black}}
</style></head>
<body><header><div class="wrap">
<div class="top"><strong class="logo"><svg width="35" height="24" viewBox="0 0 35 24" fill="none" stroke="#9be2c8" stroke-width="2.8" aria-hidden="true"><path d="M17 12C3-12-5 25 10 20L25 4C40-1 32 36 17 12Z"/></svg>KNOT</strong>
<a href="research-tree.md">Read the source tree ↗</a></div>
<h1>Research tree</h1>
<p>@@lead@@ the next work. Each stays in place until its node closes after outside review. Only the owner adds branches. Branch G holds the spine.</p>
<div class="calls">@@calls@@</div></div></header>
<div class="wrap layout">
<nav aria-label="Branches">@@nav@@
<p>Each result applies to its stated test. Different nodes can use different models.</p>
<a href="ideas/00-spine.md">Read the spine ↗</a>
<a href="notes/results/rounds-196-217.md">Read the results ↗</a>
<a href="demos/register-v0.html">Try Register-v0 ↗</a></nav>
<main><div class="filters" aria-label="Filter by state"><button type="button" aria-pressed="true" data-filter="all">All</button>@@filters@@<output aria-live="polite">@@count@@ questions</output></div>
<p class="note">Works means demonstrated in scope. Dead retires a tested claim. Unclear leaves a comparison unresolved. Grey questions await prerequisites.</p>
@@cards@@</main></div>
<script>
const buttons = [...document.querySelectorAll('button[data-filter]')];
const cards = [...document.querySelectorAll('article')];
function show(state) {
  for (const b of buttons) b.setAttribute('aria-pressed', b.dataset.filter === state);
  for (const card of cards) card.hidden = state !== 'all' && card.dataset.state !== state;
  for (const section of document.querySelectorAll('section'))
    section.hidden = !section.querySelector('article:not([hidden])');
  const count = cards.filter(c => !c.hidden).length;
  document.querySelector('output').value = count + (count === 1 ? ' question' : ' questions');
}
for (const b of buttons) b.addEventListener('click', () => show(b.dataset.filter));
for (const a of document.querySelectorAll('a[href^="#"]'))
  a.addEventListener('click', () => show('all'));
window.addEventListener('hashchange', () => {
  const target = document.getElementById(location.hash.slice(1));
  if (target && target.closest('[hidden]')) { show('all'); target.scrollIntoView(); }
});
</script></body></html>
"""


if __name__ == "__main__":
    (ROOT / "research-tree.html").write_text(build((ROOT / "research-tree.md").read_text()))
