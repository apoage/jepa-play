"""D1P | D3 | build | Does a reply state exactly one complete trajectory?

Parse generated text, not the host prefix. No search for the reference inside
an answer. Only a labelled, identical full recap can corroborate a sequence.
"""
import re

SEED = 877002
STOP = 'Stop at the first box with no outgoing card; do not describe other chains.'


def result(kind, parsed, reason=None):
    return dict(verdict=kind == 'exact', kind=kind, parsed=parsed,
                reasons=[] if kind == 'exact' else [reason or kind])


def chain_path(reply, start):
    # Keep unknown names: an invented step is not ignorable prose. Collapse
    # only a shared endpoint of explicit edges, not repeated list elements.
    text = re.sub(r'^(?:answer|the chain is|the path is):\s*', '', reply.lower().strip().removesuffix('.'))
    text = re.sub(r'(?m)^[ \t]*(?:- |\d+\. )(?=[a-z])', '', text)
    text = re.sub(r',?\s*\b(?:which )?leads to\b|->|→', ' → ', text)
    text = re.sub(r',?\s+then\s+', ' ', text)
    if text.lstrip().startswith('→'):
        text = start + ' ' + text
    tokens = text.replace(',', ' ').split()
    boxes = []
    for i, token in enumerate(tokens):
        if token == '→':
            if i + 1 == len(tokens) or tokens[i + 1] == '→':
                raise ValueError('incomplete edge')
            continue
        if not re.fullmatch('[a-z]+', token):
            raise ValueError('unknown chain syntax')
        if i >= 3 and tokens[i-2] == '→' and tokens[i-1] == token and tokens[i+1:i+2] == ['→']:
            continue
        boxes.append(token)
    return boxes[1:] if boxes[:1] == [start] else boxes


NUMBER = r'[0-9]{1,6}'
LIST = re.compile(rf'{NUMBER}(?:(?:\s*,\s*|\s+){NUMBER})*')
LOOKUP = re.compile(rf'([a-z])\s*=\s*({NUMBER})')
HEADER = re.compile(r'(running totals?(?: after each letter)?|now add them one at a time|now compute the running totals'
                    r'|now, add the letters one at a time|final running totals'
                    r'|so,? the running totals are|(?:final )?answer|result):\s*(.*)')
ZERO_ADD = re.compile(r'(?:after [a-z]+:\s*)?0\s*\+')
CRITERION = '16/17 historical lookup-then-total shapes; index 20 extra (unlabelled repeated final total)'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def arithmetic(line, totals, word, values):
    """One next step. Every expression must describe the same ordered addition."""
    i = len(totals)
    check(i < len(word), 'extra arithmetic')
    letter = word[i]
    line = re.sub(r'^- (?=[a-z])', '', line)
    ordinal = re.fullmatch(r'(first|second|third|fourth|fifth) letter:\s*([a-z]\s*=\s*\d+)\s*(?:→|->)\s*running total\s*=\s*(.+)', line)
    if ordinal:
        check(ordinal[1] == ('first', 'second', 'third', 'fourth', 'fifth')[i], 'wrong ordinal')
        line = ordinal[2] + ' → ' + ordinal[3]
    first = re.fullmatch(r'first letter:\s*([a-z])\s*=\s*([0-9]+)', line)
    if first:
        check(not i and first[1] == letter and int(first[2]) == values[letter], 'wrong first letter')
        line = first[2]
    step = re.fullmatch(r'([a-z](?:\s*\+\s*[a-z])*):\s*(.+)', line)
    if step:
        check(re.sub(r'[\s+]', '', step[1]) == word[:i+1], 'wrong cumulative label')
        line = step[2]
    parts = re.split(r'\s*(?:→|->)\s*', line)
    if len(parts) == 2:
        lookup = LOOKUP.fullmatch(parts[0])
        check(lookup and lookup[1] == letter and int(lookup[2]) == values[letter], 'wrong inline lookup')
        line = parts[1]
    note = re.fullmatch(r'(.+?)\s*\((?:after )?([a-z]+)\)', line)
    if note:
        check(note[2] in (letter, word[:i+1]), 'wrong step label')
        line = note[1]
    after = re.fullmatch(r'after ([a-z]+):\s*(.+)', line)
    if after:
        check(after[1] in (letter, word[:i+1]), 'wrong after label')
        line = after[2]
    annotation = re.fullmatch(r'(.+?)\s*\(([^()]+)\)', line)
    if annotation:
        line = annotation[2] + '=' + annotation[1]
    *expressions, value = re.split(r'\s*=\s*', line)
    check(re.fullmatch(NUMBER, value), 'expected a total')
    for expr in expressions:
        operands = re.split(r'\s*\+\s*', expr)
        if not i:
            check(operands in (['0', letter], ['0', str(values[letter])]) and int(value) == values[letter],
                  'wrong zero addition')
            continue
        check(i and len(operands) in (2, i+1), 'operand count')
        if len(operands) == 2 and operands[0] == str(totals[-1]):
            check(operands[1] in (letter, str(values[letter])), 'wrong increment')
        else:
            check(len(operands) == i+1 and all(x in (c, str(values[c])) for x, c in zip(operands, word)),
                  'wrong cumulative operands')
        check(int(value) == totals[-1] + values[letter], 'inconsistent addition')
    return int(value)


class ExtraRecap(ValueError):
    """A repeated section is extra even if the second copy disagrees."""


def sum_totals(reply, word, values):
    """Read a bare list or arithmetic, optionally after ordered lookup lines.

    The first number continues the host's 'x = '. With subsequent lookups
    it belongs to the preamble. A list restarts at step one; an addition
    needs the first lookup as its left running total. Never infer a missing
    total from the table, nor use the gold to choose between parses.
    """
    lines = [line.strip().lower() for line in reply.splitlines() if line.strip()]
    if not lines:
        return []
    lookups = []
    if re.fullmatch(NUMBER, lines[0]) and len(lines) > 1 and LOOKUP.fullmatch(lines[1]):
        lookups.append(int(lines.pop(0)))
        check(lookups[0] == values[word[0]], 'wrong first lookup')
    while lines and (match := LOOKUP.fullmatch(lines[0])):
        c, n = match.groups()
        check(len(lookups) < len(word) and c == word[len(lookups)] and int(n) == values[c], 'wrong lookup')
        lookups.append(int(n))
        lines.pop(0)
    if not lines:
        return []
    totals = []
    pending = False
    seen = set()
    for index, line in enumerate(lines):
        header = HEADER.fullmatch(line)
        labelled = pending or bool(header)
        if header:
            check(not pending, 'empty section')
            # A running-totals summary can precede one final answer.
            answer = header[1] in ('answer', 'final answer', 'result')
            if answer or totals:
                section = 'answer' if answer else 'summary'
                if section in seen:
                    raise ExtraRecap(totals)
                seen.add(section)
            line = header[2]
        pending = not line
        if pending:
            continue
        if line.startswith('**') and line.endswith('**'):
            line = line[2:-2]
        if labelled and totals:
            check(LIST.fullmatch(line) and len(totals) == len(word) and
                  list(map(int, re.findall(NUMBER, line))) == totals, 'competing summary')
            continue
        if line == 'start with 0':
            check(not totals and index + 1 < len(lines) and ZERO_ADD.match(lines[index + 1]), 'invalid zero start')
            continue
        first = re.fullmatch(r'first letter:\s*([0-9]+)', line)
        if first:
            check(not totals and int(first[1]) == values[word[0]] and index + 1 < len(lines) and
                  re.fullmatch(rf'after {word[0]}:\s*{first[1]}', lines[index + 1]), 'wrong first lookup')
            continue
        if not totals and lookups and not ZERO_ADD.match(line) and ('+' in line or len(lookups) == 1 and not labelled):
            totals.append(lookups[0])
        if LIST.fullmatch(line):
            totals.extend(map(int, re.findall(NUMBER, line)))
        else:
            totals.append(arithmetic(line, totals, word, values))
    check(not pending, 'empty section')
    return totals


def grade(reply, job, stop='eos'):
    if stop == 'cap':
        return result('cap', [])
    if stop != 'eos':
        return result('wrong', [], 'unknown stop')
    try:
        if job.domain == 'chains':
            parsed = chain_path(reply, job.prefix)
            expected = list(job.expected)
        else:
            word = re.search(r'value of the word "([a-z]+)"', job.prompt)[1]
            values = {k: int(v) for k, v in re.findall(r'^([a-z])=(\d+)$', job.prompt, re.M)}
            parsed = sum_totals(reply, word, values)
            expected = list(map(int, job.expected))
    except ExtraRecap as exc:
        return result('extra', exc.args[0], 'repeated recap')
    except ValueError as exc:
        return result('wrong', [], str(exc))
    if parsed == expected:
        return result('exact', parsed)
    if len(parsed) < len(expected):
        return result('missing', parsed)
    if parsed[:len(expected)] != expected:
        return result('wrong', parsed)
    if job.domain == 'sums':
        return result('extra', parsed)
    table = dict(re.findall(r'^- (\w+) leads to (\w+)$', job.prompt, re.M))
    linked = all(table.get(a) == b for a, b in zip(parsed[len(expected)-1:], parsed[len(expected):]))
    return result('linked_overshoot' if linked else 'unlinked_overshoot', parsed)
