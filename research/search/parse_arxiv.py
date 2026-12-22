import sys, json, time, urllib.request, urllib.parse, xml.etree.ElementTree as ET
ns = {'a': 'http://www.w3.org/2005/Atom', 'x': 'http://arxiv.org/schemas/atom'}
def get(url):
    for i in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'hermes-jepa-survey/0.1'}), timeout=60) as r:
                return r.read()
        except Exception as e:
            err = e; time.sleep(4)
    print("ERR", url, err, file=sys.stderr); return None
def parse(x):
    out = []
    if not x: return out
    root = ET.fromstring(x)
    for e in root.findall('a:entry', ns):
        g = lambda p: (e.find(p, ns).text.strip().replace('\n', ' ') if e.find(p, ns) is not None and e.find(p, ns).text else '')
        out.append({
            'id': g('a:id').split('/abs/')[-1], 'title': g('a:title'), 'published': g('a:published')[:10],
            'authors': [a.find('a:name', ns).text for a in e.findall('a:author', ns)],
            'abstract': g('a:summary'), 'primary': (e.find('x:primary_category', ns).get('term') if e.find('x:primary_category', ns) is not None else ''),
            'comment': g('x:comment'), 'doi': g('x:doi'), 'journal': g('x:journal_ref'),
        })
    return out
mode, arg, outfile = sys.argv[1], sys.argv[2], sys.argv[3]
if mode == 'ids':
    data = parse(get('https://export.arxiv.org/api/query?id_list=' + arg + '&max_results=50'))
else:
    q = urllib.parse.quote(arg)
    n = sys.argv[4] if len(sys.argv) > 4 else '25'
    data = parse(get(f'https://export.arxiv.org/api/query?search_query={q}&max_results={n}&sortBy=relevance'))
json.dump(data, open(outfile, 'w'), indent=1)
for d in data:
    print(f"{d['id']} | {d['published']} | {d['primary']} | {d['title'][:110]}")
print("N =", len(data))
