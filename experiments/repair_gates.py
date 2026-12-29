"""Round 188 summary, called only after independent physical replay."""
from itertools import product

def summarize(ctrl, direct, after):
    arms = dict(direct=direct, refined=after, shuffle=after, nearest=ctrl)
    report = {}
    for arm, data in arms.items():
        rows = {}
        for seed, domain in product((11,12,13), ('gaussian','names')):
            reliable = retained = safe_vs_direct = True
            gains = dict.fromkeys(('standard','nearest','direct','shuffle'),0)
            total = 0
            for n, case in product((5,8), ('clean','miss','redirect')):
                key = f'{n}-{seed}-{domain}'
                a = data[key][case][arm]
                std = ctrl[key][case]['standard']
                d = direct[key][case]['direct']
                reliable &= min(a['correct'],a['flags'],a['exact'])*100 >= 99*256
                reliable &= a['collision']==a['wrong']==0
                reliable &= case!='clean' or a['different']==0
                safe_vs_direct &= all(a[k]<=d[k] for k in ('wrong','collision'))
                if case != 'redirect':
                    retained &= (std['correct']-a['correct'])*100 <= 256
                    safe_vs_direct &= a['correct']>=d['correct']
                else:
                    total += a['correct']
                    for ref in gains:
                        other = arms.get(ref,ctrl)[key][case][ref]
                        gains[ref] += a['correct'] - other['correct']
            rows[f'{seed}-{domain}'] = dict(
                correct=total, out_of=512, delta=gains, reliable=reliable,
                retained=retained, safe_vs_direct=safe_vs_direct,
                passed=reliable and retained and gains['standard']*100>=25*512)
        report[arm] = dict(cells=rows, passed=all(r['passed'] for r in rows.values()),
                           correct=sum(r['correct'] for r in rows.values()), out_of=3072,
                           delta={k:sum(r['delta'][k] for r in rows.values()) for k in gains})
    trained = report['refined']
    trained['pooled_5pp'] = trained['delta']['direct']*100 >= 5*3072
    trained['no_safety_or_retention_loss'] = all(
        r['safe_vs_direct'] for r in trained['cells'].values())
    trained['advantage_gate'] = (trained['passed'] and trained['pooled_5pp']
                                 and trained['no_safety_or_retention_loss'])
    return report


if __name__ == '__main__':
    def cell(count):
        return dict(correct=count,wrong=0,timeout=256-count,flags=256,
                    exact=256,collision=0,different=0)
    fake = {f'{n}-{seed}-{domain}':{
        case:{arm:cell(192 if arm=='standard' and case=='redirect' else 256)
              for arm in ('standard','nearest','direct','refined','shuffle')}
        for case in ('clean','miss','redirect')}
        for n,seed,domain in product((5,8),(11,12,13),('gaussian','names'))}
    def result():
        return summarize(fake,fake,fake)['refined']
    assert result()['passed'] and not result()['advantage_gate']
    k = fake['5-11-names']
    k['redirect']['standard']=cell(193)
    assert not result()['passed']
    k['redirect']['standard']=cell(192)
    for name in ('exact','flags','correct'):
        m = k['miss']['refined']
        m[name]=254
        if name=='correct': m['timeout']=2
        assert result()['passed']
        m[name]=253
        if name=='correct': m['timeout']=3
        assert not result()['passed']
        k['miss']['refined']=cell(256)
    for name in ('collision','different','wrong'):
        m=k['clean']['refined']
        m[name]=1
        if name=='wrong': m['correct']=255
        assert not result()['passed']
        k['clean']['refined']=cell(256)
    for loss in (153,154):
        k['redirect']['direct']=cell(256-loss)
        assert result()['advantage_gate']==(loss==154)
    k['miss']['refined']=cell(255)
    assert result()['passed'] and not result()['advantage_gate']
    print('Synthetic gates passed: per-fit/domain, 99%, clean tape, safety, pooled 5pp, retention')
