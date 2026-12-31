"""Compare additive interventions without fitting or answer labels."""
import numpy as np


def pulses(original, relevant, unrelated):
    """Three deltas of deltas, per-step norm matched for the nuisance arm."""
    if original.shape != relevant.shape or original.shape != unrelated.shape or original.ndim != 2 or len(original) != 4:
        raise ValueError('expected three four-state paths')
    def disturbance(counter):
        return np.diff(counter.astype('f8') - original.astype('f8'), axis=0)

    target = disturbance(relevant)
    nuisance = disturbance(unrelated)
    mag = np.linalg.norm(target, axis=1)
    norm = np.linalg.norm(nuisance, axis=1)
    if not np.isfinite(mag + norm).all():
        raise ValueError('invalid magnitude')
    factor = np.divide(mag, norm, out=np.zeros_like(mag), where=norm != 0)
    unmatchable = int(((mag > 0) & (norm == 0)).sum())
    site = np.zeros_like(target)
    site[-1] = target.sum(0)
    return dict(ordered=target.astype('f4'), reverse=target[::-1].astype('f4'),
                exit=site.astype('f4'), other=target.astype('f4'),
                nuisance=(nuisance * factor[:, None]).astype('f4')), unmatchable


def grade(values, correct, unmatchable):
    n = len(correct)
    if n != 256 or set(values) != {'base','unrelated','ordered','reverse','exit','other','nuisance'}:
        raise ValueError('incomplete panel')
    if not np.isin(correct, [0,1]).all() or correct.shape != (n,):
        raise ValueError('truth')
    def margin(pair):
        if pair.shape != (n,2) or not np.isfinite(pair).all():
            raise ValueError('scores')
        return (pair[:,1].astype('f8') - pair[:,0]) * (2 * correct.astype('i8') - 1)
    margins = {key:margin(value) for key,value in values.items()}
    ok = margins['base'] > 0
    controls = ['reverse','exit','other','nuisance']
    change = {arm:int((ok & (margins[arm] < 0)).sum()) for arm in ['ordered']+controls}
    valid = {}
    for key in ('base','unrelated'):
        right = margins[key] > 0
        valid[key] = [int(right.sum()), int(right.reshape(-1,4).all(1).sum())]
    lost = int((ok & (margins['unrelated'] <= 0)).sum())
    passed = (not unmatchable and all(c*10 >= n*9 and g>=48 for c,g in valid.values())
              and lost*100<=n and change['ordered']*100>=20*n
              and all((change['ordered']-change[k])*100>=15*n for k in controls))
    return dict(baselines=valid, lost=lost, switches=change, zero=unmatchable, passed=bool(passed))
