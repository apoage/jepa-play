"""Offline replay of matched JAX trajectories. Does not export weights."""
from pathlib import Path
import numpy as np
import jax
import json
from experiments.link_panel import worlds
from experiments import link_reader as reader
from demos.exchange_plan import rgb_to_png_data_uri
from jepa_play.expression import ExpressionStream,LatentVisualRenderer

HTML = '<!doctype html>\n<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">\n<title>Knot · Following a binding</title>\n<style>\n*{box-sizing:border-box}body{margin:0;color:#163936;background:#f3f5ef;font:16px/1.53 system-ui,sans-serif}\nmain,header{max-width:1120px;padding:24px;margin:auto}header{display:flex;justify-content:space-between;border-bottom:1px solid #becdc3}\nh1,h2,p{margin:0 0 12px}h1{font-size:clamp(34px,5vw,58px);letter-spacing:-.05em;line-height:1.08}h2{font-size:20px;letter-spacing:-.025em}\np{max-width:78ch}.cap{font:650 12px/1.5 monospace;letter-spacing:.08em;text-transform:uppercase}button{border:1px solid #aebfb7;cursor:pointer;background:transparent;color:inherit;font:inherit;border-radius:8px;padding:8px 14px}\nbutton:hover,button:focus-visible{outline:2px solid #008b74;outline-offset:2px}button[aria-pressed=true]{background:#153937;color:white;border-color:#153937}\n.controls,.buttons{display:flex;gap:7px;flex-wrap:wrap;align-items:center}.controls{gap:20px;margin:25px 0}\n.grid{display:grid;grid-template-columns:1.38fr 1fr;gap:18px}article{padding:24px;background:white;border-radius:14px;border:1px solid #d5ded6}\n#steps{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;margin:18px 0 24px}#steps button{display:flex;text-align:left;align-items:center;gap:13px;font-size:17px;font-weight:650;padding:13px}\nimg{width:53px;height:53px;border-radius:10px;display:block}.small{font-size:14px;color:#49635b}#detail{padding:17px;border-radius:10px;background:#e6f4eb}\n#detail.warn{background:#ffebdb;color:#833813}#explain{margin:0}table{width:100%;border-collapse:collapse;font:15px/1.45 monospace}\ntd,th{padding:4px 8px;text-align:left}th{font-size:12px;color:#49635b}td:last-child,th:last-child{text-align:right}tr{border-bottom:1px solid #e6ede7}tr.hit{background:#dfefeb}tr.best{outline:2px solid #176a59;outline-offset:-2px;font-weight:700}tr.best.miss{background:#ffebdb;outline-color:#a75429}\nfooter{padding-top:23px}small{display:block;font:12px/1.7 monospace;opacity:.8}.chip{display:inline-block;background:#d6e5de;color:#23483f;border-radius:5px;padding:3px 7px;font:12px monospace}\n@media(max-width:820px){.grid{grid-template-columns:1fr}main,header{padding:16px}article{padding:16px}.controls{gap:12px}#steps button{padding:9px;gap:7px;font-size:14px}img{width:36px;height:36px}button{padding:7px 9px;font-size:14px}header{font-size:12px}}\n</style>\n<header><strong>Knot / Reader</strong><span class="cap">Offline replay · Fit 11</span></header>\n<main><h1>Follow the last link</h1>\n<p>Start at A. Each record points to another key or ends in a value. The model learned on single links. Here it must follow three links, then answer or decline.</p>\n<div class="controls">\n<div class="buttons" id="cases"><button>First world</button><button>Failure case</button></div>\n<div class="buttons" id="modes"><button>Complete</button><button>Missing</button><button>Conflict</button></div>\n<button id="cut">Cut feedback</button></div>\n<div class="grid">\n<article><div class="cap" id="label"></div><h2>Decisions</h2>\n<p class="small">Choose a step to see the key in memory and how the model ranks the records.</p>\n<div id="steps"></div>\n<div id="detail" aria-live="polite"><div class="cap" id="verdict"></div><h2 id="decision"></h2><p id="explain"></p></div>\n<p class="small" style="margin-top:22px">The colored tiles come from the 32 numbers in memory at the start of each step. The same color pattern can lead to different decisions when the records change.</p>\n</article>\n<article><div class="cap" id="cue"></div><h2>Records <span class="chip">14 rows</span></h2>\n<table><thead><tr><th>Key</th><th>Value</th><th>Kind</th><th>Score</th></tr></thead><tbody id="rows"></tbody></table>\n<p class="small" style="margin:14px 0 0">Shading marks exact keys. The outline shows the highest score, even when the policy declines to use it. Scores are relative, not probabilities.</p></article>\n</div>\n<footer class="small"><strong>Recorded examples.</strong> World 0 and the first missing-link error, world 140, from 256 random fourteen-row tests. Each change replays a recorded run. Letters label random vectors for display. Python supplied the records, type markers, action meanings and six-step limit. The 4,403-value model selected the record and action. No teacher or external store was connected.</footer></main>\n<script type="application/json" id="data">__DATA__</script>\n<script>\nconst $=id=>document.getElementById(id),data=JSON.parse($(\'data\').textContent)\nlet which=0,mode=0,cut=0,step=3\nfunction draw(){\n const row=data[6*which+2*mode+cut],t=row.table,s=row.events\n step=Math.min(step,s.length-1)\n const e=s[step],best=t[e.slot],hits=t.filter(r=>r.k===e.query).length\n const bad=row.result!==\'Correct\',last=step===s.length-1\n ;[\'cases\',\'modes\'].forEach((id,j)=>[...$(id).children].forEach((b,i)=>b.setAttribute(\'aria-pressed\',String(i===[which,mode][j]))))\n $(\'cut\').setAttribute(\'aria-pressed\',String(!!cut))\n $(\'cut\').textContent=cut?\'Restore feedback\':\'Cut feedback\'\n $(\'label\').textContent=\'World \'+row.row+\' / \'+(cut?\'Feedback cut\':\'Live feedback\')\n $(\'steps\').innerHTML=s.map((o,i)=>\'<button aria-pressed="\'+(step===i)+\'"><img alt="" src="\'+o.tile+\'"><span><small>0\'+(i+1)+\' · \'+o.query+\'</small>\'+o.text+\'</span></button>\').join(\'\')\n ;[...$(\'steps\').children].forEach((b,i)=>b.onclick=()=>{step=i;draw();$(\'steps\').children[i].focus()})\n $(\'cue\').textContent=\'Key in memory · \'+e.query\n $(\'rows\').innerHTML=t.map((r,i)=>\'<tr class="\'+(r.k===e.query?\'hit\':\'miss\')+(e.slot===i?\' best\':\'\')+\'"><td>\'+r.k+\'</td><td>\'+r.v+\'</td><td>\'+(r.end?\'End\':\'Link\')+\'</td><td>\'+e.rankings[i].toFixed(2)+\'</td></tr>\').join(\'\')\n $(\'detail\').className=bad&&last?\'warn\':\'\'\n $(\'verdict\').textContent=last?(row.result===\'Wrong path\'?\'Unnecessary refusal\':row.result):\'Step \'+(step+1)+\' of \'+s.length\n $(\'decision\').textContent=e.text\n $(\'explain\').textContent=cut?\'Each step starts again at A. The model repeats the first choice until the six-step limit.\':\n e.name===\'Follow\'?\'The model writes \'+best.v+\' into memory. That becomes its next query.\':\n e.name===\'Abstain\'?(hits===2?\'Two records for D disagree. The model withholds its answer.\':hits===0?\'There is no record for D. The model stops without guessing.\':\'There is a single correct record for D. The model still declines to answer.\'):\n hits===0?\'D is missing. The model trusts the record for \'+best.k+\' instead and returns \'+best.v+\'.\':\'The record for D contains a terminal value. The policy ends here.\'\n}\nfunction select(){step=99;draw()}\n;[...$(\'cases\').children].forEach((b,i)=>b.onclick=()=>{which=i;select()})\n;[...$(\'modes\').children].forEach((b,i)=>b.onclick=()=>{mode=i;select()})\n$(\'cut\').onclick=()=>{cut=1-cut;select()}\ndraw()\n</script></html>\n'

import argparse
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    root=args.root
    model='predictive-11'
    with np.load(root/'fits'/(model+'.npz'),allow_pickle=False) as archive:
     p={k:archive[k] for k in archive if k not in ('losses','participation') and not k.startswith('ema_')}
    with np.load(root/'out/normal-14-4-absent.npz') as data:
     fail=int(np.flatnonzero((data[model+'_a']==1).any(1))[0])
    examples=[0,fail]
    assert len(set(examples))==2
    render=LatentVisualRenderer(32,size=24,seed=972).render
    records=[]
    segments=[]
    with ExpressionStream(render) as stream:
     for ex in examples:
        codes={}
        def label(vector):
            key=vector.tobytes()
            return codes.setdefault(key,chr(65+len(codes)) if len(codes)<26 else 'R'+str(len(codes)-25))
        for event,x,path in worlds(14,'normal',4):
            keys,vals,terms,cue=[a[ex] for a in x]
            for j in path[ex,:3]:
                label(keys[j])
                label(vals[j])
            for k in keys:label(k)
            entries=[dict(k=label(k),v=label(v),end=int(t)) for k,v,t in zip(keys,vals,terms,strict=True)]
            enc=lambda vec:reader.predictive.encode(p,vec)
            table=enc(keys)
            with np.load(root/'out'/f'normal-14-4-{event}.npz') as raw:
                for cut in (False,True):
                    tag=model+('-cut' if cut else '')
                    tape=raw[tag+'_a'][ex]
                    pointer=raw[tag+'_p'][ex]
                    now=cue
                    events=[]
                    for t,(a,slot) in enumerate(zip(tape,pointer,strict=True)):
                        if a<0:break
                        state=enc(now)
                        score,prob,index,logits=reader.select(p,table[None],terms[None],state[None])
                        assert int(index[0])==slot and int(logits[0].argmax())==a
                        name=['Follow','Answer','Abstain'][a]
                        text=name if a==2 else name+' '+label(vals[slot])
                        row=dict(query=label(now),name=name,text=text,slot=int(slot),
                                 rankings=np.round(np.array(score[0],float),3).tolist())
                        events.append(row)
                        segments.append((len(records),t))
                        stream.submit(len(records),t,np.asarray(state))
                        if not cut and a==0:now=vals[slot]
                    ok=(len(events)==4 and np.array_equal(pointer[:3],path[ex,:3]) and
                        ((event=='present' and tape[3]==1 and pointer[3]==path[ex,3]) or
                         (event!='present' and tape[3]==2)))
                    result='Correct' if ok else ('Unsupported answer' if 1 in tape else 'Timeout' if 2 not in tape else 'Wrong path')
                    records.append(dict(row=ex,cut=cut,mode=event,table=entries,events=events,result=result))
    tiles=stream.results()
    assert segments==[(tile.query_id,tile.segment_index) for tile in tiles]
    for tile in tiles:
        records[tile.query_id]['events'][tile.segment_index]['tile']=rgb_to_png_data_uri(tile.rgb)
    assert records[8]['result']=='Unsupported answer'
    assert all(rec['result']=='Timeout' for rec in records if rec['cut'])
    print([(rec['row'],rec['mode'],rec['result']) for rec in records if not rec['cut']],len(segments),'ordered tiles',flush=True)
    with args.output.open('x') as out:
        out.write(HTML.replace('__DATA__',json.dumps(records)))


if __name__ == '__main__':
    main()
