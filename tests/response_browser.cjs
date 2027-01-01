// Planted DOM and FIFO worker. Exercise actual page code, not stored demo data.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const vm = require('node:vm')
const adapter = fs.readFileSync('demos/response.js', 'utf8')
const eye = n => Array.from({length:n}, (_,i) => Array.from({length:n}, (_,j) => +(i===j)))
const codes = eye(4), maps = Array.from({length:4}, () => eye(4))
maps[0][0] = codes[1]

function canvasTrace() {
  const trace = []
  const pen = {
    createImageData(w,h){return {data:new Uint8Array(w*h*4)}},
    putImageData(image){trace.push(...image.data)},
    set fillStyle(v) { if(typeof v === 'string') trace.push(v) },
    fillRect(...p) { trace.push(p) },
    createRadialGradient(...p) { trace.push(p); return {addColorStop(...v) { trace.push(v) }} }
  }
  return {trace, width:4, getContext: () => pen}
}
function node() {
  return {dataset:{}, style:{}, children:[], selectedIndex:0, remove(){}, setAttribute(){},
    append(...items){this.children.push(...items)}, prepend(...items){this.children.unshift(...items)},
    replaceChildren(...items){this.children=items}, transferControlToOffscreen:canvasTrace}
}
function exercise(page, mode) {
  const elements = {}, jobs = [], pending = [], text = []
  const $ = id => elements[id] ||= node()
  let workerCode
  class Worker {
    constructor(code) {workerCode = code}
    postMessage({responseId,segment,target,z}) {
      const job = {responseId,segment,target,z:structuredClone(z)}
      jobs.push(job)
      if(mode==='blocked') pending.push(job); else paint(job)
    }
  }
  function paint(data) {
    const self = {}
    vm.runInNewContext(workerCode, {self})
    self.onmessage({data})
  }
  const context = vm.createContext({document:{createElement:node,getElementById:$},
    Worker, URLSearchParams, location:{search:'?renderer='+mode}, URL:{createObjectURL:x=>x.code},
    Blob:class {constructor(parts){this.code=parts.join('')}},
    atlas:{codes,maps,facts:[['A','B']]}, weights:{tick:eye(10)}})
  const html = fs.readFileSync(`demos/${page}.html`,'utf8')
  const script = html.split('<script>').at(-1).split('</script>')[0]
  new vm.Script(script)
  const run = code => vm.runInContext(code,context)
  let expected
  if(page==='atlas') {
    run(adapter + script.split('function choices()')[0])
    $('source').value=0; $('entity').value='A'; $('goal').value=1
    for(const [memory,goal] of [[true,1],[false,1],[true,1],[true,2]]) {
      if(!memory) context.atlas.facts.push(['A','C'])
      $('memory').checked=memory; $('goal').value=goal; run('show()')
      text.push(...$('trace').children.map(row=>row.children[1].children[1].textContent), $('reply').children[0])
    }
    assert.deepEqual(text,['A','B','Capital → B','A','Unknown','Memory is disconnected. The plan alone cannot supply a name.',
      'A','Unknown','Missing or conflicting fact.','No route found.'])
    const missing=[codes[0],codes[3],codes[3]]
    expected=[[codes[0],codes[1],codes[1]],missing,missing,[codes[0]]]
  } else if(page==='dials') {
    run(adapter + script)
    const read=()=>text.push($('log').children[0].children[2].textContent)
    read(); $('tick').onclick(); read(); $('source').selectedIndex=2; run('reset()'); read()
    assert.deepEqual(text,['2 · 2','2 · 2','Unknown'])
    const z=eye(10)[2]; z[7]=1
    expected=[[z,z],[eye(10)[2]]]
  } else {
    assert(script.includes(adapter))
    run(adapter + `const make=document.createElement, PIXELS=16, data={size:4,sentences:['x','y']};
      const run=()=>({words:[1,0],drawn:[0,1],bits:new Uint8Array([0,255,255,0])}),named=String;\n` +
      script.slice(script.indexOf('const beginReplay'),script.indexOf('function showCard()')))
    context.deliver=(_,line)=>text.push(line)
    run(`const emit=beginReplay(); replay(emit,make(),1,deliver); replay(emit,make(),0,deliver); replay(beginReplay(),make(),1,deliver)`)
    assert.deepEqual(text,['"x"','"y"','"x"'])
    const a=Uint8Array.of(0,255), b=Uint8Array.of(255,0)
    expected=[[b,a],[b]]
  }
  if(mode==='off') assert.equal(jobs.length,0)
  else {
    assert.equal(jobs.length,text.length)
    if(mode==='blocked') {
      assert(pending.every(job=>job.target.trace.length===0))
      pending.forEach(paint)
    }
    let i=0
    expected.forEach((row,r)=>row.forEach((z,s)=>{
      const job=jobs[i++], target=canvasTrace()
      assert.deepEqual([job.responseId,job.segment,job.z],[r+1,s,z])
      paint({z,target})
      assert(target.trace.length>0)
      assert.deepEqual(job.target.trace,target.trace)
    }))
    assert.equal(i,jobs.length)
  }
  return text
}
for(const page of ['atlas','dials','05-tiny-mouth']) {
  const off=exercise(page,'off')
  for(const mode of ['on','blocked']) assert.deepEqual(exercise(page,mode),off)
  console.log(page,off.length,'blocks; ordered, paired and text-identical')
}
