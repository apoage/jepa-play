// Browser counterpart of emit_response_segment. One worker FIFO per page.
function responseEmitter(paint) {
  const worker = new URLSearchParams(location.search).get('renderer') === 'off' ? null :
    new Worker(URL.createObjectURL(new Blob(['('+paint.toString()+')()'], {type:'text/javascript'})))
  let response = 0
  return function begin() {
    const responseId = ++response
    let index = 0
    return function emitResponseSegment(node, canvas, z, deliver) {
      if (!z || !z.length) throw Error('missing conditioning state')
      const segment = index++
      for (const element of [node, canvas]) {
        element.dataset.response = responseId
        element.dataset.segment = segment
      }
      if (worker) {
        const target = canvas.transferControlToOffscreen()
        worker.postMessage({responseId, segment, target, z}, [target])
      }
      deliver()
    }
  }
}
