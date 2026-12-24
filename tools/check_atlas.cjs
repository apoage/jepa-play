// Run with an existing Playwright Chromium installation.
const { chromium } = require('playwright')
const assert = require('node:assert/strict')
const path = require('node:path')
const { pathToFileURL } = require('node:url')

async function check(){
  const browser = await chromium.launch()
  try {
    const page = await browser.newPage()
    const errors = []
    page.on('pageerror', e => errors.push(String(e)))
    page.on('request', req => { if (/^https?:/.test(req.url())) errors.push(req.url()) })
    await page.context().setOffline(true)
    await page.goto(pathToFileURL(path.resolve(__dirname, '../demos/atlas.html')).href)
    for (const [source, goal, steps] of [[0,1,1],[0,2,1],[1,0,1],[1,2,2],[2,0,1],[2,1,2]]) {
      await page.selectOption('#source', String(source))
      await page.selectOption('#goal', String(goal))
      assert.equal(await page.locator('article').count(), steps+1)
      const word = await page.inputValue('#entity')
      const expected = await page.evaluate(([s, g, w]) => atlas.facts.find(r=>r[s]===w)[g], [source, goal, word])
      assert.equal(await page.locator('strong').last().textContent(), expected)
    }
    await page.waitForFunction(()=>[...document.querySelectorAll('canvas')].every(c=>{
      const ctx=document.createElement('canvas').getContext('2d')
      ctx.drawImage(c,0,0)
      return ctx.getImageData(5,5,1,1).data[3]===255
    }))
    await page.uncheck('#memory')
    assert.equal(await page.locator('strong').last().textContent(), 'Unknown')
    await page.check('#memory')
    await page.setViewportSize({width:375,height:812})
    assert(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth))
    assert.deepEqual(errors, [])
    console.log("Six routes, visuals, memory disconnect, mobile width and offline checks passed.")
  } finally {
    await browser.close()
  }
}

check().catch(error=>{console.error(error); process.exitCode=1})
