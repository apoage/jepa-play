// Optional browser smoke test. Run with Node and an existing Playwright Chromium installation.
const { chromium } = require('playwright')
const assert = require('node:assert/strict')
const path = require('node:path')
const { pathToFileURL } = require('node:url')

async function check() {
  const browser = await chromium.launch()
  try {
    const page = await browser.newPage()
    const errors = []
    page.on('pageerror', e => errors.push(String(e)))
    await page.goto(pathToFileURL(path.resolve(__dirname, '../demos/dials.html')).href)
    for (const [index, answer] of ['2 · 2', '2 · 2', 'Unknown', '2 · 3'].entries()) {
      await page.selectOption('#source', { index })
      assert.equal(await page.textContent('strong'), answer)
      assert.equal(await page.isDisabled('#tick'), index === 2)
    }
    await page.selectOption('#source', { index: 1 })
    await page.click('#tick')
    await page.click('#swap')
    assert.equal(await page.locator('strong').first().textContent(), '2 · 3')
    const elapsed = await page.evaluate(() => {
      const t = performance.now()
      for (let i = 0; i < 100; i++) document.querySelector('#tick').click()
      return performance.now() - t
    })
    await page.waitForFunction(() => {
      const rows = [...document.querySelectorAll('article')]
      const ctx = document.createElement('canvas').getContext('2d', {willReadFrequently: true})
      return rows.length === 103 && rows.every((row, i) => {
        if (Number(row.dataset.segment) !== 102-i) return false
        ctx.clearRect(0, 0, 240, 120)
        ctx.drawImage(row.querySelector('canvas'), 0, 0)
        return ctx.getImageData(80, 60, 1, 1).data[3] === 255
      })
    }, null, { timeout: 5000 })
    assert.deepEqual(errors, [])
    console.log(`103 segments painted, 100 actions submitted in ${elapsed.toFixed(1)} ms`)
  } finally {
    await browser.close()
  }
}

check().catch(error => {
  console.error(error)
  process.exitCode = 1
})
