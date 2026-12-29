// Render an HTML report to PDF with a running footer. Usage: node render_pdf.js <in.html> <out.pdf> <footer text>
const { chromium } = require('playwright');
const path = require('path');

(async () => {
  const [input, output, footer] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto('file://' + path.resolve(input));
  await page.evaluate(() => document.fonts.ready);
  const safe = (footer || '').replace(/&/g, '&amp;').replace(/</g, '&lt;');
  await page.pdf({
    path: output, format: 'Letter', printBackground: true, displayHeaderFooter: true,
    margin: { top: '16mm', bottom: '18mm', left: '16mm', right: '16mm' },
    headerTemplate: '<span></span>',
    footerTemplate: `<div style="width:100%; margin:0 16mm; font-family:Inter,Arial,sans-serif; font-size:7px; color:#666; display:flex; justify-content:space-between;">
      <span>${safe}</span><span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span></div>`,
  });
  await browser.close();
})().catch((error) => { console.error(error); process.exit(1); });
