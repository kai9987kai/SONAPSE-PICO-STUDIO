from pathlib import Path
from playwright.sync_api import sync_playwright, expect

with sync_playwright() as pw:
    browser = pw.chromium.launch()
    ctx = browser.new_context(offline=True)
    url = (Path(__file__).resolve().parents[1]/'dist/index.html').as_uri()
    a,b = ctx.new_page(),ctx.new_page()
    for tab in (a,b):
        tab.goto(url)
        tab.wait_for_selector('#step')
    a.click('#step')
    expect(a.locator('#cursor')).to_have_text('Step 2')
    a.click('#saveAll')
    expect(a.locator('#toast')).to_contain_text('Workspace saved')
    b.click('#saveAll')
    expect(b.locator('#toast')).to_contain_text('Another tab saved first')
    b.click('#project')
    with b.expect_download() as d:
        b.click('#backup')
    assert d.value.path().stat().st_size > 100
    b.reload()
    expect(b.locator('#cursor')).to_have_text('Step 2')
    browser.close()
    print('Concurrent save, recovery export and reload passed')
