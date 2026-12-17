"""Offline, UI-driven smoke and regression tests. No existing browser profile is used."""
from hashlib import sha256
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import functools
import json
import threading
from playwright.sync_api import sync_playwright, expect
from library_browser import validate as library_tests

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
PORTABLE = DIST / "SONAPSE-PICO-STUDIO.html"


def check_page(page):
    click, find = page.click, page.locator
    def export(button):
        with page.expect_download() as event:
            click(button)
        return event.value.path().read_bytes()
    def upload(button, data, name):
        with page.expect_file_chooser() as event:
            click(button)
        event.value.set_files(dict(name=name,mimeType="application/octet-stream",buffer=data))
    def expect_text(selector, text):
        expect(find(selector)).to_contain_text(text, timeout=30000)
    def choose(selector, value):
        page.select_option(selector,value)
    def run(button, check):
        click(button)
        expect_text("#result",check)
        assert "Failed" not in find("#result").inner_text()
    page.goto(PORTABLE.as_uri())
    expect_text("#status","C99 v1.9.0")
    expect_text("#cursor","Step 1")
    assert page.evaluate("navigator.onLine") is False
    assert find("#network").evaluate("""c => {
        const p=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
        return p.filter((x,i)=>i%4===3&&x!==0).length > 1000
    }""")
    click("#checkpoints")
    initial = export("#downloadState")
    assert initial[:4] == b'PST2'
    click("#saveState")
    click("#cp0")
    expect_text("#toast","restored")
    click("#step")
    expect_text("#cursor","Step 2")
    reference=find("#logits").inner_text()
    choose("#mode","3")
    expect_text("#status","ROM / Compact")
    choose("#compact","0")
    expect_text("#status","ROM / Standard")
    click("#checkpoints")
    click("#cp0")
    click("#step")
    expect_text("#cursor","Step 2")
    assert reference==find("#logits").inner_text()
    click("#checkpoints")
    upload("#importState",initial,"saved.pst2")
    expect_text("#cursor","Step 0")
    click("#reset")
    click("#run")
    expect_text("#cursor","Step 2")
    click("#run")
    expect_text("#playstatus","Paused")
    click("#reset")
    click("#batch")
    expect_text("#cursor","Step 16")
    choose("#source","Manual")
    page.fill("#vector",",".join(["0.2"] * 55))
    click("#manual")
    click("#step")
    expect_text("#cursor","Step 1")
    click("#saveAll")
    expect_text("#toast","Workspace saved")
    page.reload()
    expect_text("#cursor","Step 1")
    expect(find("#source")).to_have_value("Manual")
    print("PST2, mode switching, manual, run/pause, batch, IndexedDB",flush=True)
    click("#navarchitecture")
    choose("#tensor","b_hh")
    expect_text("#summary","Exact zeros")
    click("#enlarge")
    click("#fit")
    assert export("#png").startswith(b'\x89PNG')
    choose("#active","connectome")
    expect_text("#view","4 regions")
    click("#navworld")
    expect_text("#view","requires 25")
    click("#pico")
    expect_text("#worldStatus","Tick 0")
    click("#step")
    expect_text("#worldStatus","Tick 1")
    click("#worldSave")
    page.wait_for_selector("#worldRestore")
    click("#spawn")
    expect(find("#agents tbody tr")).to_have_count(2)
    click("#remove")
    expect_text("#agents","removed")
    click("#worldRestore")
    expect(find("#agents tbody tr")).to_have_count(1)
    page.fill("#count","4")
    page.locator("summary",has_text="Assign controllers").click()
    find("#policy1").select_option(label="ASCENT Core28")
    choose("#motion","continuous")
    click("#apply")
    expect(find("#agents tbody tr")).to_have_count(4)
    click("#step")
    expect_text("#worldStatus","4 inferences")
    expect_text("#agents","ASCENT Core28")
    click("#worldSave")
    expect(find("#saved option")).to_have_count(2)
    click("#step")
    expect_text("#worldStatus","8 inferences")
    click("#worldRestore")
    expect_text("#worldStatus","4 inferences")
    expect_text("#agents","ASCENT Core28")
    print("Topology, mixed connectome, adapter guard and multi-agent restore",flush=True)
    choose("#active","ascent")
    expect_text("#status","SHA-256 89bffac63b")
    click("#navbenchmark")
    run("#verify","Verified")
    run("#measure","P95 step")
    click("#details")
    expect_text("#record","Benchmark")
    report=json.loads(export("#json"))
    assert len(report["result"]["rows"])==8
    assert b'medianUs' in export("#csv")
    assert b'PICO Studio study' in export("#report")
    click("#replay")
    expect_text("#toast","Replay matches")
    click("#navbenchmark")
    run("#noiseTest","Mean food")
    run("#population","Throughput")
    click("#navplanner")
    expect_text("#plans","Strategy comparison")
    click("#recommend")
    expect_text("#plans","Recommended")
    click("#applyBest")
    expect_text("#toast","Preserved PST2")
    click("#navintervene")
    run("#pair","Paired episode success")
    choose("#edit","mask")
    click("#pair")
    expect(find("#result")).not_to_contain_text("Paired episode success")
    expect_text("#result","Changed actions")
    click("#navplastic")
    run("#adapt","Frozen accuracy")
    click("#navtraining")
    expect_text("#loss","128 layouts")
    run("#compress","Original")
    expect(find("#active option")).to_have_count(7)
    print("Trace verification, paired research, replay, planner, compression, adaptation",flush=True)
    click("#project")
    project=export("#backup")
    body=json.loads(project)
    assert len(body['evidence'])==10,len(body['evidence'])
    upload("#importProject",project,"lab.json")
    expect_text("#projectName","restored")
    click("#navevidence")
    expect(find("#receipt option")).to_have_count(10)
    click("#navmodels")
    b=bytearray((ROOT/"models/ascent.pico").read_bytes())
    b[-1]^=1
    upload("#importModel",bytes(b),"corrupt.pico")
    expect_text("#toast","checksum mismatch")
    expect(find("#active option")).to_have_count(7)
    upload("#importModel",(ROOT/"models/ascent.pico").read_bytes(),"<script>alert(9)</script>.pico")
    expect(find("#active option")).to_have_count(8)
    assert find("script").count()==1
    click("#navsettings")
    click("#backend")
    expect_text("#status","BASELINE")
    click("#theme")
    expect(find("html")).to_have_attribute("data-theme","light")
    page.keyboard.press("Control+k")
    page.fill("#query","archi")
    page.keyboard.press("Enter")
    page.wait_for_selector("#network")
    print("Project round trip, hostile name, corrupt model rejection, fallback and shortcuts",flush=True)
    for w,h in [(390,844),(820,1024),(1280,768)]:
        page.set_viewport_size(dict(width=w,height=h))
        for key in ["lab","architecture","world","models","data","benchmark","planner","intervene","plastic","training","evidence","deploy","settings"]:
            if w<=850: click("#collapse")
            click("#nav"+key)
            page.wait_for_selector("#view .panel")
            overflow=page.evaluate("document.querySelector('#page').scrollWidth - document.querySelector('#page').clientWidth")
            assert overflow<=1,(key,w,overflow)
            assert page.locator("button:not([aria-label])").evaluate_all("bs=>bs.every(b=>b.innerText.trim())"),key
    print("13 pages at phone, tablet and desktop widths, button labels",flush=True)


def run_suite():
    assert PORTABLE.read_bytes()==(DIST/'index.html').read_bytes()
    for line in (DIST/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split('  ')
        assert sha256((DIST/name).read_bytes()).hexdigest()==digest
    with sync_playwright() as pw:
        b=pw.chromium.launch()
        errors=[]
        for test in [check_page,library_tests]:
            page=b.new_page(offline=True,viewport=dict(width=1440,height=900))
            page.set_default_timeout(10000)
            page.on('pageerror',lambda e: errors.append(str(e)))
            page.on("request",lambda r: errors.append(r.url) if r.url.startswith("http") else None)
            if test is library_tests: page.goto(PORTABLE.as_uri())
            try:
                test(page)
                assert not errors,errors
            except Exception:
                print("Page errors", errors, "Toast", page.locator("#toast").text_content())
                (ROOT/"test-results").mkdir(exist_ok=True)
                page.screenshot(path=ROOT/"test-results/error.png")
                raise
            page.close()
        print("Registry, sensors, datasets and deployment ZIP verified",flush=True)
        http=ThreadingHTTPServer(('127.0.0.1',0),functools.partial(SimpleHTTPRequestHandler,directory=str(DIST)))
        threading.Thread(target=http.serve_forever,daemon=True).start()
        try:
            page=b.new_page()
            page.goto(f"http://127.0.0.1:{http.server_port}/")
            page.wait_for_selector("#step")
            page.evaluate("navigator.serviceWorker.ready.then(()=>true)")
            page.context.set_offline(True)
            page.reload()
            page.wait_for_selector("#step")
            page.click("#step")
            expect(page.locator("#cursor")).to_contain_text("Step 2")
            print("Cached HTTP shell reloads offline and executes C99",flush=True)
        finally:
            http.shutdown()
            http.server_close()
            b.close()
    print("Browser suite PASS",sha256(PORTABLE.read_bytes()).hexdigest())

if __name__=='__main__':
    run_suite()
