"""Exercise the packaged registry, observations and deployment kit in a new local profile."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def validate(page):
    """Precondition: the default PICO-1 lab in a new, disposable browser context."""
    click = page.click
    find = page.locator

    def download(selector):
        with page.expect_download() as event:
            click(selector)
        return event.value.path().read_bytes()

    def upload(selector, name, data):
        with page.expect_file_chooser() as event:
            click(selector)
        event.value.set_files(dict(name=name, mimeType="application/octet-stream", buffer=data))

    def check_width():
        assert find("#page").evaluate("e => e.scrollWidth <= e.clientWidth + 1")

    pico1 = (ROOT / "models/pico1.pico").read_bytes()
    ascent = (ROOT / "models/ascent.pico").read_bytes()
    page.wait_for_selector("#step")
    click("#navmodels")
    check_width()
    assert download("#exportModel") == pico1
    click("#duplicate")
    expect(find("#active option:checked")).to_contain_text("copy")
    assert json.loads(download("#manifest"))["parent"] == sha256(pico1).hexdigest()
    page.select_option("#compare", "connectome")
    expect(find("#comparison")).to_contain_text("Different input")
    click("#switchCompare")
    expect(find("#active option:checked")).to_have_text("Connectome")
    click("#loadModel0")
    expect(find("#active option:checked")).to_have_text("PICO-1")
    with page.expect_file_chooser() as folder:
        click("#importFolder")
    folder.value.set_files(str(ROOT / "models"))
    expect(find("#dialog")).to_contain_text("Folder import")
    expect(find("#dialog tbody tr")).to_have_count(len(list((ROOT / "models").glob("*.pico"))))
    expect(find("#dialog")).not_to_contain_text("Rejected")
    click("#close")
    upload("#importModel", "local-controller.pico", ascent)
    expect(find("#active option:checked")).to_contain_text("local-controller.pico")

    click("#navdata")
    click("#generate")
    page.wait_for_selector("#useData")
    check_width()
    exported = download("#dataManifest")
    d = json.loads(exported)
    assert len(d["rows"]) == 64 and d["cols"] == 55
    upload("#importData", "manifest.json", exported)
    expect(find("#toast")).to_contain_text("Existing")
    expect(find("#datasetList option")).to_have_count(1)
    click("#useData")
    expect(find("#source")).to_have_value(d["sha"])
    click("#step")
    expect(find("#cursor")).to_contain_text("Step 1")
    click("#navdata")
    click("#capture")
    expect(find("#datasetList option:checked")).to_contain_text("history")
    assert json.loads(download("#exportData")) == d["rows"][:1]
    upload("#importData", "sample.csv", b"1,2,3\n4,5,6\n7,8,9")
    expect(find("#datasetList option:checked")).to_contain_text("sample.csv")
    expect(find("#useData")).to_be_disabled()

    click("#sensors")
    click("#record")
    page.keyboard.down("ArrowRight")
    expect(find("#sensorState")).to_contain_text(re.compile(r"^([3-9]|\d{2,}) / 300"))
    page.keyboard.up("ArrowRight")
    click("#record")
    click("#saveSensors")
    expect(find("#datasetList option:checked")).to_contain_text("Pointer")
    sensor = json.loads(download("#exportData"))
    assert all(len(row) == 5 for row in sensor)
    assert any(row[3] == 1 for row in sensor)
    expect(find("#useData")).to_be_disabled()
    page.check("#normalize")
    click("#generate")
    expect(find("#dataSummary")).to_contain_text("Training z-score")
    normalized = json.loads(download("#dataManifest"))
    assert normalized["raw"] == d["rows"] and normalized["rows"] != d["rows"]

    click("#navdeploy")
    check_width()
    header = download("#header")
    with ZipFile(BytesIO(download("#bundle"))) as archive:
        assert archive.read("model.h") == header
        assert archive.read("model.pico") == ascent
        assert json.loads(archive.read("memory.json"))["plan"]["mode"] == 3
        files = set()
        for line in archive.read("SHA256SUMS").decode().splitlines():
            checksum, name = line.split("  ")
            assert sha256(archive.read(name)).hexdigest() == checksum
            files.add(name)
        assert files == set(archive.namelist()) - {"SHA256SUMS"}

    page.set_viewport_size(dict(width=390, height=844))
    for screen in ["models", "data", "deploy"]:
        click("#collapse")
        click("#nav" + screen)
        check_width()


if __name__ == "__main__":
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.set_default_timeout(10000)
        page.goto((ROOT / "dist/SONAPSE-PICO-STUDIO.html").as_uri())
        validate(page)
        assert not errors, errors
        browser.close()
        print("Offline registry, sensor capture, datasets, deployment and responsive layout passed.")
