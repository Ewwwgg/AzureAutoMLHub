"""Integration checks against running local MVC and model API plus real screenshots."""
import base64
import io
import json
import math
import os
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Screenshots"
MVC = os.getenv("MVC_URL", "http://127.0.0.1:5076")
API = os.getenv("API_URL", "http://127.0.0.1:8765")
DIGIT = ROOT / "training/mnist/demo-7.png"


def request(url, data=None, content_type="application/json"):
    body = json.dumps(data).encode() if data is not None else None
    try:
        with urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": content_type}), timeout=10) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def expect_label(path, data, expected):
    status, result = request(API + path, data)
    assert status == 200 and result["label"] == expected and 0 <= result["confidence"] <= 1, (status, result)
    return result


def screenshot(page, name):
    page.screenshot(path=OUT / name, full_page=True, animations="disabled")


def main():
    assert request(API + "/health") == (200, {"status": "ok"})
    for values, expected in [
        ([5.1, 3.5, 1.4, 0.2], "setosa"),
        ([5.9, 3.0, 4.2, 1.5], "versicolor"),
        ([6.5, 3.0, 5.8, 2.2], "virginica"),
    ]:
        print("Iris", expected, expect_label("/predict/iris", {"values": values}, expected))
    assert request(API + "/predict/iris", {"values": [1, 2, 3]})[0] == 400
    assert request(API + "/predict/iris", {"values": [1, 2, False, 3]})[0] == 400
    assert request(API + "/predict/iris", {"values": [1, 2, math.inf, 3]})[0] == 400
    assert request(API + "/predict/iris", {"values": [1, 2, 3, 4]}, "text/plain")[0] == 415
    assert request(API + "/missing")[0] == 404

    encoded = lambda b: base64.b64encode(b).decode()
    print("MNIST, newly drawn 7:", expect_label("/predict/digit", {"imageBase64": encoded(DIGIT.read_bytes())}, 7))
    assert request(API + "/predict/digit", {"imageBase64": "!!!"})[0] == 400
    assert request(API + "/predict/digit", {"imageBase64": encoded(b"non-image")})[0] == 400
    with io.BytesIO() as raw:
        Image.new("L", (128, 128), "white").save(raw, "PNG")
        assert request(API + "/predict/digit", {"imageBase64": encoded(raw.getvalue())})[0] == 400

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv("CHROME_BIN"), args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1152, "height": 750})
        assert page.goto(MVC).ok
        assert page.locator("html").get_attribute("lang") == "uk"
        screenshot(page, "03-hub.png")
        page.get_by_role("link", name="Перевірити модель").click()
        iris_names = ["SepalLength", "SepalWidth", "PetalLength", "PetalWidth"]
        for name, value in zip(iris_names, ["5,1", "3,5", "1,4", "0,2"], strict=True):
            page.locator("#" + name).fill(value)
        page.get_by_role("button", name="Визначити вид").click()
        assert page.locator("#prediction-label").count(), (page.url, page.locator("body").inner_text())
        assert page.locator("#prediction-label").inner_text() == "setosa"
        screenshot(page, "01-iris-mvc.png")
        page.locator("#SepalLength").fill("999")
        page.get_by_role("button", name="Визначити вид").click()
        assert page.get_by_role("alert").is_visible() and page.locator("#prediction-label").count() == 0
        page.get_by_role("link", name="Рукописні цифри").click()
        page.locator("#image").set_input_files(str(DIGIT))
        page.get_by_role("button", name="Розпізнати цифру").click()
        assert page.locator("#prediction-label").count(), (page.url, page.locator("body").inner_text())
        assert page.locator("#prediction-label").inner_text() == "7"
        assert page.get_by_role("img", name="Завантажений зразок рукописної цифри").is_visible()
        screenshot(page, "02-digit-mvc.png")
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        screenshot(page, "03-mobile.png")
        page.locator("#image").set_input_files({"name": "fake.png", "mimeType": "image/png", "buffer": b"not a png at all"})
        page.get_by_role("button", name="Розпізнати цифру").click()
        assert page.get_by_role("alert").inner_text().strip() == "Вміст файлу не відповідає формату PNG або JPEG."
        assert page.request.post(MVC + "/iris", form={"SepalLength": "5,1"}).status == 400
        browser.close()
    print("PASS: local API, MVC POSTs, real image upload, validation, CSRF, mobile layout, screenshots")


if __name__ == "__main__":
    main()
