"""Optional real WebGPU Chromium regression against npm run build / vite preview.

Requires Playwright separately. Use MURMURATION_TEST_URL and CHROMIUM_EXECUTABLE
if needed. A real software WebGPU implementation is sufficient; no mocks.
"""
import os
from playwright.sync_api import sync_playwright


def main():
    base = os.environ.get("MURMURATION_TEST_URL", "http://127.0.0.1:4173/")
    exe = os.environ.get("CHROMIUM_EXECUTABLE")
    args = ["--no-sandbox", "--ignore-gpu-blocklist", "--enable-unsafe-webgpu",
            "--enable-unsafe-swiftshader", "--use-gl=angle", "--use-angle=swiftshader",
            "--enable-features=Vulkan", "--use-vulkan=swiftshader"]
    with sync_playwright() as p:
        browser = p.chromium.launch(**({"executable_path": exe} if exe else {}), args=args)
        try:
            for mobile in (True, False):
                width, height = (390, 844) if mobile else (960, 640)
                page = browser.new_page(viewport={"width": width, "height": height},
                                        device_scale_factor=1, is_mobile=mobile, has_touch=mobile,
                                        reduced_motion="reduce" if mobile else "no-preference")
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(base + "?count=1000")
                page.locator(".hud").wait_for(timeout=60000)
                page.locator("#flock.ready").wait_for(timeout=60000)
                assert not page.locator(".fallback").count(), "real WebGPU view required"
                stats = page.locator(".stats")
                stats.wait_for(timeout=60000)
                if mobile:
                    assert "paused" in stats.inner_text()
                    play = page.get_by_role("button", name="Play flock")
                    assert play.bounding_box()["height"] >= 44
                    assert page.evaluate("""() => [...document.querySelectorAll('.hud .controls button,.hud .controls a,.hud .controls input')].every(e=>{const r=e.getBoundingClientRect();return r.left>=0&&r.right<=innerWidth&&r.width>0})""")
                    page.wait_for_timeout(500)
                    clip = {"x": 40, "y": 150, "width": 310, "height": 400}
                    still = page.screenshot(clip=clip)
                    page.wait_for_timeout(800)
                    assert page.screenshot(clip=clip) == still, "paused live canvas should not animate"
                    play.tap()
                else:
                    assert "paused" not in stats.inner_text()
                    page.get_by_role("button", name="Pause flock").click()
                    page.wait_for_function("document.querySelector('.stats').textContent.includes('paused')", timeout=60000)
                    # A focused button should activate natively with Space, not toggle twice.
                    page.get_by_role("button", name="Play flock").focus()
                    page.keyboard.press("Space")
                page.get_by_role("button", name="Pause flock").wait_for(timeout=60000)
                page.wait_for_function("!document.querySelector('.stats').textContent.includes('paused')", timeout=60000)
                if mobile:
                    page.emulate_media(reduced_motion="no-preference")
                    page.wait_for_timeout(500)
                    assert page.screenshot(clip=clip) != still, "explicit play must draw moving flock"
                    page.get_by_role("button", name="Pause flock").tap()
                else:
                    page.evaluate("document.activeElement.blur()")
                    page.keyboard.press("Space")
                page.wait_for_function("document.querySelector('.stats').textContent.includes('paused')", timeout=60000)
                page.emulate_media(reduced_motion="no-preference")
                page.get_by_role("button", name="Play flock").click()
                page.wait_for_function("!document.querySelector('.stats').textContent.includes('paused')", timeout=60000)
                page.emulate_media(reduced_motion="reduce")
                page.get_by_role("button", name="Play flock").wait_for(timeout=60000)
                page.wait_for_function("document.querySelector('.stats').textContent.includes('paused')", timeout=60000)
                page.emulate_media(reduced_motion="no-preference")
                page.wait_for_timeout(500)
                assert page.get_by_role("button", name="Play flock").is_visible()
                assert "paused" in stats.inner_text()
                if mobile:
                    xray = page.get_by_role("button", name="X-ray view")
                    xray.tap()
                    caption = page.locator(".caption[data-on]")
                    caption.wait_for()
                    box = caption.bounding_box()
                    assert 0 <= box["y"] and box["y"] + box["height"] <= page.locator(".hud").bounding_box()["y"]
                    last_line = caption.locator("p").last.bounding_box()
                    assert last_line["y"] + last_line["height"] <= box["y"] + box["height"]
                    assert not page.locator(".hint").is_visible()
                    xray.tap()
                    assert xray.get_attribute("aria-pressed") == "false"
                assert not errors, errors
                page.close()
                print(f"{width}px: live WebGPU pause/play, reduced-motion, {'touch and held canvas' if mobile else 'keyboard'} passed", flush=True)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
