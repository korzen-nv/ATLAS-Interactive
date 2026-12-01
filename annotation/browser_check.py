"""Browser acceptance check against a disposable session (requires Playwright)."""
import argparse
import asyncio
import json
from pathlib import Path

from playwright.async_api import async_playwright


async def check(url, executable, output, manual=False):
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path=executable,
                                          headless=True,
                                          args=['--no-sandbox'])
        page = await browser.new_page(viewport={'width': 1600, 'height': 1100})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        await page.goto(url)
        await page.wait_for_function("state && revision !== null")
        # Rapid navigation must not leave an old image attached to a new frame index.
        await page.evaluate("() => { move(0); move(10); move(20); }")
        await page.wait_for_function("displayedFrame === 20 && revision !== null && !refreshing")
        assert 'frame=20&' in await page.locator('#raw').get_attribute('src')
        assert 'frame=20&' in await page.locator('#overlay').get_attribute('src')
        # Test the same source coordinate at each zoom, suppressing edits at the HTTP boundary.
        captured = []

        async def capture(route):
            captured.append(route.request.post_data_json)
            print(captured[-1], flush=True)
            await route.fulfill(status=409,
                                content_type='application/json',
                                body='{"detail":"coordinate test intercepted"}')

        await page.route('**/api/edit', capture)
        await page.select_option('#classes', '2')
        for zoom in ['1', '2', '3']:
            await page.select_option('#zoom', zoom)
            await page.wait_for_timeout(300)
            await page.locator('#overlay').evaluate(
                "el => el.scrollIntoView({block:'start',inline:'start'})")
            rect = await page.locator('#overlay').bounding_box()
            size = await page.evaluate('state.size')
            # Use a visible point in every zoom level.
            x, y = 100, 100
            await page.mouse.click(rect['x'] + x * rect['width'] / size[0],
                                   rect['y'] + y * rect['height'] / size[1])
            await page.wait_for_timeout(400)
        assert len(captured) == 3, captured
        for request in captured:
            assert abs(request['points'][0][0] - 100) <= 1 and abs(request['points'][0][1] -
                                                                   100) <= 1, request
            assert request['class_id'] == 2 and request['manual']
        await page.unroute('**/api/edit', capture)
        await page.select_option('#zoom', '1')
        manual_result = None
        if manual:
            # Caller must select a disposable session before enabling this check.
            await page.select_option('#tool', 'brush')
            await page.locator('#overlay').evaluate(
                "el => el.scrollIntoView({block:'start',inline:'start'})")
            rect = await page.locator('#overlay').bounding_box()
            before = await page.evaluate('revision')
            await page.mouse.click(rect['x'] + 100 * rect['width'] / size[0],
                                   rect['y'] + 100 * rect['height'] / size[1])
            await page.wait_for_function('(r) => revision > r && !refreshing', arg=before)
            edited = await page.evaluate('revision')
            assert await page.evaluate("state.actions.at(-1).kind") == 'brush'
            await page.locator('#undo').click()
            await page.wait_for_function('(r) => revision > r && !refreshing', arg=edited)
            assert await page.evaluate("state.actions.at(-1).kind") == 'undo'
            manual_result = {
                'before': before,
                'edited': edited,
                'undone': await page.evaluate('revision'),
                'frame': 20
            }
        await page.screenshot(path=str(output / 'viewer.png'), full_page=True)
        assert not errors, errors
        (output / 'browser-check.json').write_text(
            json.dumps(
                {
                    'errors': errors,
                    'coordinate_requests': captured,
                    'manual_edit_undo': manual_result
                },
                indent=2))
        await browser.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--url', default='http://127.0.0.1:8776')
    p.add_argument('--executable')
    p.add_argument('--output', type=Path, default=Path('agent_runs'))
    p.add_argument('--manual', action='store_true', help='Paint and undo in a disposable session')
    args = p.parse_args()
    asyncio.run(check(args.url, args.executable, args.output, args.manual))
