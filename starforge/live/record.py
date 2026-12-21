# SPDX-License-Identifier: Apache-2.0

"""The deterministic recorder: python -m starforge.live.record <seconds> <out.mp4> [script.json]

Starts its own stage server on a free port and its own headless Chrome pinned to the graphics card the local
settings name ("gpu": part of the adapter's name), drives the page in lockstep through /step at 30 fps, grabs every
1920x1080 frame over the DevTools protocol, encodes it with ffmpeg (from PATH) and writes <out>_sheet.png (8 frames
tiled) beside the video. Chrome's profile lives in the settings' data folder.

script.json: {"cam": "wide", "commands": [{"t": 0.5, "type": "walk_to", "x": 1.5, "y": 0.5}]}
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import shutil
import socket
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import aiohttp
from aiohttp import web
from PIL import Image

from starforge.live.contract import MotionSource
from starforge.live.server import load_config, make_app

FPS = 30
SIZE = (1920, 1080)
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
CAMS = ("wide", "follow", "close", "portrait")


def adapter_flag(adapters: list[tuple[str, int]], want: str) -> str:
    """--use-adapter-luid value "<high>,<low>" (decimal) for the adapter whose description contains want."""
    for description, luid in adapters:
        if want in description:
            return f"{luid >> 32},{luid & 0xFFFFFFFF}"
    raise RuntimeError(f"no display adapter matching {want!r} among {[d for d, _ in adapters]}")


def read_adapters() -> list[tuple[str, int]]:
    """(Description, AdapterLuid) of every adapter DirectX lists in the registry (read only; the LUID changes at boot)."""
    import winreg

    out = []
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\DirectX") as root:
        for i in range(winreg.QueryInfoKey(root)[0]):
            with winreg.OpenKey(root, winreg.EnumKey(root, i)) as key:
                try:
                    out.append((str(winreg.QueryValueEx(key, "Description")[0]),
                                int(winreg.QueryValueEx(key, "AdapterLuid")[0])))
                except OSError:
                    pass
    return out


def parse_script(data: dict | None) -> tuple[str, list[dict]]:
    """(camera name, commands sorted by time) from a script's JSON; no script means the wide camera, no commands."""
    data = data or {}
    cam = data.get("cam", "wide")
    if cam not in CAMS:
        raise ValueError(f"cam must be one of {CAMS}, got {cam!r}")
    commands = sorted(data.get("commands", []), key=lambda c: float(c["t"]))
    for c in commands:
        if "type" not in c:
            raise ValueError(f"command without a type: {c}")
    return cam, commands


def sheet(frames: list[bytes], out: Path, width: int = 960) -> None:
    """Eight frames spread over the clip, tiled two across."""
    picks = [frames[round(i * (len(frames) - 1) / 7)] for i in range(8)] if len(frames) >= 8 else frames
    tiles = [Image.open(io.BytesIO(f)).convert("RGB") for f in picks]
    h = round(tiles[0].height * width / tiles[0].width)
    img = Image.new("RGB", (2 * width, h * ((len(tiles) + 1) // 2)))
    for i, t in enumerate(tiles):
        img.paste(t.resize((width, h), Image.LANCZOS), ((i % 2) * width, (i // 2) * h))
    img.save(out)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Server(threading.Thread):
    """The stage server on its own event loop in a daemon thread."""

    def __init__(self, avatar: Path, port: int, look: Path | None = None,
                 factory: Callable[[], MotionSource] | None = None) -> None:
        super().__init__(daemon=True)
        self.factory = factory
        self.avatar, self.port, self.look, self.ready = avatar, port, look, threading.Event()

    def run(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.runner = web.AppRunner(make_app(self.avatar, factory=self.factory, tick=False, look=self.look))
        self.loop.run_until_complete(self.runner.setup())
        self.loop.run_until_complete(web.TCPSite(self.runner, "127.0.0.1", self.port).start())
        self.ready.set()
        try:
            self.loop.run_forever()
        finally:
            self.loop.close()

    def stop(self) -> None:
        asyncio.run_coroutine_threadsafe(self.runner.cleanup(), self.loop).result(10)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.join(10)


class _Cdp:
    """Minimal DevTools client: one page session."""

    def __init__(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        self.ws, self.n, self.log = ws, 0, []

    async def call(self, method: str, **params) -> dict:
        self.n += 1
        await self.ws.send_json({"id": self.n, "method": method, "params": params})
        while True:
            msg = await self.ws.receive_json()
            if msg.get("method") in ("Runtime.exceptionThrown", "Runtime.consoleAPICalled"):
                self.log.append(f"{msg['method']}: {json.dumps(msg['params'])[:600]}")
            if msg.get("id") == self.n:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg["result"]

    async def eval(self, expr: str):
        r = await self.call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(f"page error in {expr!r}: {r['exceptionDetails']}")
        return r["result"].get("value")


async def _drive(debug_port: int, url: str, seconds: float, commands: list[dict], ffmpeg: subprocess.Popen,
                 gpu: str) -> list[bytes]:
    async with aiohttp.ClientSession() as http:
        for _ in range(100):  # Chrome takes a moment to open its DevTools port
            try:
                async with http.get(f"http://127.0.0.1:{debug_port}/json/version") as r:
                    browser_ws = (await r.json())["webSocketDebuggerUrl"]
                break
            except aiohttp.ClientError:
                await asyncio.sleep(0.1)
        async with http.ws_connect(browser_ws, max_msg_size=0) as bws:
            browser = _Cdp(bws)
            try:
                target = (await browser.call("Target.createTarget", url="about:blank"))["targetId"]
                async with http.ws_connect(f"ws://127.0.0.1:{debug_port}/devtools/page/{target}", max_msg_size=0) as pws:
                    page = _Cdp(pws)
                    await page.call("Runtime.enable")
                    await page.call("Emulation.setDeviceMetricsOverride", width=SIZE[0], height=SIZE[1],
                                    deviceScaleFactor=1, mobile=False)
                    await page.call("Page.navigate", url=url)
                    for _ in range(1200):
                        if await page.eval("!!(window.stage && window.stage.ready)"):
                            break
                        if any("exceptionThrown" in m or '"type": "error"' in m for m in page.log):
                            raise RuntimeError("the page failed:\n" + "\n".join(page.log))
                        await asyncio.sleep(0.1)
                    else:
                        raise RuntimeError("the page did not become ready in 120 s:\n" + "\n".join(page.log))
                    renderer = await page.eval("window.stage.renderer")
                    print(f"renderer: {renderer}", flush=True)
                    if gpu not in renderer:
                        raise RuntimeError(f"refusing to draw on {renderer!r}: not the {gpu}")
                    frames, todo = [], list(commands)
                    for i in range(round(seconds * FPS)):
                        while todo and float(todo[0]["t"]) <= i / FPS:
                            cmd = {k: v for k, v in todo.pop(0).items() if k != "t"}
                            await page.eval(f"window.stage.send({json.dumps(cmd)})")
                        await asyncio.wait_for(page.eval(f"window.stage.step({1 / FPS})"), 30)  # the server may have failed
                        shot = await page.call("Page.captureScreenshot", format="png",
                                               optimizeForSpeed=True)  # the same pixels in a third of the time
                        png = base64.b64decode(shot["data"])
                        ffmpeg.stdin.write(png)
                        frames.append(png)
                    print(f"frame time: {await page.eval('window.stage.bench(120)'):.2f} ms "
                          f"(1920x1080, simulate + render, GPU waited for)", flush=True)
                    await page.eval("window.stage.finish()")
                    return frames
            finally:
                try:
                    await asyncio.wait_for(browser.call("Browser.close"), 5)
                except (asyncio.TimeoutError, aiohttp.ClientError, RuntimeError, ConnectionError, TypeError, ValueError):
                    pass


def record(seconds: float, out: Path, script: dict | None = None, *, cfg: dict | None = None,
           factory: Callable[[], MotionSource] | None = None, look: Path | None = None,
           profile: Path | None = None) -> None:
    """Records seconds of the stage to out (mp4) and out's sheet; stops its server and Chrome whatever happens."""
    cam, commands = parse_script(script)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_config() if cfg is None else cfg
    adapter = adapter_flag(read_adapters(), cfg["gpu"])
    encoder = shutil.which("ffmpeg")
    if encoder is None:
        raise RuntimeError("ffmpeg is not on PATH")
    server = _Server(Path(cfg["avatar"]), _free_port(), look or Path(cfg["data"]) / "look.json", factory)
    server.start()
    server.ready.wait(30)
    debug_port = _free_port()
    profile = profile or Path(cfg["data"]) / "chrome_profile"
    chrome = subprocess.Popen([
        str(CHROME), "--headless=new", "--enable-gpu", f"--use-adapter-luid={adapter}",
        f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check", "--disable-extensions",
        "--disable-background-networking", "--disable-component-update", "--disable-sync",
        "--force-device-scale-factor=1", f"--window-size={SIZE[0]},{SIZE[1]}", "--hide-scrollbars",
        "--mute-audio", f"--remote-debugging-port={debug_port}", "about:blank",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ffmpeg = subprocess.Popen([
        encoder, "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-i", "-",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "medium", "-crf", "16",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1",
        "-color_range", "tv", "-threads", "4", str(out),
    ], stdin=subprocess.PIPE)
    print(f"server :{server.port}, chrome pid {chrome.pid}, ffmpeg pid {ffmpeg.pid}", flush=True)
    try:
        url = f"http://127.0.0.1:{server.port}/?mode=step&cam={cam}"
        frames = asyncio.run(_drive(debug_port, url, seconds, commands, ffmpeg, cfg["gpu"]))
        ffmpeg.stdin.close()
        if ffmpeg.wait(120) != 0:
            raise RuntimeError("ffmpeg failed")
        sheet(frames, out.with_name(out.stem + "_sheet.png"))
        print(f"wrote {out} ({len(frames)} frames)", flush=True)
    finally:
        if not ffmpeg.stdin.closed:
            ffmpeg.stdin.close()
        for proc in (chrome, ffmpeg):
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()  # our own child, by the handle we started it with
                proc.wait(10)
        server.stop()


def main(argv: list[str]) -> None:
    if len(argv) not in (2, 3):
        sys.exit("usage: python -m starforge.live.record <seconds> <out.mp4> [script.json]")
    script = json.loads(Path(argv[2]).read_text(encoding="utf-8")) if len(argv) == 3 else None
    record(float(argv[0]), Path(argv[1]), script)


if __name__ == "__main__":
    main(sys.argv[1:])
