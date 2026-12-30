"""Local server for web/sign_recorder.html: try Fable's model with the glove, or look at the recordings and its guess for each.

    python tools\\sign_server.py              # opens http://127.0.0.1:8771/sign_recorder.html
    python tools\\sign_server.py --no-browser # the server alone, opens nothing

The recordings are the ones in the t-edge-gloves folder (fable_data.RECORDINGS). They are only read: nothing here can save, rename or
delete a recording. New ones are made with the recorder in that folder, which uses port 8770, so both can run at the same time (but the
glove talks to one page at a time). Only listens on 127.0.0.1. Endpoints:
    GET  /api/list                    -> {"words": {word: [file.csv, ...newest first]}}
    GET  /rec/<word>/<file>           -> a saved .csv / .json
    GET  /api/signs                   -> {"signs": {folder: {"name", "video"}}}: the 200 signs of the word browser; null without words/
    GET  /video/<file>.mp4            -> a sign's video from words/
    POST /api/guess {word, name} or {csv} -> {"ranked": [word, ...best first], "learned"}: Fable's model on a recording, or on a take just made
    POST /api/wake {on}               -> starts / stops a Windows search for Bluetooth devices (see wake_bluetooth)
Everything else is served from web/.
"""
import argparse
import base64
import io
import json
import pathlib
import re
import subprocess
import sys
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

ROOT = pathlib.Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
WORDS = ROOT / "words"                                 # the ASL word browser, a git repository of its own; may be missing
SIGNS = WORDS / "data.js"                              # the 200 signs
VIDEOS = WORDS / "media" / "videos"
FOLDER_OF = {"hold_2": "hold"}                         # signs whose recordings folder has another name
WORD_RE = re.compile(r"^[\w-]{1,64}$")                 # letters (any language), digits, _ and -
NAME_RE = re.compile(r"^[\w-]{1,64}_\d{8}_\d{6}\.(csv|json)$")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fable_data import RECORDINGS as REC  # noqa: E402
from fable_guess import FableModel  # noqa: E402

MODEL = FableModel()


def guess(req):
    if "csv" in req:
        return {"ranked": MODEL.guess(io.StringIO(req["csv"])), "learned": False}
    word, name = req["word"], req["name"]
    if not WORD_RE.match(word) or not NAME_RE.match(name) or not name.endswith(".csv"):
        raise ValueError("bad word or file name")
    return {"ranked": MODEL.guess(REC / word / name), "learned": name[-19:-4] in MODEL.learned}


_signs = (None, None)                                   # (time of the file, signs)


def signs():
    """The 200 signs of the word browser: {recordings folder: {"name", "video"}}, or None if words/ is missing."""
    global _signs
    if not SIGNS.is_file():
        return None
    mt = SIGNS.stat().st_mtime
    if _signs[0] != mt:
        t = SIGNS.read_text(encoding="utf-8")
        found = {}
        for s in json.loads(t[t.index("{"):t.rindex("}") + 1])["signs"]:
            folder = re.sub(r"[^\w-]+", "_", s["entryId"]).strip("_")          # this/it -> this_it, as in the page
            video = pathlib.PurePosixPath(s.get("localVideo") or "").name
            found[FOLDER_OF.get(folder, folder)] = {"name": s["entryId"], "video": f"/video/{video}" if video else None}
        _signs = (mt, found)
    return _signs[1]


WAKE_S = 25                                             # seconds a search lasts unless the page stops it
WAKE_PS = f"""
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Devices.Enumeration.DeviceInformation,Windows.System.Devices,ContentType=WindowsRuntime] | Out-Null
$kind = [Windows.Devices.Enumeration.DeviceInformationKind]::AssociationEndpoint
$search = [Windows.Devices.Enumeration.DeviceInformation]::FindAllAsync('System.Devices.Aep.ProtocolId:="{{bb7bb05e-5972-42b5-94fc-76eaa7084d49}}"', [string[]]@(), $kind)
Start-Sleep {WAKE_S}
"""
_wake_lock = threading.Lock()
_wake = None                                            # the running search, a hidden PowerShell


def wake_bluetooth(on):
    """This PC's Bluetooth sometimes stops hearing every device, so the glove is missing from the browser's list. A device search
    by Windows (what Settings > Bluetooth > Add device does) brings it back. The page stops the search once the glove is
    connected, because searching while the glove streams could cost readings. -> is a search running now?"""
    global _wake
    if sys.platform != "win32":
        return False
    with _wake_lock:
        running = _wake is not None and _wake.poll() is None
        if on and not running:
            code = base64.b64encode(WAKE_PS.encode("utf-16-le")).decode("ascii")
            _wake = subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", code], creationflags=subprocess.CREATE_NO_WINDOW,
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif running and not on:
            _wake.kill()
            _wake.wait(5)
        return bool(on)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(WEB), **kw)

    def log_message(self, fmt, *args):                 # keep the console quiet
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except ConnectionError:                         # the page was reloaded or closed before the answer: nobody to tell
            self.close_connection = True

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")   # always serve the current page version
        super().end_headers()

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path == "/api/list":
            words = {}
            for d in sorted(p for p in REC.iterdir() if p.is_dir()):
                words[d.name] = sorted((f.name for f in d.glob("*.csv")), reverse=True)
            return self._json(200, {"words": words})
        if path == "/api/signs":
            return self._json(200, {"signs": signs()})
        if path.startswith("/video/"):
            return self._video(path[7:])
        if path.startswith("/rec/"):
            parts = path[5:].split("/")
            if len(parts) != 2 or not WORD_RE.match(parts[0]) or not NAME_RE.match(parts[1]):
                return self._json(400, {"error": "bad path"})
            f = REC / parts[0] / parts[1]
            if not f.is_file():
                return self._json(404, {"error": "not found"})
            data = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8" if f.suffix == ".csv" else "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        return super().do_GET()

    def _video(self, name):
        f = VIDEOS / name
        if not re.fullmatch(r"[\w-]+\.mp4", name) or not f.is_file():
            return self._json(404, {"error": "not found"})
        data, m = f.read_bytes(), re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        a, b = (int(m[1]), min(int(m[2] or len(data) - 1), len(data) - 1)) if m else (0, len(data) - 1)
        if a > b:
            return self._json(416, {"error": "bad range"})
        self.send_response(206 if m else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        if m:
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
        self.send_header("Content-Length", str(b - a + 1))
        self.end_headers()
        try:
            self.wfile.write(data[a:b + 1])
        except ConnectionError:                         # the page closed the video
            pass

    def do_POST(self):
        todo = {"/api/guess": guess, "/api/wake": lambda req: {"searching": wake_bluetooth(bool(req.get("on", True)))}}.get(urlparse(self.path).path)
        if not todo:
            return self._json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            return self._json(200, todo(json.loads(self.rfile.read(n).decode("utf-8") or "{}")))
        except Exception as e:                          # report, never crash the server
            return self._json(500, {"error": str(e)})


def main():
    ap = argparse.ArgumentParser(description="Try Fable's model with the glove; shows the recordings, read only")
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if not REC.is_dir():
        sys.exit(f"The recordings are not there: {REC}")
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/sign_recorder.html"
    print(f"Try Fable's model: {url}  (recordings, read only: {REC})  Ctrl+C to stop", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
