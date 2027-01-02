"""Local server for web/sign_recorder.html: serves the page and saves takes into recordings/ (repo root).

    python tools\\sign_server.py              # opens http://127.0.0.1:8770/sign_recorder.html and the word browser (words/, port 8000)
    python tools\\sign_server.py --no-words   # the recorder alone
    python tools\\sign_server.py --no-browser # the recorder's server alone, opens nothing

Only listens on 127.0.0.1. Endpoints:
    GET  /api/list                    -> {"words": {word: [file.csv, ...newest first]}}
    GET  /rec/<word>/<file>           -> a saved .csv / .json
    GET  /api/signs                   -> {"signs": {folder: {"name", "video"}}}: the 200 signs of the word browser; null without words/
    GET  /video/<file>.mp4            -> a sign's video from words/
    POST /api/classify {word, name}   -> frozen prediction, top five and rejection for a saved CSV
    POST /api/save  {word, name, csv, meta}  -> writes recordings/<word>/<name> (+ .json)
    POST /api/delete {word, name}            -> removes recordings/<word>/<name> (+ .json)
    POST /api/rename {word, name, new_word, new_who} -> relabels a take (CSV data untouched)
    POST /api/wake {on}                      -> starts / stops a Windows search for Bluetooth devices (see wake_bluetooth)
Only the 200 signs can be saved or used as a new name (any word if words/ is missing).
Everything else is served from web/.
"""
import argparse
import base64
import json
import pathlib
import re
import socket
import subprocess
import sys
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

ROOT = pathlib.Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
REC = ROOT / "recordings" if (ROOT / "recordings").is_dir() else ROOT.parent / "recordings"
WORDS = (ROOT / "words" if (ROOT / "words").is_dir() else ROOT.parent / "words") / "server.py"                  # the ASL word browser, a git repository of its own; may be missing
WORDS_PORT = 8000                                      # its shortlist is saved per address, so this must stay the same
SIGNS = WORDS.parent / "data.js"                       # the 200 signs
VIDEOS = WORDS.parent / "media" / "videos"
FOLDER_OF = {"hold_2": "hold"}                         # signs whose recordings folder has another name
WORD_RE = re.compile(r"^[\w-]{1,64}$")                 # letters (any language), digits, _ and -
NAME_RE = re.compile(r"^[\w-]{1,64}_\d{8}_\d{6}\.(csv|json)$")

_signs = (None, None)                                   # (time of the file, signs)

_recognition_lock = threading.Lock()


def recognizer(server):
    # Lazy import keeps saving and playback available without a compiler.
    with _recognition_lock:
        if not hasattr(server, "recorder_model"):
            if __package__:
                from .phase3.live import Recorder
            else:
                from phase3.live import Recorder
            server.recorder_model = Recorder(REC)
        return server.recorder_model


def warm_recognition(server):
    try:
        recognizer(server).warm()
        print("Recognition ready.", flush=True)
        if __package__:
            from .phase4.stream import deployment, encoder
        else:
            from phase4.stream import deployment, encoder
        rec = recognizer(server)
        encoder()
        with rec.lock:
            tag, _ = deployment(rec)
        print(f"Live comparison ready ({tag}).", flush=True)
    except Exception as e:
        print(f"Recognition unavailable: {e}", flush=True)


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


def check_sign(word):
    known = signs()
    if known is not None and word not in known:
        raise ValueError(f'"{word}" is not one of the {len(known)} signs in the word browser')


def rename_take(word, name, new_word, new_who):
    """New word and/or person for a saved take: renames the CSV + JSON and updates the labels in the JSON.
    The measurements in the CSV are not touched. Returns the new file name."""
    if not (WORD_RE.match(word) and NAME_RE.match(name) and name.endswith(".csv") and WORD_RE.match(new_word)):
        raise ValueError("bad word or file name")
    old = REC / word / name
    if not old.is_file():
        raise FileNotFoundError(f"{word}/{name} not found")
    if new_word != word:
        check_sign(new_word)
    stamp = name[-19:-4]                                    # YYYYMMDD_HHMMSS
    new_name = f"{new_word}_{new_who}_{stamp}.csv" if new_who else f"{new_word}_{stamp}.csv"
    if not NAME_RE.match(new_name):
        raise ValueError("bad or too long name")
    new = REC / new_word / new_name
    if new == old:
        return new_name
    if new.exists() and not new.samefile(old):
        raise FileExistsError(f"{new_word}/{new_name} already exists")
    new.parent.mkdir(exist_ok=True)
    old.rename(new)
    js = old.with_suffix(".json")
    if js.is_file():
        meta = json.loads(js.read_text(encoding="utf-8"))
        meta["word"] = new_word
        if new_who:
            meta["who"] = new_who
        js.rename(new.with_suffix(".json"))
        new.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if old.parent != new.parent and not any(old.parent.iterdir()):
        old.parent.rmdir()
    return new_name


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

    def log_message(self, fmt, *args):                 # keep the console quiet except for saves and errors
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
            if REC.exists():
                for d in sorted(p for p in REC.iterdir() if p.is_dir()):
                    words[d.name] = sorted((f.name for f in d.glob("*.csv")), reverse=True)
            return self._json(200, {"words": words, "folder": str(REC)})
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
        path = urlparse(self.path).path
        if path == "/api/live":
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 100000:
                    raise ValueError("Expected a bounded live capture")
                if __package__:
                    from .phase4.stream import classify
                else:
                    from phase4.stream import classify
                return self._json(200, classify(recognizer(self.server), json.loads(self.rfile.read(size))))
            except (ValueError, TypeError, ArithmeticError) as e:
                return self._json(400, {"error": str(e)})
            except Exception as e:
                print("Live recognition:", e, flush=True)
                return self._json(503, {"error": "Live model unavailable"})
        if path == "/api/classify":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 4096:
                    return self._json(400, {"error": "Expected a saved take"})
                req = json.loads(self.rfile.read(n))
                if not isinstance(req, dict):
                    raise ValueError("Expected a word and CSV name")
                word, name = req.get("word"), req.get("name")
                if not (isinstance(word, str) and WORD_RE.fullmatch(word)
                        and isinstance(name, str) and NAME_RE.fullmatch(name) and name.endswith(".csv")):
                    raise ValueError("Invalid word or CSV name")
                return self._json(200, recognizer(self.server).classify(word, name))
            except FileNotFoundError as e:
                return self._json(404, {"error": str(e)})
            except ValueError as e:
                return self._json(400, {"error": str(e)})
            except Exception as e:
                print(f"Prediction failed: {e}", flush=True)
                return self._json(503, {"error": "Recognition unavailable"})
        if path == "/api/delete":
            return self._delete()
        if path == "/api/wake":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
                return self._json(200, {"searching": wake_bluetooth(bool(req.get("on", True)))})
            except Exception as e:
                return self._json(500, {"error": str(e)})
        if path == "/api/rename":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                new_name = rename_take(req["word"], req["name"], req["new_word"], req.get("new_who", ""))
                print(f"renamed {req['word']}/{req['name']} -> {req['new_word']}/{new_name}", flush=True)
                return self._json(200, {"ok": True, "word": req["new_word"], "name": new_name})
            except Exception as e:
                return self._json(500, {"error": str(e)})
        if path != "/api/save":
            return self._json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            word, name = req["word"], req["name"]
            if not WORD_RE.match(word) or not NAME_RE.match(name) or not name.endswith(".csv"):
                return self._json(400, {"error": "bad word or file name"})
            check_sign(word)
            d = REC / word
            d.mkdir(parents=True, exist_ok=True)
            csv_path = d / name
            if csv_path.exists():
                return self._json(409, {"error": "file exists"})
            csv_path.write_text(req["csv"], encoding="utf-8", newline="\n")
            csv_path.with_suffix(".json").write_text(json.dumps(req.get("meta", {}), indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"saved {csv_path.relative_to(ROOT)}", flush=True)
            return self._json(200, {"ok": True, "path": str(csv_path.relative_to(ROOT))})
        except Exception as e:                          # report, never crash the server
            return self._json(500, {"error": str(e)})

    def _delete(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            word, name = req["word"], req["name"]
            if not WORD_RE.match(word) or not NAME_RE.match(name) or not name.endswith(".csv"):
                return self._json(400, {"error": "bad word or file name"})
            csv_path = REC / word / name
            if not csv_path.is_file():
                return self._json(404, {"error": "not found"})
            csv_path.unlink()
            csv_path.with_suffix(".json").unlink(missing_ok=True)
            if not any(csv_path.parent.iterdir()):      # last take of the word: drop the empty folder too
                csv_path.parent.rmdir()
            print(f"deleted {csv_path.relative_to(ROOT)}", flush=True)
            return self._json(200, {"ok": True})
        except Exception as e:
            return self._json(500, {"error": str(e)})


def start_words():
    """Starts the word browser next to the recorder, in the same window. -> (its address or None, process or None)"""
    if not WORDS.is_file():
        return None, None
    url = f"http://127.0.0.1:{WORDS_PORT}/"
    with socket.socket() as s:                          # already running? Windows would let a second one take the same port
        s.settimeout(1)
        if s.connect_ex(("127.0.0.1", WORDS_PORT)) == 0:
            return url, None
    p = subprocess.Popen([sys.executable, str(WORDS), "--port", str(WORDS_PORT)], cwd=WORDS.parent)
    for _ in range(50):                                 # ready before the browser asks for the page
        with socket.socket() as s:
            s.settimeout(.2)
            if s.connect_ex(("127.0.0.1", WORDS_PORT)) == 0:
                return url, p
        if p.poll() is not None:
            break
    print("The word browser did not start; the recorder works without it.", flush=True)
    return None, p


def main():
    ap = argparse.ArgumentParser(description="Serve the sign recorder and save takes to recordings/")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-words", action="store_true", help="do not start the word browser")
    a = ap.parse_args()
    REC.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    threading.Thread(target=warm_recognition, args=(srv,), daemon=True).start()
    url = f"http://127.0.0.1:{a.port}/sign_recorder.html"
    print(f"Sign recorder: {url}  (saves to {REC})  Ctrl+C to stop", flush=True)
    words = None
    if not a.no_browser:
        words_url, words = (None, None) if a.no_words else start_words()
        if words_url:
            webbrowser.open(words_url)
        webbrowser.open(url)                            # last, so the recorder is in front
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if words and words.poll() is None:
            words.terminate()


if __name__ == "__main__":
    main()
