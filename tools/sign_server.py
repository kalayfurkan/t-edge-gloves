"""Local server for web/sign_recorder.html: serves the page and saves takes into recordings/ (repo root).

    python tools\\sign_server.py              # opens http://127.0.0.1:8770/sign_recorder.html
    python tools\\sign_server.py --no-browser

Only listens on 127.0.0.1. Endpoints:
    GET  /api/list                    -> {"words": {word: [file.csv, ...newest first]}}
    GET  /rec/<word>/<file>           -> a saved .csv / .json
    POST /api/save  {word, name, csv, meta}  -> writes recordings/<word>/<name> (+ .json)
    POST /api/delete {word, name}            -> removes recordings/<word>/<name> (+ .json)
Everything else is served from web/.
"""
import argparse
import json
import pathlib
import re
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

ROOT = pathlib.Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
REC = ROOT / "recordings"
WORD_RE = re.compile(r"^[\w-]{1,64}$")                 # letters (any language), digits, _ and -
NAME_RE = re.compile(r"^[\w-]{1,64}_\d{8}_\d{6}\.(csv|json)$")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(WEB), **kw)

    def log_message(self, fmt, *args):                 # keep the console quiet except for saves and errors
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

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

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/delete":
            return self._delete()
        if path != "/api/save":
            return self._json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            word, name = req["word"], req["name"]
            if not WORD_RE.match(word) or not NAME_RE.match(name) or not name.endswith(".csv"):
                return self._json(400, {"error": "bad word or file name"})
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
            print(f"deleted {csv_path.relative_to(ROOT)}", flush=True)
            return self._json(200, {"ok": True})
        except Exception as e:
            return self._json(500, {"error": str(e)})


def main():
    ap = argparse.ArgumentParser(description="Serve the sign recorder and save takes to recordings/")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    REC.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/sign_recorder.html"
    print(f"Sign recorder: {url}  (saves to {REC})  Ctrl+C to stop", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
