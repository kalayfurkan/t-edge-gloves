"""Local server for web/sign_recorder.html: serves the page and saves takes into recordings/ (repo root).

    python tools\\sign_server.py              # opens http://127.0.0.1:8770/sign_recorder.html
    python tools\\sign_server.py --no-browser

Only listens on 127.0.0.1. Endpoints:
    GET  /api/list                    -> {"words": {word: [file.csv, ...newest first]}}
    GET  /rec/<word>/<file>           -> a saved .csv / .json
    POST /api/save  {word, name, csv, meta}  -> writes recordings/<word>/<name> (+ .json)
    POST /api/delete {word, name}            -> removes recordings/<word>/<name> (+ .json)
    POST /api/rename {word, name, new_word, new_who} -> relabels a take (CSV data untouched)
    POST /api/classify {word, name}          -> DTW guess for a saved take against every OTHER take
Everything else is served from web/.
"""
import argparse
import json
import pathlib
import re
import sys
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

ROOT = pathlib.Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
REC = ROOT / "recordings"
WORD_RE = re.compile(r"^[\w-]{1,64}$")                 # letters (any language), digits, _ and -
NAME_RE = re.compile(r"^[\w-]{1,64}_\d{8}_\d{6}\.(csv|json)$")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dtw_core as dc  # noqa: E402

DTW_CFG = dc.Config()
_dtw_lock = threading.Lock()
_takes = {}                                            # path -> (mtime, Take); features stay cached per take


def dtw_classify(word, name):
    """The saved take recordings/<word>/<name> against every other take (the same as a held-out test)."""
    with _dtw_lock:
        files = sorted(REC.glob("*/*.csv"))
        live, skipped = {}, []
        for f in files:
            key, mt = str(f.resolve()), f.stat().st_mtime
            if key in _takes and _takes[key][0] == mt:
                live[key] = _takes[key]
                continue
            try:
                live[key] = (mt, dc.load_take(f, word=f.parent.name))
            except Exception as e:                      # e.g. no calibration in the .json
                skipped.append(f"{f.name}: {e}")
        _takes.clear(); _takes.update(live)
        qkey = str((REC / word / name).resolve())
        if qkey not in _takes:
            raise FileNotFoundError(f"{word}/{name} not found or not readable")
        query = _takes[qkey][1]
        templates = [tk for k, (_, tk) in _takes.items() if k != qkey]
        if not templates:
            raise ValueError("no other takes to compare with")
        ranked, margin = dc.classify(query, templates, DTW_CFG)
        own_rank = next((i + 1 for i, (w, _, _) in enumerate(ranked) if w == word), None)
        return {"pred": ranked[0][0], "correct": ranked[0][0] == word, "margin": margin if margin != dc.INF else None,
                "own_rank": own_rank, "ranked": [{"word": w, "score": round(sc, 4), "template": n} for w, sc, n in ranked[:5]],
                "templates": len(templates), "words": len({t.word for t in templates}), "skipped": skipped,
                "config": DTW_CFG.describe()}


def rename_take(word, name, new_word, new_who):
    """New word and/or person for a saved take: renames the CSV + JSON and updates the labels in the JSON.
    The measurements in the CSV are not touched. Returns the new file name."""
    if not (WORD_RE.match(word) and NAME_RE.match(name) and name.endswith(".csv") and WORD_RE.match(new_word)):
        raise ValueError("bad word or file name")
    old = REC / word / name
    if not old.is_file():
        raise FileNotFoundError(f"{word}/{name} not found")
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
        if path == "/api/rename":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                new_name = rename_take(req["word"], req["name"], req["new_word"], req.get("new_who", ""))
                print(f"renamed {req['word']}/{req['name']} -> {req['new_word']}/{new_name}", flush=True)
                return self._json(200, {"ok": True, "word": req["new_word"], "name": new_name})
            except Exception as e:
                return self._json(500, {"error": str(e)})
        if path == "/api/classify":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                word, name = req["word"], req["name"]
                if not WORD_RE.match(word) or not NAME_RE.match(name) or not name.endswith(".csv"):
                    return self._json(400, {"error": "bad word or file name"})
                r = dtw_classify(word, name)
                print(f"dtw {word}/{name}: {r['pred']} ({'ok' if r['correct'] else 'MISS'}"
                      f"{', margin %.2fx' % r['margin'] if r['margin'] else ''})", flush=True)
                return self._json(200, r)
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
