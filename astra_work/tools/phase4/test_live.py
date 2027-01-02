"""Loopback of the same integer frame ABI used on the device and in the browser."""
from pathlib import Path
import json
import struct
import sys
import threading
import urllib.request
import urllib.error

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tools"))
import sign_server


def run():
    srv=sign_server.ThreadingHTTPServer(("127.0.0.1",0),sign_server.Handler)
    threading.Thread(target=srv.serve_forever,daemon=True).start()
    try:
        snapshot=json.loads(Path(__file__).with_name("snapshot.json").read_text())
        with (ROOT/"build/phase4/cases.bin").open("rb") as f:
            n,*cal=struct.unpack("<i10d",f.read(84))
            rows=[struct.unpack("<13i",f.read(52)) for i in range(n)]
        digest=2166136261
        for row in rows:
            for x in row:
                digest=((digest^x)*16777619)&0xffffffff
        body=dict(snapshot=snapshot["id"],cal=[round(x*1e6) for x in cal],frames=rows,checksum=digest)
        def post(**changes):
            req=urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/api/live",
                                     json.dumps({**body,**changes}).encode(),{"Content-Type":"application/json"})
            return json.load(urllib.request.urlopen(req,timeout=180))
        for bad in (dict(frames=[]),dict(checksum=0),dict(cal=[0]*10)):
            try:
                post(**bad)
                raise AssertionError("Invalid input accepted")
            except urllib.error.HTTPError as e:
                assert e.code==400
        good=post()
        assert good["frames"]==n and good["gallery_size"]==545 and len(good["top5"])==5
        assert good["predicted_word"]=="I_love_you"
        print(good)
        try:
            post(snapshot="outdated")
            raise AssertionError("stale snapshot accepted")
        except urllib.error.HTTPError as e:
            assert e.code==400
    finally:
        srv.shutdown()
        srv.server_close()


if __name__=="__main__":
    run()
