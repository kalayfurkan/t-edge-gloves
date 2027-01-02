"""Cross-check the board-timed USB interval via the production live HTTP route."""
import json
import sys
import threading
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tools"))
import sign_server

data={}
for line in (ROOT/"build/phase4/probe.txt").read_text().splitlines():
    parts=line.split(",")
    if parts[0]=="D":
        data[int(parts[1])]=parts
    if parts[:2]==["E","RESULT"]:
        result=parts
first,n=int(result[3]),int(result[4])
frames=[]
for i in range(first,first+n):
    row=data[i]
    frames.append([int(row[2])-int(data[first][2]),*[int(row[k]) for k in [7,4,3,5,6]],
                   *[round(float(x)*1000) for x in row[11:14]],*[round(float(x)*1e5) for x in row[14:18]]])
tag=json.loads(Path(__file__).with_name("snapshot.json").read_text())["id"]
body=dict(snapshot=tag,cal=[1500000]*5+[1200000]*5,frames=frames,checksum=int(result[6]))
srv=sign_server.ThreadingHTTPServer(("127.0.0.1",0),sign_server.Handler)
threading.Thread(target=srv.serve_forever,daemon=True).start()
try:
    req=urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/api/live",
                               json.dumps(body).encode(),{"Content-Type":"application/json"})
    answer=json.load(urllib.request.urlopen(req,timeout=180))
    assert n==answer["frames"] and frames[-1][0]==int(result[5])
    print("Board",result)
    print("PC",answer)
    assert answer["accepted"]==bool(int(result[8]))
    assert [r["word"] for r in answer["top5"]]==result[11::2]
    score_delta=abs(answer["score"]-float(result[9]))
    prob_delta=max(abs(r["probability"]-float(p)) for r,p in zip(answer["top5"],result[12::2]))
    print("score delta",score_delta,"max top5 probability delta",prob_delta)
    assert score_delta<1e-4 and prob_delta<1e-5
finally:
    srv.shutdown()
    srv.server_close()
