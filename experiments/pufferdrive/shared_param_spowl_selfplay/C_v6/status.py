"""Read milestone status without importing Torch or accessing the simulator."""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
def read(file):
    return json.loads(file.read_text())

def tail(file, lines=1):
    if not file.exists():return []
    with file.open("rb") as f:
        f.seek(max(0, file.stat().st_size-(lines+2)*15000))
        rows=f.read().decode(errors="ignore").splitlines()
    return rows[-lines:]

def status():
    log=ROOT/"logs"
    print(datetime.now().astimezone().isoformat(timespec="seconds"),*tail(log/"current_stage"))
    for route in ("Global","Deadline"):
        p=ROOT/route
        history=tail(p/"logs/training.jsonl",7)
        if not history:continue
        records=[json.loads(row) for row in history if row.endswith("}")]
        if not records:continue
        x,y=records[0],records[-1]
        if y["gradient_updates"]==x["gradient_updates"]:rate=None
        else:rate=round((y["gradient_updates"]-x["gradient_updates"])/(y["train_seconds"]-x["train_seconds"]),2)
        print(route, y["gradient_updates"],"updates",rate,"/s",y["timestamp"],"Q",round(y['metrics']['reward_q_mean'],4),
              "scale",round(y['metrics']['pi_scale'],3),"seconds",round(y["train_seconds"]))
        for f in sorted((p/"evaluations").glob("*/default_actor.json"),key=lambda q:int(q.parent.name)):
            v=read(f)["all_agents"]
            print(" ",f.parent.name, *(v[k] for k in ("n_safe_success","n_reached","n_collision","n_offroad")),
                  round(v["average_speed"],2),"m/s")
    print(*tail(log/"run.log",2),sep="\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--wait-for",type=Path)
    parser.add_argument("--timeout",type=float,default=2400)
    args=parser.parse_args()
    start=time.monotonic()
    if args.wait_for:
        target=ROOT/args.wait_for
        log=ROOT/"logs/run.log"
        while not target.exists() and time.monotonic()-start<args.timeout:
            if log.exists() and time.time()-log.stat().st_mtime>600:break
            if any("CalledProcessError" in s for s in tail(log,3)):break
            time.sleep(15)
    status()
