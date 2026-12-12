"""Read a single status snapshot without touching training, models or the GPU."""
import json
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def last_record(path):
    if not path.is_file() or not path.stat().st_size:return {}
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-65536))
        rows=f.read().splitlines()
    for line in reversed(rows):
        try:return json.loads(line)
        except (ValueError,UnicodeDecodeError):continue
    return {}

def snapshot():
    status={}
    total=0
    for name in ('prefix','B','A','C'):
        folder=ROOT/name
        completed=folder/'logs/complete.json'
        row=json.loads(completed.read_text()) if completed.exists() else last_record(folder/'logs/training.jsonl')
        step=row.get('gradient_updates',0)
        total+=max(0,step-(100000 if name in ('A','B') else 0))
        if row:
            status[name]=dict(formal_world_steps=step,complete=completed.exists(),
                              last_message=row.get('timestamp'),evaluated_steps=sorted(int(p.parent.name) for p in (folder/'evaluations').glob('*/default_actor.json')))
    stage=ROOT/'logs/current_stage' 
    return dict(as_of=datetime.now().astimezone().isoformat(),stage=stage.read_text().strip() if stage.exists() else 'historical benchmark',
                confirmed_unique_updates=total,total=800000,branches=status,finished=(ROOT/'logs/complete.json').exists(),
                last_failure=json.loads((ROOT/'logs/failed_stage.json').read_text()) if (ROOT/'logs/failed_stage.json').is_file() else None)
if __name__=='__main__':print(json.dumps(snapshot(),ensure_ascii=False))
