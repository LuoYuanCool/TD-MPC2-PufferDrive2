"""Wait for a real milestone or process error; no access to CUDA."""
from pathlib import Path
import time,sys
log=Path('logs/pipeline.log')
stop=time.monotonic()+int(sys.argv[1])
marker=sys.argv[2]
while True:
    lines=log.read_text().splitlines()
    if any(marker in s for s in lines) or any('Traceback' in s for s in lines[-5:]) or time.monotonic()>stop:break
    time.sleep(15)
print(time.strftime('%F %T'),*lines[-7:],sep='\n')
