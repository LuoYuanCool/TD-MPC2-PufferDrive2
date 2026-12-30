# Score exactly the same action tapes and continuations across late checkpoints.
from diag19 import sim,torch,run,ROOT
sim.enforce_strict_fp32(sim.EVAL_SEED,label='late matched')
torch.set_num_threads(1)
sim.device='cpu'
for a in ['H','C0','C1']:
    for b in ['H','C0','C1']:
        if not (ROOT/f'diag/{a}/350000_from{b}.csv').exists():run(a,350000,b,350000,'from'+b)
