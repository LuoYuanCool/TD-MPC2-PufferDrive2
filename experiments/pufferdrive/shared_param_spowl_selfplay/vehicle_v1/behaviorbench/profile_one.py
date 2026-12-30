from evaluate import *
import cProfile,pstats
import sys
tt=sys.argv[1]; i=int(sys.argv[2])
os.environ['BB_FAST']='1'
torch.set_num_threads(1);torch.set_num_interop_threads(1)
dest=A/'cache'/f'profile_{tt}_{os.getpid()}'
pr=cProfile.Profile()
pr.enable()
one(tt,A/'official','pufferinter',dest,[i])
pr.disable()
pr.dump_stats(A/'cache'/f'{tt}.pstats')
