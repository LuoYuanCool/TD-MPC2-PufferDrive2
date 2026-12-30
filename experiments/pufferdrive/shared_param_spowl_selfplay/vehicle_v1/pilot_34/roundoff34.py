from sim34 import *
import bank34
def main():
    p=J/'archive/fp32_8652'
    st=torch.load(p/'roll_1.pt',weights_only=False,map_location='cpu',mmap=True)
    assert st['k']==8652 and st['run']==RUN
    pi,_=get_actor(8000)
    pi.load_state_dict({key:st['model']['_encoder.state.'+key[2:] if key.startswith('e.') else '_pi.'+key[5:]] for key in pi.state_dict()})
    assert digest(pi)==st['actor']
    K=torch.tensor(np.memmap(J/'logs/K.f32',dtype='f',mode='r',shape=(8652,2,517,2))[-1])
    assert torch.equal(K[1],pi.head.K)
    rows=st['memory']['gate']['refs']['x']
    with torch.no_grad():
        X,post=pi.parts(rows)
        pi.head.K.copy_(K[0]);before=pi(rows)
        u,v=before,post[:,:2]
        delta=K[1]-K[0]
        err=((v-u)-X@delta).abs()
        tol=2.e-5+16*torch.finfo(torch.float32).eps*(X.abs()@(K[0].abs()+K[1].abs())+u.abs()+v.abs())
        oracle=(X.double()@K[1].double()-X.double()@K[0].double())-X.double()@delta.double()
        ratio=err/tol
        missing=((v-u)-2*X@delta).abs()/tol
        d=dict(run=RUN,k=st['k'],K=float(K[1].norm()),absolute=float(err.max()),ratio=float(ratio.max()),double=float(oracle.abs().max()),
            duplicate_probe_ratio=float(missing.max()),next_cursor=st['global_cursor'],last_frame=st['memory']['order']['frame'],actor=st['actor'])
        assert d['ratio']<1<d['duplicate_probe_ratio'] and d['double']<1.e-10
        print('FP32 recovery',d)
        atom(p/'readback.json',d,True)
if __name__=='__main__':main()
