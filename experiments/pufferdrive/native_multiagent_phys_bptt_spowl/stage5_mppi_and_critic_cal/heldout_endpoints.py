import numpy as np
import torch
from base import OUT,load_models,save
from terminal_audit import mean,predict_prefix
from values import head_values,statistics
from replay4 import history_np

@torch.no_grad()
def main():
    a,net=load_models(True)
    torch.set_float32_matmul_precision('high')
    fields=[]
    for f in sorted((OUT/'data/onpolicy/val_det').glob('*.npz')):
        with np.load(f) as d:
            obs,act,event,length,done=[d[k] for k in ('obs','action','event','length','terminated')]
            rows=[(i,t) for i,n in enumerate(length) for t in range(n-3)]
            for start in range(0,len(rows),128):
                i,t=np.asarray(rows[start:start+128]).T
                p=np.maximum(t-1,0);old=obs[i,p];current=obs[i,t]
                prev=np.where((t>0)[:,None],act[i,p],0)
                hist,mask=history_np(old,current,prev,t>0)
                def tensor(v):return torch.as_tensor(v,device=a.device)
                true_z=a.model.encode(tensor(obs[i,t+3]),None)
                ref=head_values(a,true_z,mean(a,true_z)).cpu().numpy()
                seq=tensor(act[i[:,None],t[:,None]+np.arange(3)])
                args=list(map(tensor,(current,hist,mask,prev)))+[seq]
                preds=[predict_prefix(a,net,k,*args)[1] for k in ('P0','P1')]
                risk=np.array([(event[l,j+3:min(length[l],j+6)]==1).any() for l,j in zip(i,t)])
                fields.append(np.column_stack((ref,*preds,done[i,length[i]-1],risk)))
    fields=np.concatenate(fields)
    report={}
    for label,ix in [('all',np.ones(len(fields),bool)),('goal',fields[:,6]==1),('timeout',fields[:,6]==0),('pre_collision',fields[:,7]==1)]:
        report[label]={}
        f=fields[ix]
        for j,k in enumerate(('reward','cost')):
            p0=statistics(f[:,2+j],f[:,j]);p1=statistics(f[:,4+j],f[:,j])
            report[label][k]=dict(P0=p0,P1=p1,mae_reduction=p0['mae']-p1['mae'] if p0 and p1 else None)
    save(OUT/'results/cal_val_input_drift.json',report)

if __name__=='__main__':main()

