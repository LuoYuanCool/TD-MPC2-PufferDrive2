from parity import audit,one,A,B,NAMES,TRAFFIC,cases,torch,mp,os,json
import resource
def test(arg):
    split,traffic=arg
    out=A/'parity_cached'/split
    one(traffic,A/'official',split,out,cases)
    def read(path):
        lines=[json.loads(v) for v in path.read_text().splitlines()]
        return [{k:v for k,v in row.items() if k not in ('total_time_s','planning_time_ms')} for row in lines]
    ref=read(audit/split/f'{traffic}.jsonl')
    opt=read(out/f'{traffic}.jsonl')
    assert len(ref)==2 and opt==ref,(arg,[k for k in ref[0] if ref[0][k]!=opt[0][k]])
    return dict(split=split,traffic=traffic,verified=len(ref),max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    os.environ['BB_FAST']='1'
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with mp.get_context('fork').Pool(6) as p:
        result=list(p.imap_unordered(test,[(sp,t) for sp in NAMES for t in TRAFFIC]))
    print('verified',sum(x['verified'] for x in result),'max worker RSS MiB',max(x['max_rss_kib'] for x in result)/1024)
    (B/'official_cache_check.json').write_text(json.dumps(result,indent=2))
