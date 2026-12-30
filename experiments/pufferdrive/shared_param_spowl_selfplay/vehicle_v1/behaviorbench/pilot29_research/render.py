"""Render the SSH research folder to one self-contained report. No web assets."""
import json,html,markdown
from pathlib import Path
Z=Path(__file__).resolve().parent
diag=json.loads((Z/'diagnosis.json').read_text())
study=json.loads((Z/'study.json').read_text())
pages={'README':'方案与验收','evidence':'实测依据','papers':'相关研究','protocol':'实现细节'}
names={'idm':'IDM','expert':'Expert','smart':'SMART','ppo':'PPO','conditioned_caut':'Cautious','conditioned_normal':'Normal','conditioned_aggr':'Aggressive','conditioned_mix':'Mix'}
def bar(n):
    return f'<div class="track"><span style="width:{n:.3f}%"></span><b>{n:.2f}</b></div>'
def control(sp):
    r=diag[sp]
    q=study['official_targets_for_planning_only'][sp]
    return f'''<form data-anchor="{r["score"]}" data-p="{r["pass_rate"]*100}" data-q="{r["quality"]}" data-gp="{q["gate"]*100}" data-gq="{q["quality"]}">
        <h3>{sp}</h3><div class="headnum"><output>{r["score"]:.2f}</output><small>当前实测</small></div>
        <label>通过率 <b>{100*r["pass_rate"]:.3f}%</b><input type="range" min="0" max="100" step="any" value="{100*r["pass_rate"]}"></label>
        <label>通过后的质量分 <b>{r["quality"]:.2f}</b><input type="range" min="0" max="100" step="any" value="{r["quality"]}"></label>
        <button type="button">实测值</button> <button type="button">一期目标</button></form>'''
style='''*{box-sizing:border-box}html{scroll-padding-top:5rem}body{--ink:#102c3b;--accent:#087269;--orange:#ab4c19;color:var(--ink);background:#f2f5f4;font:16px/1.8 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;margin:0;font-variant-numeric:tabular-nums}header{background:#102c3b;color:white;padding:42px max(5%,calc(50% - 530px)) 48px}header p{color:#d0ebe4;margin:0;max-width:46em}header b{color:#7be1ca;letter-spacing:.12em;font-size:13px}a{color:#00695f;text-underline-offset:.22em}nav{position:sticky;top:0;background:#fff;z-index:2;text-align:center;box-shadow:0 2px 8px #173d4310;overflow:auto;white-space:nowrap;padding:12px}nav a{margin:0 12px;text-decoration:none;font-size:.93rem;font-weight:bold}main{width:min(1060px,95%);margin:24px auto}article{background:white;border:1px solid #dde5e1;border-radius:12px;margin:24px 0;padding:clamp(15px,4vw,46px);overflow-wrap:anywhere}h1,h2,h3{line-height:1.35;text-wrap:balance}h1{font-size:clamp(24px,3.5vw,36px);margin:.35em 0 .55em}h2{margin-top:1.9em;padding-top:.7em;border-top:2px solid #dce6e2;font-size:1.38rem}h3{font-size:1.12rem}li+li{margin-top:9px}strong{color:#065d55}code{background:#eef5f2;padding:2px 5px;border-radius:4px;font-size:.88em;white-space:normal}pre{padding:14px;background:#eef5f2;overflow:auto}pre code{white-space:pre;padding:0}.scroller{overflow-x:auto;margin:22px 0}table{border-collapse:collapse;font-size:14px;width:100%;min-width:610px}td,th{vertical-align:top;padding:10px 12px;border-bottom:1px solid #dce6e2}th{background:#e6f1ed;text-align:left}td:first-child{font-weight:bold;min-width:110px}tbody tr:nth-child(even){background:#fafcfb}.panel{display:grid;grid-template-columns:1fr 1fr;gap:18px}.headnum output{font-size:34px;font-weight:750;letter-spacing:-.03em}.headnum small{font-size:.89rem;margin-left:15px}form{background:#f1f7f5;border-radius:8px;padding:20px}form h3{margin:0}label{display:block;margin:10px 0}label b{float:right}input[type=range]{accent-color:var(--accent);display:block;width:100%}button{cursor:pointer;background:white;border:1px solid #a8c4bb;color:var(--accent);border-radius:5px;padding:.6em 1em}button:hover{background:#dbf1e9}.chart{display:grid;grid-template-columns:104px 1fr 1fr;align-items:center;gap:7px 14px;font-size:.9em}.track{position:relative;height:27px;background:#f1f5f3;border-radius:3px}.track span{display:block;height:100%;background:#87d4bf}.track:nth-child(3n) span{background:#a1c7de}.track b{position:absolute;right:7px;top:1px}.kicker{font-size:13px;letter-spacing:.07em;color:#617571}.note{font-size:.9em;color:#526c77}@media(max-width:680px){.panel{grid-template-columns:1fr}.chart{grid-template-columns:82px 1fr 1fr;font-size:.75em;gap:4px}.track{height:24px}body{font-size:15px}}@media print{body{background:white;font-size:10pt}nav,button,input{display:none!important}header,header p,header b{background:white;color:#152d3e}article{border:none;break-before:page;margin:0;padding:0}.scroller{overflow:visible}table{min-width:0;font-size:9pt}tr{break-inside:avoid}h2,h3{break-after:avoid}a{text-decoration:none}}'''
js='''document.querySelectorAll("form").forEach(form=>{
const [p,q]=form.querySelectorAll("input"),[a,b]=form.querySelectorAll("label b"),[reset,target]=form.querySelectorAll("button"),s=form.dataset;
function update(){
 const n=Number(p.value)*Number(q.value)/100,d=n-Number(s.anchor);
 a.textContent=Number(p.value).toFixed(3)+"%";b.textContent=Number(q.value).toFixed(2);
 form.querySelector("output").textContent=n.toFixed(2);
 form.querySelector("small").textContent=Math.abs(d)<.005?"与基线同分":"情景差值 "+(d>0?"+":"")+d.toFixed(2);
}
reset.onclick=()=>{p.value=s.p;q.value=s.q;update()};
target.onclick=()=>{p.value=s.gp;q.value=s.gq;update()};
p.oninput=q.oninput=update;
});'''
tabs='<a href="#top">实测概览</a>'+''.join(f'<a href="#{k}">{n}</a>' for k,n in pages.items())
chunks=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Pilot29 · BehaviorBench 后训练研究</title><style>',style,'</style><body><header id="top"><b>TD-MPC2　/　SUPERMIMIC　　·　　PILOT29　130K</b><h1>BehaviorBench 提分研究</h1><p>在 16,000 次正式评测中定位失败，再用两批训练地图检验重试策略。以下成绩来自原始基座，新方案尚未训练。</p></header><nav>',tabs,'</nav><main><article><h1>同一策略遇到不同周车</h1><p>每一列中，八种交通使用相同的 1,000 个场景与主车组合。条形长度按满分 100 绘制。</p><div class="chart"><strong>周车</strong><b>Interactive1k</b><b>Random1k</b>']
splits=['Interactive1k','Random1k']
for t in sorted(names,key=lambda t:diag[splits[0]]['traffic'][t]['score']):
    chunks.append('<span>'+names[t]+'</span>'+''.join(bar(diag[sp]['traffic'][t]['score']) for sp in splits))
chunks.extend(['</div><h2>需要多高的通过率与轨迹质量</h2><p>拖动任一滑块查看通过率乘以通过场次质量分的结果。目标按工程假设设定，未测得训练增益。</p><div class="panel">',*(control(sp) for sp in splits),'</div><p class="note">通过条件为到达目标、无主责碰撞、无出界。通过后的质量分由 20% 舒适度、50% 车道方向对齐及 30% 居中组成。</p></article>'])
for i,(slug,heading) in enumerate(pages.items(),1):
    raw=(Z/(slug+'.md')).read_text()
    raw=raw.replace('[单页研究报告](report.html)汇总本方案、诊断和论文，含可调整的分数计算。','')
    body=markdown.markdown(raw,extensions=['tables','fenced_code'])
    for page in pages:body=body.replace('href="'+page+'.md"','href="#'+page+'"')
    body=body.replace('<table>','<div class="scroller"><table>').replace('</table>','</table></div>')
    chunks.extend([f'<article id="{slug}"><div class="kicker">0{i}　/　{heading}</div>',body,'</article>'])
chunks.extend(['</main><script>',js,'</script></body></html>'])
(Z/'report.html').write_text(''.join(chunks))

