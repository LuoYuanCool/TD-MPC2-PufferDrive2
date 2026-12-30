from audit22 import *
d=Path('evidence/repair2')
assert H(d/'preregistration.json')==Path('preregistration.sha').read_text()==H('preregistration.json')
p=J(d/'preregistration.json');assert p['hashes']['pilot22.py']==H(d/'pilot22.py')
p['hashes']['pilot22.py']=H('pilot22.py')
save('evidence/repair2/migration.json',dict(restart='E@102000',attempt=102017,reason='match live requires_grad attribute on copied candidate tensors inside no_grad, measured on physical.partner_encoder.0.weight; unchanged actual merge, cap, thresholds, seeds and selection',parent=H(d/'preregistration.json'),changed=['hashes.pilot22.py']))
save('preregistration.json',p)
q=J('preregistration.json');q['hashes']['pilot22.py']=H(d/'pilot22.py');assert q==J(d/'preregistration.json')
Path('preregistration.sha').write_text(H('preregistration.json'))
