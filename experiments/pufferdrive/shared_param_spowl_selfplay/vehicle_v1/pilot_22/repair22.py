from audit22 import *
d=Path('evidence/repair1')
assert H(d/'preregistration.json')==Path('preregistration.sha').read_text()==H('preregistration.json')
p=J(d/'preregistration.json');assert p['hashes']['pilot22.py']==H(d/'pilot22.py')
p['hashes']['pilot22.py']=H('pilot22.py')
save('evidence/repair1/migration.json',dict(restart='E@102000',attempt=102017,reason='match the last rounding of the existing capped prehook in functional Adam preview; unchanged actual merge, cap, thresholds, seeds and selection',parent=H(d/'preregistration.json'),changed=['hashes.pilot22.py']))
save('preregistration.json',p)
q=J('preregistration.json');q['hashes']['pilot22.py']=H(d/'pilot22.py');assert q==J(d/'preregistration.json')
Path('preregistration.sha').write_text(H('preregistration.json'))
