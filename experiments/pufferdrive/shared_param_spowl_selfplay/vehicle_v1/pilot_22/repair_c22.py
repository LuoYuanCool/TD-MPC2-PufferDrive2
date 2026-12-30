from audit22 import *
d=Path('evidence/repair3')
assert H(d/'preregistration.json')==Path('preregistration.sha').read_text()==H('preregistration.json')
p=J(d/'preregistration.json');assert p['hashes']['worker22.py']==H(d/'worker22.py')
p['hashes']['worker22.py']=H('worker22.py')
save('evidence/repair3/migration.json',dict(restart='E@116000',attempt=116001,reason='check successful autonomous length before replay selection, no padding or label substitution. All thresholds and training formulas unchanged',parent=H(d/'preregistration.json'),changed=['hashes.worker22.py']))
save('preregistration.json',p)
q=J('preregistration.json');q['hashes']['worker22.py']=H(d/'worker22.py');assert q==J(d/'preregistration.json')
Path('preregistration.sha').write_text(H('preregistration.json'))
