import sys,os; sys.path.insert(0,'quality')
from common import *
q={q['id']:q for q in Q}['B3_not_arrived']; d=data('banking'); y=labels(q); print(q['text'])
open('banking.csv','wb').write(b''.join(f"{i}\x01{a}\x01{str(bool(t)).lower()}\x01{x}\x02".encode() for i,a,t,x in zip(range(len(d)),y,d.test,d.text)))
t=d.test.values; print('pool',((~t)&(y>=0)).sum(),'test',(t&(y>=0)).sum(),'positive in test',(t&(y==1)).sum())
