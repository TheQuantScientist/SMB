#!/usr/bin/env python3
"""Independently enumerate both sample and online activation masks for n<=5."""
import itertools, math
import numpy as np
from contention import thinning, first_second, threshold_fb

def prob(mask,p):
 return math.prod(p[j] if bit else 1-p[j] for j,bit in enumerate(mask))

def calc(p):
 n=len(p); out={k:np.zeros(n) for k in ['r0','r04','re','threshold','first_second']}
 for target in range(n):
  for s in itertools.product((0,1),repeat=n):
   ps=prob(s,p)
   if not ps:continue
   sampled=[j for j in range(n) if s[j]]
   for raw in itertools.product((0,1),repeat=n-1):
    x=list(raw);x.insert(target,1)
    px=math.prod(p[j] if x[j] else 1-p[j] for j in range(n) if j!=target)
    if not px:continue
    for order in (tuple(range(n)),tuple(range(n-1,-1,-1))):
     prefix=order[:order.index(target)]; weight=.5*ps*px
     for r,k in [(0,'r0'),(.4,'r04'),(1/math.e,'re')]:
      out[k][target]+=weight*(1-r*s[target])*math.prod(r*s[j] if x[j] else 1 for j in prefix)
     rank=1+sum(x[j] for j in prefix)
     out['first_second'][target]+=weight*(.5 if rank in (1,2) else 0)
     if not sampled:T=[(None,1)]
     elif len(sampled)==1:T=[(None,.5),(sampled[0],.5)]
     else:T=[(j,1/len(sampled)) for j in sampled]
     for t,wt in T:
      ti=-1 if t is None else order.index(t)
      if ti<order.index(target) and not any(x[j] for j in prefix[ti+1:]):out['threshold'][target]+=weight*wt
 return out

if __name__=='__main__':
 cases=[[.2,.3,.5],[1,0,0],[0,.6,.4],[.01,.13,.21,.25],[.5,0,.5],[.01,.08,.17,.31,.43],[.03,.04,.07,.12,.23]]
 for p in cases:
  actual=calc(p); expected={'r0':thinning(p,0),'r04':thinning(p,.4),'re':thinning(p,1/math.e),'threshold':threshold_fb(p),'first_second':first_second(p)}
  for k in actual:
   assert np.max(np.abs(actual[k]-expected[k]))<2e-12,(p,k,actual[k],expected[k])
 print('Full sample and activation enumeration passed:',len(cases),'instances, 5 methods, all targets.')
