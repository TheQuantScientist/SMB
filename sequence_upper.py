#!/usr/bin/env python3
"""Finite-grid upper bound for arbitrary one-sample online policies.

Sequence form: y[order,sample,t,history] is the unconditional probability of
accepting at node (t,history) given that complete activation path. For every
sample, direction and activation path, sum of y along active nodes <=1. These
constraints describe randomized online stopping policies exactly. Inactive
and past observations are included in each history, and the full sample is
visible to the algorithm. Grid points with p_i=0 constrain a continuous limit.
"""
import argparse,itertools,warnings
import numpy as np
from scipy.sparse import coo_matrix,csr_matrix,vstack
from scipy.optimize import linprog

def run(n,d):
 states=1<<n; block=states-1; nvars=2*states*block; rows=[];cols=[];data=[];row=0
 def var(o,s,t,h):return (o*states+s)*block+(1<<t)-1+h
 # Path capacity constraints; ordered activation bits (not index labels).
 for o in range(2):
  for s in range(states):
   for x in range(states):
    for t in range(n):
     if x>>t&1:
      rows.append(row);cols.append(var(o,s,t,x&((1<<t)-1)));data.append(1.)
    row+=1
 caprows=row
 grid=[np.array(x,dtype=float)/d for x in itertools.product(range(d+1),repeat=n) if sum(x)<=d]
 for p in grid:
  smass=np.array([np.prod([p[j] if s>>j&1 else 1-p[j] for j in range(n)]) for s in range(states)])
  ss=np.flatnonzero(smass)
  for i in range(n):
   for o in range(2):
    order=list(range(n)) if o==0 else list(range(n-1,-1,-1));t=order.index(i)
    for h in range(1<<t):
     ph=np.prod([p[order[j]] if h>>j&1 else 1-p[order[j]] for j in range(t)])
     if ph==0:continue
     for s in ss:
      rows.append(row);cols.append(var(o,s,t,h));data.append(-.5*ph*smass[s])
   rows.append(row);cols.append(nvars);data.append(1.);row+=1
 A=coo_matrix((data,(rows,cols)),shape=(row,nvars+1)).tocsr(); b=np.r_[np.ones(caprows),np.zeros(row-caprows)]
 c=np.zeros(nvars+1);c[-1]=-1
 print('n',n,'denominator',d,'grid',len(grid),'variables',nvars,'constraints',row,'nonzeros',A.nnz,flush=True)
 result=linprog(c,A_ub=A,b_ub=b,bounds=(0,None),method='highs',options={'threads':1})
 if not result.success:raise RuntimeError(result.message)
 print('upper',result.x[-1],flush=True)
 np.savez_compressed(f'results/sequence_upper_n{n}_d{d}.npz',upper=result.x[-1],grid=np.array(grid),dual=result.ineqlin.marginals,primal=result.x)
if __name__=='__main__':
 warnings.filterwarnings('ignore',message='Unrecognized options detected');a=argparse.ArgumentParser();a.add_argument('--n',type=int,default=3);a.add_argument('--denominator',type=int,default=8);args=a.parse_args();run(args.n,args.denominator)
