#!/usr/bin/env python3
"""Finite-instance LP upper bound for all zero-sample adaptive policies (small n)."""
import argparse,csv,itertools, warnings
import numpy as np
from scipy.optimize import linprog

def policies(n):
 return np.arange(1<<(2**n-1),dtype=np.uint64)

def payoff(n,orientation,mask,pol):
 order=range(n) if orientation==0 else range(n-1,-1,-1);history=0;w=-1
 for t,i in enumerate(order):
  active=(mask>>i)&1
  if active:
   bit=(1<<t)-1+history
   if (int(pol)>>bit)&1:w=i;break
  history |= active<<t
 return w

def build(n,denominator):
 pol=policies(n);m=len(pol); feats=np.zeros((2,m,2**n,n))
 for o in (0,1):
  for q,policy in enumerate(pol):
   for state in range(2**n):
    winner=payoff(n,o,state,policy)
    if winner>=0:feats[o,q,state,winner]=1
 grid=[np.array(x,dtype=float)/denominator for x in itertools.product(range(denominator+1),repeat=n) if sum(x)<=denominator]
 rows=[]; metadata=[]
 for p in grid:
  for i in range(n):
   # The p_i=0 constraint represents a limit of strictly positive p_i.
   mass=np.zeros(2**n)
   for mask in range(2**n):
    if not (mask>>i)&1:continue
    mass[mask]=np.prod([p[j] if mask>>j&1 else 1-p[j] for j in range(n) if j!=i])
   a=np.einsum('os,oks->ok',np.array([mass,mass]),np.transpose(feats[:,:,:,i],(0,1,2))) if False else np.einsum('oqs,s->oq',feats[:,:,:,i],mass)
   rows.append(np.r_[-.5*a[0],-.5*a[1],1]);metadata.append((p,i))
 A=np.array(rows);eq=np.zeros((2,2*m+1));eq[0,:m]=1;eq[1,m:2*m]=1
 c=np.zeros(2*m+1);c[-1]=-1
 r=linprog(c,A_ub=A,b_ub=np.zeros(len(A)),A_eq=eq,b_eq=[1,1],bounds=(0,None),method='highs')
 if not r.success:raise RuntimeError(r.message)
 return r.x[-1],len(grid),m,metadata,r

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=3);p.add_argument('--denominator',type=int,default=20);a=p.parse_args()
 value,ng,np,_,_=build(a.n,a.denominator)
 print('n',a.n,'p-grid',ng,'deterministic policies/orientation',np,'upper bound',value)
