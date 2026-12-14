#!/usr/bin/env python3
"""Finite-grid minimax upper bound for ALL one-sample online rules at n=3.

Policies can depend arbitrarily on full sample, orientation, and all observed
activations. This is an upper bound, not a valid universal lower guarantee.
"""
import argparse,itertools,os,warnings
import numpy as np
from scipy.optimize import linprog
from oblivious_upper import policies,payoff

def build(denominator):
 n=3; pol=policies(n);m=len(pol);s_count=1<<n; vars=2*s_count*m
 feat=np.zeros((2,m,1<<n,n))
 for o in (0,1):
  for q,pi in enumerate(pol):
   for x in range(1<<n):
    winner=payoff(n,o,x,pi)
    if winner>=0:feat[o,q,x,winner]=1
 grid=[np.array(x,dtype=float)/denominator for x in itertools.product(range(denominator+1),repeat=n) if sum(x)<=denominator]
 A=np.zeros((len(grid)*n,vars+1));A[:,-1]=1
 for ix,p in enumerate(grid):
  smass=np.array([np.prod([p[j] if s>>j&1 else 1-p[j] for j in range(n)]) for s in range(s_count)])
  for i in range(n):
   xmass=np.array([np.prod([p[j] if x>>j&1 else 1-p[j] for j in range(n) if j!=i]) if x>>i&1 else 0 for x in range(1<<n)])
   f=np.einsum('oqx,x->oq',feat[:,:,:,i],xmass)
   A[ix*n+i,:vars]=(-.5*f[:,None,:]*smass[None,:,None]).reshape(-1)
 eq=np.zeros((2*s_count,vars+1))
 for i in range(2*s_count):eq[i,i*m:(i+1)*m]=1
 c=np.zeros(vars+1);c[-1]=-1
 result=linprog(c,A_ub=A,b_ub=np.zeros(len(A)),A_eq=eq,b_eq=np.ones(2*s_count),bounds=(0,None),method='highs',options={'threads':1})
 if not result.success:raise RuntimeError(result.message)
 print('n=3 denominator=',denominator,'distributions=',len(grid),'policies/sample/order=',m,'upper=',result.x[-1],flush=True)
 os.makedirs('results',exist_ok=True)
 np.savez_compressed(f'results/sampled_upper_d{denominator}.npz',upper=result.x[-1],grid=np.array(grid),dual_ineqlin=result.ineqlin.marginals,dual_eqlin=result.eqlin.marginals,primal=result.x)
 return result.x[-1]
if __name__=='__main__':
 warnings.filterwarnings('ignore',message='Unrecognized options detected');a=argparse.ArgumentParser();a.add_argument('--denominator',type=int,default=8);build(a.parse_args().denominator)
