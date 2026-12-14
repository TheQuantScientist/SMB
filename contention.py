#!/usr/bin/env python3
"""Conditional selection probabilities for rank-one forward/reverse contention."""
import numpy as np
from scipy.optimize import linprog
from scipy.special import roots_legendre


def validate_p(p):
 p=np.asarray(p,dtype=float)
 if p.ndim!=1 or not np.all(np.isfinite(p)) or np.any(p<0) or np.any(p>1) or p.sum()>1+1e-10:raise ValueError('invalid probabilities')
 return p

def thinning(p,r,direction=.5):
 p=validate_p(p);q=1-r*p;fail=1-p*q;n=len(p)
 left=np.r_[1,np.cumprod(fail)[:-1]];right=np.r_[np.cumprod(fail[::-1])[:-1][::-1],1]
 return q*(direction*left+(1-direction)*right)

def first_second_one(p):
 n=len(p);out=np.zeros(n);none=1.;one=0.
 for i,x in enumerate(p):
  out[i]=.5*(none+one);one=one*(1-x)+none*x;none*=1-x
 return out

def first_second(p):
 p=validate_p(p);return (first_second_one(p)+first_second_one(p[::-1])[::-1])/2

def threshold_distribution(p):
 """Dughmi et al. Algorithm 3, via exact polynomial integration in real arithmetic."""
 n=len(p);nodes,weights=roots_legendre((n+1)//2);nodes=(nodes+1)/2;weights=weights/2
 factors=1-p[:,None]+p[:,None]*nodes[None,:];prod=np.prod(factors,axis=0)
 integral=np.sum((prod[None,:]/factors)*weights[None,:],axis=1)
 zero=1-p;pre=np.r_[1,np.cumprod(zero)[:-1]];suf=np.r_[np.cumprod(zero[::-1])[:-1][::-1],1];except_i=pre*suf
 ret=np.r_[np.prod(zero)+.5*np.dot(p,except_i),p*(integral-.5*except_i)]
 assert np.all(ret>=-1e-12) and abs(ret.sum()-1)<1e-10,(p,ret,ret.sum())
 return ret

def threshold_one(p):
 dist=threshold_distribution(p);n=len(p);out=np.zeros(n)
 for i in range(n):
  prod=1.
  for t in range(i,-1,-1):
   out[i]+=dist[t]*prod
   if t>0:prod*=1-p[t-1]
 return out

def threshold_fb(p):
 p=validate_p(p);return (threshold_one(p)+threshold_one(p[::-1])[::-1])/2

def known_oracle(p):
 p=validate_p(p);n=len(p);cost=np.zeros(2*n+1);cost[-1]=-1;A=[];b=[]
 for backward in [False,True]:
  order=list(range(n-1,-1,-1)) if backward else list(range(n));prefix=[]
  for i in order:
   row=np.zeros(2*n+1);row[int(backward)*n+i]=1
   for j in prefix:row[int(backward)*n+j]=p[j]
   A.append(row);b.append(1);prefix.append(i)
 for i in range(n):
  if p[i]>0:
   row=np.zeros(2*n+1);row[i]=-.5;row[n+i]=-.5;row[-1]=1;A.append(row);b.append(0)
 res=linprog(cost,A_ub=np.array(A),b_ub=np.array(b),bounds=(0,None),method='highs',options={'threads':1})
 if not res.success:raise RuntimeError(res.message)
 return float(res.x[-1])

def all_methods(p):
 return {'greedy':thinning(p,0.),'first_second':first_second(p),'threshold_048':threshold_fb(p),
         'random_order_thinning':thinning(p,1/np.e),'candidate_04':thinning(p,.4)}
