#!/usr/bin/env python3
import itertools, math, warnings
from fractions import Fraction as F
import numpy as np
from contention import thinning,threshold_fb,threshold_distribution,first_second,known_oracle

def poly(a,x):
 return (a-1)+(F(2,5)-a*a/2)*x+a**3*x*x/6-a**4*x**3/24

def dpoly(a,x):return (F(2,5)-a*a/2)+a**3*x/3-a**4*x*x/8

def ddpoly(a,x):return a**3/3-a**4*x/4

def bernstein_check():
 a=F(41,40);coeff=[]
 for i in range(8):
  lo=F(i,8);h=F(1,8);v=poly(a,lo);d=dpoly(a,lo);dd=ddpoly(a,lo)
  coeff.extend([v,v+h*d/3,v+2*h*d/3+h*h*dd/6,poly(a,lo+h)])
 assert min(coeff)>0
 print('Exact minimum Bernstein coefficient:',min(coeff),'=',float(min(coeff)))
 x=np.linspace(0,1,1000001);gap=1-x+.4*x*x-np.exp(-float(a)*x)
 assert gap.min()>-1e-14
 print('Million-point exp inequality minimum gap:',gap.min(),'bound:',math.exp(-float(a)/2))

def stronger_certificate():
 # Degree-six alternating Taylor bound; exact degree-five Bernstein positivity.
 from math import comb, factorial
 a=F(102369,100000); degree=6; pieces=64; h=F(1,pieces)
 poly=[-(-a)**(k+1)/factorial(k+1) for k in range(degree)]
 poly[0]-=1; poly[1]+=F(2,5)
 coeff=[]
 for i in range(pieces):
  lo=i*h
  power=[sum(poly[j]*comb(j,k)*lo**(j-k)*h**k for j in range(k,degree)) for k in range(degree)]
  coeff.extend(sum(power[j]*F(comb(k,j),comb(degree-1,j)) for j in range(k+1)) for k in range(degree))
 assert min(coeff)>0
 print('Stronger rational certificate minimum:', min(coeff), 'bound:',math.exp(-float(a)/2))

def brute(p,thinning_r=None):
 n=len(p);out=np.zeros(n)
 for i in range(n):
  for mask in range(1<<n):
   s=np.array([(mask>>j)&1 for j in range(n)],int);ps=np.prod(np.where(s,p,1-p));positions=np.flatnonzero(s)
   if ps==0:continue
   for order in (list(range(n)),list(range(n-1,-1,-1))):
    orderpos={j:k for k,j in enumerate(order)}
    if thinning_r is None:
     if len(positions)==0:T=[(-1,1.)]
     elif len(positions)==1:T=[(-1,.5),(orderpos[positions[0]],.5)]
     else:T=[(orderpos[j],1/len(positions)) for j in positions]
     for t,wt in T:
      before=order[:orderpos[i]]
      if t<orderpos[i]:out[i]+=.5*ps*wt*np.prod([1-p[j] for j in before[t+1:]])
    else:
     before=order[:orderpos[i]];val=(1-thinning_r*s[i])*np.prod([1-p[j]*(1-thinning_r*s[j]) for j in before]);out[i]+=.5*ps*val
 return out

def main():
 warnings.filterwarnings('ignore',message='Unrecognized options detected');bernstein_check();stronger_certificate()
 tests=[[.2,.3,.5],[1,0,0],[0,.6,.4],[.01,.13,.21,.25],[.5,0,.5],[.001,.199,.2,.1,.15,.05,.3]]
 for p in tests:
  p=np.array(p,dtype=float)
  for r in (0.,.4,1/math.e):assert np.max(abs(thinning(p,r)-brute(p,r)))<1e-12
  assert np.max(abs(threshold_fb(p)-brute(p)))<1e-12,(p,threshold_fb(p),brute(p))
  oracle=known_oracle(p)
  for x in [thinning(p,.4),thinning(p,0.),threshold_fb(p),first_second(p)]:assert min(x[p>0])<=oracle+1e-8
 print('Exact enumeration checks passed on',len(tests),'boundary and interior distributions')
 p=np.array([.5,1e-12,.5-1e-12]);assert abs(thinning(p,.4)[1]-.6)<1e-10
 assert abs(thinning(np.array([1.]),.4)[0]-.6)<1e-12
 print('Matching 0.6 upper examples verified for candidate algorithm')
if __name__=='__main__':main()
