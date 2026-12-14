#!/usr/bin/env python3
"""Rational identities and numerical adversarial checks for the full-family theorem."""
from fractions import Fraction as F
import numpy as np
import sympy as s
from contention import thinning
r,t,x,y,theta,rho=s.symbols('r t x y theta rho',real=True)
f=lambda z:1-z+r*z*z
q=lambda z:1-r*z
assert s.factor(q(t)*f((1-t)/2)-(s.Rational(1,2)+r/4)-t*(2-4*r-r*t-r*r*(1-t)**2)/4)==0
q4=1-s.Rational(2,5)*t
assert s.factor(q(t)-(1-r)/s.Rational(3,5)*q4-(r-s.Rational(2,5))*(1-t)/s.Rational(3,5))==0
f4=lambda z:1-z+s.Rational(2,5)*z*z
assert s.factor((1-s.Rational(2,5)*t)*f4((rho-t)/2)-f4(rho/2)-t*(5*(1-t)-2*(rho-t)**2)/50)==0
a,b,c,d,H,K=s.symbols('a b c d H K',real=True)
assert s.expand(((1-theta)*a+theta*b)*((1-theta)*c+theta*d)-((1-theta)*H+theta*K)-((1-theta)*(a*c-H)+theta*(b*d-K)-theta*(1-theta)*(b-a)*(d-c)))==0
rng=np.random.default_rng(843729)
for j in range(3000):
 n=int(rng.integers(2,51));p=rng.dirichlet(np.full(n,rng.choice([.05,.2,1,10])))*rng.uniform(.25,1)
 for rr in np.linspace(0,1,21):
  out=thinning(p,rr);assert min(out[p>0])>=min(1-rr,.5+rr/4)-2e-12
for rr in np.linspace(0,1,101):
 p=np.array([1.]); assert abs(thinning(p,rr)[0]-(1-rr))<1e-12
 p=np.array([.5,1e-12,.5-1e-12]); assert abs(thinning(p,rr)[1]-(.5+rr/4))<1e-10
print('Four exact symbolic identities, 63,000 random-vector/parameter evaluations, and 202 extremal checks passed.')
