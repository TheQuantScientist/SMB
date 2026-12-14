#!/usr/bin/env python3
"""Exact rational checks for the 3/5 proof in THEORY.md.

SymPy is used only to expand polynomial identities; the sign arguments in
THEORY.md are algebraic and apply to all feasible n and probabilities.
"""
import sympy as sp
x,y,u,t=sp.symbols('x y u t', real=True)
f=lambda z:1-z+sp.Rational(2,5)*z**2
g=lambda z:f(z)-sp.Rational(1,4)*(z-sp.Rational(1,2))**2
q=lambda z:1-sp.Rational(2,5)*z
s=x+y
assert sp.factor(f(x)*f(y)-f(s)-x*y*(5-10*s+4*x*y)/25)==0
assert sp.factor(f(x)*f(y)-g(s)-(sp.Rational(2,5)*x*y-sp.Rational(1,2)*(s-sp.Rational(1,2)))**2)==0
expected=sp.Rational(3,100)*y*(2*u**2*y-5*u**2-8*u*y+10*u+3*y)
assert sp.factor((g(x)*f(y)-g(x+y)).subs(x,sp.Rational(1,2)+u)-expected)==0
assert sp.factor(q(t)*f((1-t)/2)-sp.Rational(3,5)-sp.Rational(1,50)*t*(1-t)*(2*t+3))==0
assert sp.factor(sp.diff(g(x),x)-(-sp.Rational(3,4)+sp.Rational(3,10)*x))==0
assert sp.factor(sp.diff(g(x),x,2)-sp.Rational(3,10))==0
print('All five exact rational polynomial identities verified.')
