#!/usr/bin/env python3
"""Exact finite-instance sensitivity to forward-order probability."""
import csv,math
import numpy as np
from stress import generate
from contention import thinning

rows=[]
for lam in [0,.1,.22425631874146207,.25,.4,.5,.6,.75,.7757436812585379,.9,1]:
 vals=[]
 for n in (3,5,10,30,100):
  for seed in range(200):
   p=generate(n,seed); v=thinning(p,.4,direction=lam); vals.append(float(v[p>0].min()))
 lower=2*math.sqrt(lam*(1-lam))*math.exp(-102369/200000)
 assert min(vals)+1e-12>=lower
 rows.append({'forward_probability':lam,'universal_lower_bound':lower,'minimum_on_1000_instances':min(vals),'mean_on_1000_instances':sum(vals)/len(vals)})
with open('results/bias_stress.csv','w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
for r in rows:print(r)
