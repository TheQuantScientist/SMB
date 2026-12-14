#!/usr/bin/env python3
import csv, math, os, warnings
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.optimize import differential_evolution
from contention import all_methods,known_oracle,thinning


def generate(n,seed):
 rng=np.random.default_rng(20260000+10000*n+seed); concentration=[.05,.2,1.,10.][seed%4]
 p=rng.dirichlet(np.full(n,concentration));mass=1. if seed%2==0 else rng.uniform(.2,1.);return p*mass

def compute(job):
 n,seed=job;p=generate(n,seed);methods=all_methods(p);oracle=known_oracle(p);pos=p>0;rows=[]
 for method,v in methods.items():
  rows.append({'family':'dirichlet','n':n,'seed':seed,'method':method,'sum_p':p.sum(),'max_p':p.max(),'worst_conditional':v[pos].min(),
               'weighted_conditional':np.dot(p,v)/p.sum(),'expected_accepted':np.dot(p,v),'known_oracle':oracle})
  assert v[pos].min()<=oracle+2e-7
 return rows

def de_search(job):
 n,i,seed=job
 # Softmax parameterization, permitting a tiny unused mass; includes the target.
 def p_of(v):
  z=np.r_[v,0.];z-=z.max();x=np.exp(z);return x[:-1]/sum(x)
 def obj(v):return thinning(p_of(v),.4)[i]
 sol=differential_evolution(obj,[(-15,15)]*n,seed=seed,popsize=8,maxiter=500,tol=1e-7,polish=True)
 p=p_of(sol.x);return {'n':n,'target':i,'seed':seed,'candidate_conditional':float(sol.fun),'p':';'.join(f'{x:.12g}' for x in p),'sum_p':sum(p),'success':bool(sol.success)}

def main():
 warnings.filterwarnings('ignore',message='Unrecognized options detected');os.makedirs('results',exist_ok=True)
 jobs=[(n,seed) for n in (3,5,10,30,100) for seed in range(200)]
 with ProcessPoolExecutor(max_workers=12) as ex,open('results/stress.csv','w',newline='') as f:
  writer=None;fs=[ex.submit(compute,j) for j in jobs]
  for i,fu in enumerate(as_completed(fs),1):
   rows=fu.result()
   if writer is None:writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader()
   writer.writerows(rows);f.flush()
   if i%100==0:print('stress',i,'/',len(jobs),flush=True)
 search=[(n,i,11000+100*n+i) for n in (3,5,10) for i in range(n)]
 with ProcessPoolExecutor(max_workers=12) as ex,open('results/adversarial_search.csv','w',newline='') as f:
  writer=None;fs=[ex.submit(de_search,j) for j in search]
  for i,fu in enumerate(as_completed(fs),1):
   row=fu.result()
   if writer is None:writer=csv.DictWriter(f,fieldnames=row);writer.writeheader()
   writer.writerow(row);f.flush();print('search',i,'/',len(search),flush=True)
if __name__=='__main__':main()
