#!/usr/bin/env python3
"""Independent, stratified one-sample contention evaluation; see HOLDOUT_PROTOCOL.md."""
import csv,os,warnings
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from contention import all_methods,known_oracle,thinning

SIZES=(3,5,10,30,100);ALPHAS=(.05,.2,1.,10.);MASSES=(.25,.5,1.);REPS=30

def run(job):
 n,ai,mi,rep=job;rng=np.random.default_rng(np.random.SeedSequence([20261214,n,ai,mi,rep]))
 p=rng.dirichlet(np.full(n,ALPHAS[ai]))*MASSES[mi];pos=p>0;oracle=known_oracle(p);policies=all_methods(p)
 policies['forward_greedy']=thinning(p,0,direction=1.)
 for r in (0.,.1,.2,.3,.4,.5,.6,.7):policies[f'r{r:.1f}']=thinning(p,r)
 out={'n':n,'alpha':ALPHAS[ai],'mass':MASSES[mi],'rep':rep,'max_p':float(p.max()),'oracle':oracle}
 for k,v in policies.items():
  out[k+'_worst']=float(v[pos].min());out[k+'_weighted']=float(p@v/p.sum());out[k+'_served']=float(p@v)
  if k!='forward_greedy':assert out[k+'_worst']<=oracle+2e-7
 assert out['candidate_04_worst']>=.6-2e-12
 return out

def main():
 warnings.filterwarnings('ignore',message='Unrecognized options detected')
 jobs=[(n,a,m,r) for n in SIZES for a in range(4) for m in range(3) for r in range(REPS)]
 workers=int(os.getenv('ALGO4_WORKERS','12'));results=[]
 with ProcessPoolExecutor(max_workers=workers) as pool:
  futures=[pool.submit(run,j) for j in jobs]
  for i,f in enumerate(as_completed(futures),1):
   results.append(f.result())
   if i%300==0:print(f'completed {i}/{len(jobs)}',flush=True)
 results.sort(key=lambda z:(z['n'],z['alpha'],z['mass'],z['rep']))
 with open('results/holdout_factorial.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
 print('wrote',len(results),'vectors',flush=True)
if __name__=='__main__':main()
