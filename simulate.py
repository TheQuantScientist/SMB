#!/usr/bin/env python3
import csv, math
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import norm
from contention import all_methods


def run(job):
 name,p,target,seed=job;p=np.array(p,dtype=float);n=len(p);N=100000;rng=np.random.default_rng(seed)
 active=rng.random((N,n))<p;active[:,target]=True
 sample=rng.random((N,n))<p;coins=rng.random((N,n));forward=rng.random(N)<.5
 order=np.where(forward[:,None],np.arange(n),np.arange(n)[::-1]);X=np.take_along_axis(active,order,axis=1);S=np.take_along_axis(sample,order,axis=1);U=np.take_along_axis(coins,order,axis=1);target_rank=np.argmax(order==target,axis=1)
 idx=np.arange(n)[None,:];output={}
 def anyfirst(E):
  ok=E.any(axis=1);winner=np.argmax(E,axis=1);return ok&(winner==target_rank)
 output['greedy']=anyfirst(X)
 r1=rng.integers(1,3,N);rank=np.cumsum(X,axis=1);output['first_second']=((rank==r1[:,None])&X & (idx==target_rank[:,None])).any(axis=1)
 output['candidate_04']=anyfirst(X & ((~S)|(U>=.4)))
 output['random_order_thinning']=anyfirst(X & ((~S)|(U>=1/math.e)))
 priority=rng.random((N,n));chosen=np.argmax(np.where(S,priority,-1),axis=1);num=S.sum(axis=1)
 threshold=np.where(num==0,-1,chosen);threshold=np.where((num==1)&(rng.random(N)<.5),-1,threshold)
 output['threshold_048']=anyfirst(X & (idx>threshold[:,None]))
 truth=all_methods(p);rows=[];z=norm.ppf(.975)
 for name,selected in output.items():
  count=int(selected.sum());phat=count/N;den=1+z*z/N;centre=(phat+z*z/(2*N))/den;half=z*np.sqrt(phat*(1-phat)/N+z*z/(4*N*N))/den
  rows.append({'case':job[0],'n':n,'target':target,'method':name,'N':N,'acceptances':count,'conditional_estimate':phat,'wilson_low':centre-half,'wilson_high':centre+half,'exact':float(truth[name][target])})
 return rows

if __name__=='__main__':
 jobs=[('rare_mid',[.5,.000001,.499999],1,100),('dominant',[.999998,.000001,.000001],0,101),('diffuse',[.05]*20,10,102)]
 with ProcessPoolExecutor(max_workers=3) as ex:allrows=sum(ex.map(run,jobs),[])
 with open('results/simulation.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=allrows[0]);w.writeheader();w.writerows(allrows)
 print('Finished 100,000 conditional trials for each of',len(jobs),'cases.')
