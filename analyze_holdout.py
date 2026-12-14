#!/usr/bin/env python3
"""Summarize the prespecified independent factorial evaluation."""
import csv,collections
import numpy as np
rows=list(csv.DictReader(open('results/holdout_factorial.csv')))
assert len(rows)==1800
methods=['candidate_04','random_order_thinning','greedy','threshold_048','first_second','forward_greedy']
summary=[]
for m in methods:
 w=np.array([float(z[m+'_worst']) for z in rows]);u=np.array([float(z[m+'_weighted']) for z in rows])
 summary.append({'method':m,'n':len(w),'minimum':min(w),'mean_worst':np.mean(w),'median_worst':np.median(w),'mean_weighted':np.mean(u),'oracle_mean':np.mean([float(z['oracle']) for z in rows])})
with open('results/holdout_summary.csv','w',newline='') as f:
 wr=csv.DictWriter(f,fieldnames=summary[0]);wr.writeheader();wr.writerows(summary)
for x in summary:print(x)
groups=collections.defaultdict(list)
for row in rows:groups[(row['n'],row['alpha'],row['mass'])].append(row)
assert len(groups)==60 and all(len(x)==30 for x in groups.values())
rng=np.random.default_rng(20261215);nboot=10000;paired=[]
for m in ['random_order_thinning','greedy','threshold_048','first_second']:
 cell_diff=np.array([[float(x['candidate_04_worst'])-float(x[m+'_worst']) for x in rr] for _,rr in sorted(groups.items())]);boot=np.zeros(nboot)
 for cell in cell_diff:
  indices=rng.integers(0,30,size=(nboot,30));boot+=cell[indices].mean(axis=1)/60
 diff=cell_diff.flatten();paired.append({'comparison':m,'mean_gap':diff.mean(),'ci_low':np.quantile(boot,.025),'ci_high':np.quantile(boot,.975),'wins':sum(diff>1e-12),'losses':sum(diff< -1e-12),'ties':sum(abs(diff)<=1e-12)})
with open('results/holdout_paired.csv','w',newline='') as f:
 wr=csv.DictWriter(f,fieldnames=paired[0]);wr.writeheader();wr.writerows(paired)
for x in paired:print(x)
strata=[]
for axis in ['n','alpha','mass']:
 for value in sorted(set(float(z[axis]) for z in rows)):
  a=[z for z in rows if float(z[axis])==value]
  out={'axis':axis,'value':value,'n':len(a),'min_candidate':min(float(z['candidate_04_worst']) for z in a)}
  for m in ['candidate_04','random_order_thinning','greedy','threshold_048']:
   out[m+'_mean']=np.mean([float(z[m+'_worst']) for z in a])
  out['candidate_vs_random_wins']=sum(float(z['candidate_04_worst'])>float(z['random_order_thinning_worst'])+1e-12 for z in a)
  out['candidate_vs_random_losses']=sum(float(z['candidate_04_worst'])<float(z['random_order_thinning_worst'])-1e-12 for z in a)
  strata.append(out)
with open('results/holdout_strata.csv','w',newline='') as f:
 wr=csv.DictWriter(f,fieldnames=strata[0]);wr.writeheader();wr.writerows(strata)
for x in strata:print(x)
