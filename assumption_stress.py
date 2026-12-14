#!/usr/bin/env python3
"""Stress the theorem's direction and historical-independence assumptions."""
import csv
import numpy as np
from contention import thinning
p=np.array([.999998,.000001,.000001]);direction=.9
biased=thinning(p,.4,direction)[1]
p2=np.array([.5,.000001,.499999]);target=1
# S=X, including for the forced-active target. Online activations independent.
perfect_correlation=.6*.5*(np.prod(1-.6*p2[:target])+np.prod(1-.6*p2[target+1:]))
rows=[{'case':'90_percent_forward','conditional_selection':biased,'description':'independent samples, biased direction'}, {'case':'historical_equals_online','conditional_selection':perfect_correlation,'description':'direction uniform, historical bit equals current bit'}]
with open('results/assumption_stress.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(rows)
