# Exact one-sample forward/reverse guarantee

This is a research note, not a claim that novelty or journal suitability has been established. The policy is a parameter choice within the sample-thinning family of Dughmi, Livanos and Nuti, [Optimal Contention Resolution from Samples](https://arxiv.org/abs/2611.08673); the forward/reverse model comes from Ma, MacRury and Stein, [Forward-backward Contention Resolution Schemes for Fair Rationing](https://arxiv.org/abs/2502.09521). The possible contribution is a sharp worst-case analysis of their combination, not invention of the algorithm family.

## Model

There are n independent Bernoulli online activations X_i with unknown parameters p_i, with sum p_i <= 1. Independently draw S_i ~ Bernoulli(p_i), one sample per element, with all samples independent of all online activations. The order is equally likely forward or backward, independently of X and S. Accept at most one online-active element. The same procedure must work for every feasible p without knowing p. For each positive p_i, C_i is the conditional probability of accepting i given X_i=1. Formula values at p_i=0 mean continuous limits, not conditioning on a zero-probability event.

Policy A(r): when an active element arrives and capacity remains, accept with probability 1 if S_i=0, and 1-r if S_i=1. Independently flip any coins needed. The sample family and r=1/e appear in the cited paper; our parameter is r=2/5.

## Theorem: exactly 3/5 for A(2/5), and optimality in its family

For every n, feasible p and target i with p_i>0, C_i >= 3/5. This is tight for A(2/5): if p_i=1 and all other p_j=0, C_i=3/5. Moreover, no fixed-r policy in the above family can guarantee more than 3/5. Thus r=2/5 is an exact minimax choice *within this family*. This is not an optimality claim for all one-sample policies.

### Proof

Write f(x)=1-x+(2/5)x^2 and q(x)=1-(2/5)x. By independence, a competitor j fails to consume the unit with probability f(p_j), while target i accepts when reached with probability q(p_i). Thus

    C_i = (q(p_i)/2) [ product_{j<i} f(p_j) + product_{j>i} f(p_j) ].       (1)

Define the auxiliary function

    g(x) = f(x)                              for 0 <= x <= 1/2,
         = f(x) - (x-1/2)^2/4               for 1/2 < x <= 1.

It is positive, decreasing, continuously differentiable and convex on [0,1]: its second derivative is 4/5 on the first interval and 3/10 on the second, while its derivative changes continuously at 1/2 and remains negative.

**Product lemma.** If 0<=x,y and x+y<=1, then g(x)g(y)>=g(x+y). To see this, let s=x+y and v=xy.

* If s<=1/2, then g=f at x,y,s, and

      f(x)f(y)-f(s) = v(5-10s+4v)/25 >= 0.

* If s>1/2 and x,y<=1/2, then

      f(x)f(y)-g(s) = ((2/5)xy-(s-1/2)/2)^2 >= 0.

* Otherwise, exactly one argument is >1/2; by symmetry write x=1/2+u, y=v with 0<=u<=1/2 and 0<=v<=1/2-u. Direct expansion gives

      g(x)f(y)-g(x+y)
        = (3v/100)[u(10-5u-8v)+2u^2 v+3v] >= 0,

  since 10-5u-8v >= 7/2 and all other terms are nonnegative.

Because 0<g<=f, induction using the lemma gives, for any finite list of nonnegative x_j of total s<=1,

    product_j f(x_j) >= product_j g(x_j) >= g(s).                            (2)

Write t=p_i, L=sum_{j<i}p_j and R=sum_{j>i}p_j. By (1), (2), convexity of g, its monotonicity, and (L+R)/2 <= (1-t)/2 <= 1/2,

    C_i >= q(t)[g(L)+g(R)]/2
        >= q(t)g((L+R)/2)
        >= q(t)g((1-t)/2)
         = q(t)f((1-t)/2)
         = 3/5 + t(1-t)(2t+3)/50
        >= 3/5.

This establishes the lower bound.

For an upper bound on the fixed-r family, p=(1) gives C_1=1-r. For p=(1/2,epsilon,1/2-epsilon), the middle element's conditional acceptance converges as epsilon tends to zero to 1/2+r/4. Thus every r in [0,1] has worst-case guarantee at most min(1-r,1/2+r/4) <= 3/5; r=2/5 is the unique maximizer of this upper envelope. This establishes exact minimax optimality within the specified fixed-r family.

The algebraic identities used in the three cases and final polynomial are independently expanded in exact rational arithmetic by verify_exact.py. The proof's inequalities and logical steps are stated explicitly above; symbolic checks and numerical experiments do not substitute for an independent proof review.

## Comparisons and limitations

For the existing parameter r=1/e, the middle-target example gives worst-case guarantee at most 1/2+1/(4e) = 0.59196986. Hence the proved 0.6 guarantee strictly exceeds the worst-case guarantee of that existing parameter in the two-order model. This does not imply that r=2/5 is better on every instance or on average.

The zero-sample optimum is 1/2 in this model. Greedy has at least 1/2 because each directional survival product is at least 1 minus the mass before i, whose average is at least 1 - (sum_{j!=i}p_j)/2. For a matching upper bound even for an offline algorithm, consider p=(1-epsilon,epsilon) and p'=(epsilon,1-epsilon). On the same observation X=(1,1), any probability-independent rule must give the two items selection probabilities summing to at most 1. At least one of the two rare targets has conditional selection at most (1+epsilon)/2. Let epsilon go to zero. This is a specialization of existing zero-sample impossibility results in Dughmi et al., not a new general impossibility theorem.

The known-probability optimum for all n is 1/(1+exp(-1/2)) approximately 0.622459, which upper-bounds the optimum with one sample; it does not establish the one-sample optimum. A(2/5) is at least 0.6/0.622459 = 96.39% of this upper bound.

## Unequal direction probabilities

If forward order occurs independently with any fixed probability lambda in [0,1], the same policy (which need not know lambda) satisfies

    C_i >= 2 sqrt(lambda (1-lambda)) exp(-102369/200000).

In (1), replace the two weights 1/2 by lambda and 1-lambda, then use the exponential certificate in verify_theory.py with constant a=102369/100000 and apply arithmetic-geometric mean to obtain

    C_i >= 2 sqrt(lambda (1-lambda)) (1-2t/5) exp(-a(1-t)/2)
        >= 2 sqrt(lambda (1-lambda)) exp(-a/2).

The exact 3/5 equal-weight result alone does not establish the stronger bound 1.2 sqrt(lambda (1-lambda)). The conservative bound exceeds 1/2 for lambda strictly between 0.2242563187 and 0.7757436813. The zero-sample offline upper bound 1/2 also holds for any fixed lambda. The direction coin must be independent of activations and samples.

## Numerical upper bounds for arbitrary one-sample policies

sequence_upper.py optimizes over all randomized, history-dependent stopping rules for fixed n and a finite grid of p. A variable specifies probability mass of stopping at an active history, conditional on the complete sample and revealed activation history; requiring the sum of stopping masses along every activation path to be <=1 captures randomized stopping policies. The LP maximizes minimum conditional selection across the grid. Its value is an upper bound on a uniform guarantee, not a globally feasible universal policy and not a rigorous exact bound unless the numerical dual is certified. Independent deterministic-policy enumeration in sampled_upper.py gives the same n=3 value.

Numerical upper bounds are 0.6653973792 for n=3, denominator 8; 0.6385543609 for n=5, denominator 6; and 0.6348138347 for n=7, denominator 4. These do not supersede the known-p asymptotic upper bound. This note has not been independently peer reviewed.

## Strengthened exact results

The full-family guarantee is exactly gamma(r)=min(1-r,1/2+r/4) for every r in [0,1]. The exact guarantee for A(2/5) on total mass at most rho, 0<rho<=1, is 1-rho/2+rho^2/10. The complete full-family and fixed-mass proofs are described in the manuscript. The previous envelope is therefore an exact curve, not merely an upper bound. Polynomial identities and extremal examples are checked by verify_full_family.py.
