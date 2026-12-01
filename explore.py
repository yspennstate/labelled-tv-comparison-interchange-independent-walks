#!/usr/bin/env python3
"""Reproducible finite-state audit for labelled interchange vs independent walks. No Monte Carlo data.

python3 explore.py --output checks.json
Uses exact state spaces/generators, with double-precision matrix exponentials.
"""
from __future__ import annotations
import argparse
import itertools as it
import json
import math
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, block_diag

TOL = 3e-9

def tv(p, q):
    return float(np.abs(np.asarray(p)-np.asarray(q)).sum()/2)

def walk_generator(w):
    q = w.copy()
    np.fill_diagonal(q, -w.sum(axis=1))
    return q

def ip_generator(w, k):
    n = len(w)
    states = np.array(list(it.permutations(range(n), k)), dtype=int)
    index = {tuple(x): j for j, x in enumerate(states)}
    q = np.zeros((len(states), len(states)))
    for a, x in enumerate(states):
        for u in range(n):
            for v in range(u+1, n):
                if w[u,v] == 0:
                    continue
                y = tuple(v if z == u else u if z == v else z for z in x)
                b = index[y]
                if a != b:
                    q[a,b] += w[u,v]
        q[a,a] = -q[a].sum()
    return states, q

def transition(q, t, spectral=None):
    vals, vecs = eigh(q) if spectral is None else spectral
    p = np.einsum("ij,kj->ik", vecs*np.exp(np.minimum(vals, 0)*t), vecs, optimize=False)
    assert p.min() > -TOL
    assert np.max(np.abs(p.sum(axis=1)-1)) < TOL
    return np.maximum(p, 0) / p.sum(axis=1, keepdims=True)

def connected(w):
    seen = {0}
    while True:
        new = seen | {j for i in seen for j in range(len(w)) if w[i,j]>0}
        if new == seen:
            return len(seen) == len(w)
        seen = new

def product_distribution(rows):
    ans = np.array([1.0])
    for p in rows:
        ans = np.kron(ans, p)
    return ans

def indicator_matrix(states, n):
    return np.eye(n)[states].reshape(len(states), -1)

def covariance(prob, features):
    mean = np.einsum("i,ij->j", prob, features, optimize=False)
    return np.einsum("ij,ik,i->jk", features, features, prob, optimize=False) - np.outer(mean, mean)

class Audit:
    def __init__(self):
        self.count = 0
        self.minima = {}
        self.maxima = {}
        self.worst_ratio = None
    def lower(self, name, value):
        value = float(value)
        self.minima[name] = min(value, self.minima.get(name, math.inf))
        assert value >= -TOL, (name, value)
    def upper(self, name, value):
        value = float(value)
        self.maxima[name] = max(value, self.maxima.get(name, -math.inf))
        assert value <= TOL, (name, value)
    def check(self, w, k, times, starts=None, name=''):
        n = len(w)
        states, qi = ip_generator(w, k)
        qr = walk_generator(w)
        features = indicator_matrix(states, n)
        uniform = np.full(len(states), 1/len(states))
        statcov = covariance(uniform, features)
        pi = np.full((k,n), 1/n)
        if starts is None:
            starts = range(len(states))
        rspectral, ispectral = eigh(qr), eigh(qi)
        for t in times:
            pr = transition(qr,t,rspectral)
            pr_dilated = transition(qr,2*t,rspectral)
            ip = transition(qi,t,ispectral)
            for ix in starts:
                x = states[ix]
                mu = ip[ix]
                p = pr[x]
                self.upper('coordinate_marginal_error', np.max(np.abs(np.einsum("i,ij->j",mu,features,optimize=False).reshape(k,n)-p)))
                cov = covariance(mu, features)
                independent_cov = block_diag(*[np.diag(row)-np.outer(row,row) for row in p])
                self.lower('variance_PSD_min_eigenvalue', np.linalg.eigvalsh(2*independent_cov-cov)[0])
                bstat = block_diag(*[np.diag(row)-np.outer(row,row) for row in pi])
                self.lower('stationary_PSD_min_eigenvalue', np.linalg.eigvalsh(n/(n-1)*bstat-statcov)[0])
                h = (p-pi)/(p+pi)
                A = float(((p-pi)*h).sum())
                Ap = float((p*h*h).sum())
                Aq = float((pi*h*h).sum())
                self.upper('A_decomposition_error', abs(A-Ap-Aq))
                f = np.einsum("ij,j->i",features,h.reshape(-1),optimize=False)
                m1, m0 = float(mu@f), float(uniform@f)
                self.upper('witness_mean_error', abs(m1-m0-A))
                v1 = float(mu@((f-m1)**2))
                v0 = float(uniform@((f-m0)**2))
                self.lower('witness_variance_slack', 2*Ap-v1)
                self.lower('witness_stationary_variance_slack', n/(n-1)*Aq-v0)
                drw = tv(product_distribution(p), 1/n**k)
                dip = tv(mu, uniform)
                self.lower('product_Hellinger_slack', A-drw**2)
                self.lower('profile_A_slack', dip-A/(4+A))
                self.lower('profile_u_slack', dip-drw**2/(4+drw**2))
                drw_dilated = tv(product_distribution(pr_dilated[x]), 1/n**k)
                self.lower('RW_contraction_slack', drw-drw_dilated)
                self.lower('profile_C2_slack', dip-drw_dilated**2/(4+drw_dilated**2))
                if dip < 1/5:
                    self.lower('inverse_profile_slack', 2*math.sqrt(dip/(1-dip))-drw)
                self.lower('marginal_slack', dip-max(tv(row,1/n) for row in p))
                if A > 1e-14:
                    self.lower('two_measure_moment_slack', dip-A*A/(2*(v1+v0)+A*A))
                if drw > 1e-8:
                    ratio = dip/drw
                    if self.worst_ratio is None or ratio < self.worst_ratio['ratio']:
                        self.worst_ratio = dict(ratio=ratio, name=name, n=n,k=k,x=x.tolist(),t=t,dip=dip,drw=drw)
                self.count += 1

def simple_graphs(n):
    edges = list(it.combinations(range(n),2))
    for mask in range(1,1<<len(edges)):
        w = np.zeros((n,n))
        for j,(u,v) in enumerate(edges):
            if mask>>j & 1:
                w[u,v] = w[v,u] = 1
        if connected(w):
            yield w

def two_vertex_checks():
    rows=[]
    w=np.array([[0.,1.],[1.,0.]])
    states,q=ip_generator(w,2)
    features=indicator_matrix(states,2)
    f=np.einsum("ij,j->i",features,np.array([1.,-1.,-1.,1.]),optimize=False)
    for t in [0.,1e-5,.01,.1,.5,1.,3.,8.]:
        r=math.exp(-2*t)
        p=transition(walk_generator(w),t)
        mu=transition(q,t)[0]
        dip=tv(mu,.5)
        drw=tv(np.kron(p[0],p[1]),.25)
        var=float(mu@f**2-(mu@f)**2)
        assert abs(dip-r/2)<TOL
        assert abs(drw-r/2-r*r/4)<TOL
        assert abs(var-4*(1-r*r))<TOL
        rows.append(dict(t=t,ip=dip,rw=drw,ip_formula=r/2,rw_formula=r/2+r*r/4,variance=var,independent_variance=2*(1-r*r)))
    return rows

def scalar_inequality_checks(rng):
    # Test product-to-sum Hellinger and the centered moment bound on unrelated laws.
    min_product=math.inf
    min_moment=math.inf
    for _ in range(1000):
        k=int(rng.integers(1,6)); n=int(rng.integers(2,5))
        p=rng.dirichlet(np.full(n,.3), size=k)
        q=rng.dirichlet(np.full(n,.3), size=k)
        A=float(((p-q)**2/(p+q)).sum())
        d=tv(product_distribution(p),product_distribution(q))
        min_product=min(min_product,A-d*d)
        mu=rng.dirichlet(np.full(n,.3)); nu=rng.dirichlet(np.full(n,.3)); f=rng.normal(size=n)
        a=float(mu@f); b=float(nu@f); v=float(mu@((f-a)**2)+nu@((f-b)**2))
        rhs=(a-b)**2/(2*v+(a-b)**2)
        min_moment=min(min_moment,tv(mu,nu)-rhs)
    assert min_product>=-TOL and min_moment>=-TOL
    return dict(samples=1000,min_product_slack=min_product,min_moment_slack=min_moment)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',default='checks.json'); ap.add_argument('--quick',action='store_true')
    args=ap.parse_args(); rng=np.random.default_rng(961107)
    audit=Audit(); graph_counts={}
    for n in range(2,5):
        count=0
        for j,w in enumerate(simple_graphs(n)):
            count+=1
            for k in range(1,n+1):
                audit.check(w,k,[0.,.01,.1,.5,2.,10.],name=f'simple_n{n}_{j}')
        graph_counts[str(n)]=count
        print('exhaustive n=',n,'graphs=',count,'cases=',audit.count,flush=True)
    random_graphs=4 if args.quick else 24
    for j in range(random_graphs):
        n=5+j%2
        w=np.zeros((n,n))
        # A connected weighted path plus independent added edges; rates span 8 orders.
        for u,v in it.combinations(range(n),2):
            if v==u+1 or rng.random()<.55:
                w[u,v]=w[v,u]=10.**rng.uniform(-4,4)
        w/=w.sum(axis=1).max()
        for k in sorted({1,2,3,n}):
            nstates=math.factorial(n)//math.factorial(n-k)
            starts=sorted({0,nstates-1,int(rng.integers(nstates))})
            audit.check(w,k,[0.,1e-4,.03,1.,30.,1000.],starts,name=f'weighted_{j}')
        print('weighted graph',j+1,'cases=',audit.count,flush=True)
    results=dict(seed=961107,tolerance=TOL,method='Enumerated state spaces; double precision eigendecomposition, no simulation',simple_graph_counts=graph_counts,weighted_graphs=random_graphs,cases=audit.count,minima=audit.minima,maxima=audit.maxima,worst_same_time_ratio=audit.worst_ratio,two_vertex=two_vertex_checks(),scalar=scalar_inequality_checks(rng),passed=True)
    Path(args.output).write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    main()
