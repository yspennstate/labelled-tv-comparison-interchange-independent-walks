#!/usr/bin/env python3
"""Independent arithmetic audit: no import of explore.py, numpy, or scipy.

Uses 65-digit mpmath arithmetic, direct row uniformization, rational local
quadratic forms, rational t=0 checks, and symbolic two-vertex calculations.
"""
from fractions import Fraction as Fr
from itertools import permutations, combinations
from pathlib import Path
import json
import math
import mpmath as mp
import sympy as sp
mp.mp.dps=65
TOL=mp.mpf('1e-48')

def gen(n,k,edges):
    states=list(permutations(range(n),k))
    loc={s:i for i,s in enumerate(states)}
    q=[[mp.mpf(0) for _ in states] for _ in states]
    for a,z in enumerate(states):
        for u,v,rate in edges:
            y=tuple(v if s==u else u if s==v else s for s in z)
            b=loc[y]
            if b!=a:
                q[a][b]+=mp.mpf(rate)
                q[a][a]-=mp.mpf(rate)
    return states,q

def row_exp(q,ix,t):
    # Uniformization. Truncate only once the remaining Poisson tail is <1e-58.
    size=len(q); lam=max(-q[i][i] for i in range(size))
    row=[mp.mpf(int(i==ix)) for i in range(size)]
    if not lam or not t:
        return row,mp.mpf(0)
    prob=mp.exp(-lam*t); ans=[prob*v for v in row]; total=prob; m=0
    trans=[[q[i][j]/lam+int(i==j) for j in range(size)] for i in range(size)]
    while 1-total>mp.mpf('1e-58'):
        m+=1
        row=[mp.fsum(row[i]*trans[i][j] for i in range(size)) for j in range(size)]
        prob*=lam*t/m
        ans=[ans[j]+prob*row[j] for j in range(size)]
        total+=prob
        assert m<10000
    tail=1-total
    # Retain and report tail error; normalization changes TV by at most tail.
    return [v/total for v in ans],tail

def TV(p,q):
    return mp.fsum(abs(a-b) for a,b in zip(p,q))/2

def kron_rows(rows):
    p=[mp.mpf(1)]
    for row in rows:
        p=[a*b for a in p for b in row]
    return p

def covariance(prob,states,n,k):
    m=[mp.fsum(p for p,z in zip(prob,states) if z[i]==u) for i in range(k) for u in range(n)]
    mat=mp.matrix(n*k,n*k)
    for a in range(n*k):
        i,u=divmod(a,n)
        for b in range(n*k):
            j,v=divmod(b,n)
            mat[a,b]=mp.fsum(p for p,z in zip(prob,states) if z[i]==u and z[j]==v)-m[a]*m[b]
    return mat

def numeric_audit():
    min_eig=mp.inf; min_profile=mp.inf; max_marg=mp.mpf(0); max_tail=mp.mpf(0); cases=0
    graphs=[(2,[(0,1,'1')]),(3,[(0,1,'0.01'),(1,2,'2')]),(3,[(0,1,'1'),(0,2,'3'),(1,2,'0.2')]),(4,[(0,1,'0.01'),(1,2,'1'),(2,3,'3')]),(4,[(0,1,'1'),(0,2,'2'),(0,3,'0.1')])]
    rows_out=[]
    for n,edges in graphs:
        rs,rq=gen(n,1,edges)
        for k in sorted({1,2,n}):
            states,q=gen(n,k,edges)
            for tstr in ['0','0.03','0.4','2']:
                t=mp.mpf(tstr)
                for ix in sorted({0,len(states)-1}):
                    x=states[ix]
                    mu,tail=row_exp(q,ix,t); max_tail=max(max_tail,tail)
                    ps=[]
                    for u in x:
                        p,tail=row_exp(rq,u,t); ps.append(p);max_tail=max(max_tail,tail)
                    cov=covariance(mu,states,n,k)
                    diff=-cov
                    for i,p in enumerate(ps):
                        for u in range(n):
                            for v in range(n):
                                diff[i*n+u,i*n+v]+=2*(p[u]*int(u==v)-p[u]*p[v])
                    eig=mp.eigsy(diff,eigvals_only=True)[0]
                    min_eig=min(min_eig,eig); assert eig>-TOL,('variance',eig)
                    for i,p in enumerate(ps):
                        for u in range(n):
                            marg=mp.fsum(a for a,z in zip(mu,states) if z[i]==u)
                            max_marg=max(max_marg,abs(marg-p[u]))
                    dip=TV(mu,[mp.mpf(1)/len(states)]*len(states))
                    prod=kron_rows(ps); drw=TV(prod,[mp.mpf(1)/len(prod)]*len(prod))
                    A=mp.fsum((p-mp.mpf(1)/n)**2/(p+mp.mpf(1)/n) for row in ps for p in row)
                    assert A+TOL>=drw**2
                    slack=dip-A/(4+A); min_profile=min(min_profile,slack); assert slack>-TOL
                    cases+=1
                    rows_out.append(dict(n=n,k=k,x=list(x),t=tstr,dip=mp.nstr(dip,22),drw=mp.nstr(drw,22),A=mp.nstr(A,22)))
        print('independent graph n=',n,'cases=',cases,flush=True)
    assert max_marg<TOL
    return dict(precision_digits=mp.mp.dps,cases=cases,min_variance_eigenvalue=mp.nstr(min_eig,10),min_profile_A_slack=mp.nstr(min_profile,10),max_marginal_error=mp.nstr(max_marg,10),max_uniformization_tail=mp.nstr(max_tail,10),records=rows_out)

def component_audit():
    """Disconnected graphs with stationary references in the starting closed class."""
    graphs=[(1,[]),(4,[(0,1,'1'),(2,3,'0.3')]),(5,[(0,1,'2')])]
    cases=0; minimum=mp.inf
    for n,edges in graphs:
        comps=[{i} for i in range(n)]
        for u,v,_ in edges:
            merged=comps[u]|comps[v]
            for a in merged:
                comps[a]=merged
        _,rq=gen(n,1,edges)
        for k in range(1,n+1):
            states,q=gen(n,k,edges)
            for x in sorted({tuple(range(k)),tuple(reversed(range(n-k,n)))}):
                allowed=[a for a,z in enumerate(states) if all(z[i] in comps[x[i]] for i in range(k))]
                closed=[states[a] for a in allowed]
                cq=[[q[a][b] for b in allowed] for a in allowed]
                start=closed.index(x)
                for tstr in ['0','0.2','3']:
                    t=mp.mpf(tstr)
                    mu,_=row_exp(cq,start,t)
                    ps=[row_exp(rq,u,t)[0] for u in x]
                    pis=[[mp.mpf(int(v in comps[u]))/len(comps[u]) for v in range(n)] for u in x]
                    dip=TV(mu,[mp.mpf(1)/len(closed)]*len(closed))
                    drw=TV(kron_rows(ps),kron_rows(pis))
                    A=mp.fsum((p-q)**2/(p+q) for row,ref in zip(ps,pis) for p,q in zip(row,ref) if p+q)
                    assert A+TOL>=drw**2
                    slack=dip-A/(4+A); assert slack>-TOL
                    minimum=min(minimum,slack); cases+=1
    return dict(cases=cases,min_profile_A_slack=mp.nstr(minimum,10),reference='uniform within the starting closed class',includes='one vertex, two disjoint edges, edge plus isolated vertices')

def rational_audit():
    # Exact residual decomposition of the local quadratic form for every edge
    # and injective tuple, independent of graph rates (positive scaling).
    count=0
    for n in range(2,6):
        for k in range(1,n+1):
            dim=n*k
            for z in permutations(range(n),k):
                for u,v in combinations(range(n),2):
                    vecs=[]
                    for i,a in enumerate(z):
                        if a==u or a==v:
                            b=v if a==u else u
                            w=[0]*dim;w[i*n+b]=1;w[i*n+a]=-1;vecs.append(w)
                    # Matrix entries of 2 sum a_i a_i^T - (sum a_i)(sum a_i)^T.
                    su=[sum(w[j] for w in vecs) for j in range(dim)]
                    if len(vecs)==2:
                        res=[a-b for a,b in zip(*vecs)]
                    elif len(vecs)==1:
                        res=vecs[0]
                    else:
                        res=[0]*dim
                    for i in range(dim):
                        for j in range(dim):
                            val=2*sum(w[i]*w[j] for w in vecs)-su[i]*su[j]
                            assert val==res[i]*res[j]
                    count+=1
    time0=0
    for n in range(1,41):
        for k in range(1,n+1):
            states=math.factorial(n)//math.factorial(n-k)
            dip=1-Fr(1,states);drw=1-Fr(1,n**k)
            assert dip>=drw**2/(4+drw**2)
            assert dip>=Fr(2*k*(n-1),n+1)/(4+Fr(2*k*(n-1),n+1))
            time0+=1
    # A random initial mixture does not have the deterministic-start variance bound.
    n=4; x=(0,1,2,3); y=(2,3,0,1)
    # h_i(v)=1_{v=x_i}; F equals four or zero under the equal mixture.
    mixed_variance=Fr(4)
    mixed_marginal_variance_sum=Fr(1)
    assert mixed_variance > 2*mixed_marginal_variance_sum
    # Exact stationary variance formula for nonidentical rational functions.
    stationary_cases=0
    for n in range(2,6):
        for k in range(1,n+1):
            h=[[Fr((i+2)*(v+1)%7, i+v+2) for v in range(n)] for i in range(k)]
            centered=[[a-sum(row)/n for a in row] for row in h]
            fs=[sum(h[i][z[i]] for i in range(k)) for z in permutations(range(n),k)]
            avg=sum(fs)/len(fs); variance=sum((f-avg)**2 for f in fs)/len(fs)
            sv=sum(sum(a*a for a in row)/n for row in centered)
            cross=sum(sum(centered[i][v] for i in range(k))**2 for v in range(n))/n
            assert variance == Fr(n,n-1)*sv-Fr(1,n-1)*cross
            stationary_cases+=1
    return dict(exact_local_matrix_decompositions=count,exact_time_zero_cases=time0,n1_k1='both distances zero',exact_stationary_variance_cases=stationary_cases,random_start_counterexample=dict(n=4,k=4,variance=str(mixed_variance),twice_sum_marginal_variances=str(2*mixed_marginal_variance_sum)))

def symbolic_audit():
    r=sp.symbols('r',real=True)
    ip=[(1+r)/2,(1-r)/2]; f=[sp.Integer(2),sp.Integer(-2)]
    mean=sum(p*v for p,v in zip(ip,f));var=sp.expand(sum(p*v*v for p,v in zip(ip,f))-mean**2)
    assert sp.simplify(var-4*(1-r*r))==0
    pp=[(1-r*r)/4,(1+r)**2/4,(1-r)**2/4,(1-r*r)/4]
    assert sp.simplify(sum(pp)-1)==0
    assert sp.simplify(pp[1]-sp.Rational(1,4)-r/2-r*r/4)==0
    u=sp.symbols('u',real=True)
    assert sp.simplify(sp.diff(u*u/(4+u*u),u)-8*u/(4+u*u)**2)==0
    delta=sp.symbols('delta',real=True)
    v=sp.symbols('v',real=True)
    assert sp.simplify((delta-v*v/(4+v*v))*(4+v*v)-(4*delta-(1-delta)*v*v))==0
    # A tempting logarithmic strengthening is false; singular coordinate test.
    # p=delta_0, q=uniform on n points: A=2(n-1)/(n+1), -log affinity^2=log n.
    assert 2*mp.mpf(99)/101 < mp.log(100)
    return dict(two_vertex_variance=str(var),two_vertex_TV_gap='r**2/4 > 0 for finite time',f_derivative='8*u/(4+u**2)**2',false_log_amplification=dict(n=100,A=str(2*mp.mpf(99)/101),minus_log_affinity_squared=str(mp.log(100))))

if __name__=='__main__':
    results=dict(method='Independent pure-Python rational local forms; 65-digit mpmath uniformization; symbolic identities',rational=rational_audit(),symbolic=symbolic_audit(),numeric=numeric_audit(),disconnected=component_audit(),passed=True)
    Path('audit.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({k:v for k,v in results.items() if k!='numeric'},indent=2))
    print(json.dumps({k:v for k,v in results['numeric'].items() if k!='records'},indent=2))
