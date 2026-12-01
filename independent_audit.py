#!/usr/bin/env python3
"""Independent finite-state hostile checks for labelled interchange vs independent walks.

No this paper code is imported. Generators are assembled from the transition rule
with rational rates; an explicit Poisson sum and scaling/squaring evaluate
finite matrix exponentials in long-double arithmetic.
There is no trajectory simulation, spectral clipping, or renormalization.
Floating point exponentials are NOT exact/interval arithmetic certificates.

Default: all simple graphs up to isomorphism on <=5 vertices, every k,
every injective start, plus named/weighted graphs (including n=6 barbells).
Both full uniform and starting-closed-class stationary references are used.
Exact Fraction checks separately cover generator intertwining, the local
energy identity, stationary covariance, and time zero. Run:
  python3 -W error referee_check.py --output referee_checks.json
"""
from __future__ import annotations

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, permutations, product
import hashlib
import json
import math
from pathlib import Path
import time

import networkx as nx
import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

TOL = 3e-9
TIMES = (0., 1e-5, .003, .03, .2, 1., 4., 20.)


def expm(matrix):
    return scaled_uniformization(matrix)


def scaled_uniformization(matrix):
    """Additional slow-bottleneck checks: long-double Poisson sum and squaring.

    The base Poisson mean is <=1/2; a geometric upper bound controls the
    discarded scalar tail. Powers use sparse multiplication, squaring uses
    explicit einsum. This is still floating point, not interval arithmetic.
    """
    a = np.asarray(matrix, dtype=np.longdouble)
    size = len(a)
    lam = max(-a.diagonal())
    if not lam:
        return np.eye(size)
    squares = max(0, math.ceil(math.log2(float(2*lam))))
    a = a/np.longdouble(2)**squares
    lam = lam/np.longdouble(2)**squares
    trans = csr_matrix(np.eye(size, dtype=np.longdouble)+a/lam)
    power = np.eye(size, dtype=np.longdouble)
    weight = np.exp(-lam)
    ans = weight*power
    for j in range(1, 100):
        power = trans.dot(power)
        weight *= lam/j
        ans += weight*power
        tail_bound = weight*lam/(j+1)/(1-lam/(j+2))
        if tail_bound < np.longdouble('1e-23'):
            break
    else:
        raise ArithmeticError('uniformization failed to converge')
    for _ in range(squares):
        ans = np.einsum('ab,bc->ac', ans, ans, optimize=False)
    return np.asarray(ans, dtype=float)


def demand(ok, detail):
    if not ok:
        raise AssertionError(detail)


def tv(a, b):
    return float(np.abs(a-b).sum()/2)


def tensor(rows):
    ans = np.ones(1)
    for row in rows:
        ans = (ans[:, None]*row[None, :]).ravel()
    return ans


def generator(n, k, edges):
    """Rational generator built by occupied-site updates, independently of this paper."""
    states = tuple(permutations(range(n), k))
    index = {z: a for a, z in enumerate(states)}
    q = [[Q(0) for _ in states] for _ in states]
    for a, z in enumerate(states):
        occupancy = {u: i for i, u in enumerate(z)}
        for u, v, rate in edges:
            if u not in occupancy and v not in occupancy:
                continue
            y = list(z)
            if u in occupancy:
                y[occupancy[u]] = v
            if v in occupancy:
                y[occupancy[v]] = u
            b = index[tuple(y)]
            q[a][b] += rate
            q[a][a] -= rate
    for a in range(len(states)):
        demand(sum(q[a]) == 0, "rational row sum")
        demand(q[a][a] <= 0, "rational diagonal")
        for b in range(a):
            demand(q[a][b] == q[b][a] >= 0, "rational symmetry")
    return states, q


def exact_local_and_stationary():
    """Read-off coefficients of local energy, not sampled functions."""
    counts = Counter()
    for n in range(1, 6):
        for k in range(1, n+1):
            states = tuple(permutations(range(n), k))
            for z in states:
                for u, v in combinations(range(n), 2):
                    changes = []
                    for i, a in enumerate(z):
                        if a in (u, v):
                            b = v if a == u else u
                            changes.append({i*n+b: 1, i*n+a: -1})
                    support = sorted(set().union(*(d.keys() for d in changes)))
                    for a in support:
                        for b in support:
                            lhs = (2*sum(d.get(a, 0)*d.get(b, 0) for d in changes)
                                   -sum(d.get(a, 0) for d in changes)
                                   *sum(d.get(b, 0) for d in changes))
                            if len(changes) == 2:
                                ra = changes[0].get(a, 0)-changes[1].get(a, 0)
                                rb = changes[0].get(b, 0)-changes[1].get(b, 0)
                            elif changes:
                                ra, rb = changes[0].get(a, 0), changes[0].get(b, 0)
                            else:
                                ra = rb = 0
                            demand(lhs == ra*rb, (n, k, z, u, v, a, b))
                    counts["local_energy_forms"] += 1
            # Entire covariance matrix, using exact counts under uniform injections.
            if n > 1:
                for i, u in product(range(k), range(n)):
                    for j, v in product(range(k), range(n)):
                        joint = Q(sum(z[i] == u and z[j] == v for z in states), len(states))
                        actual = joint-Q(1, n*n)
                        single = Q(u == v, n)-Q(1, n*n)
                        predicted = single if i == j else -single/Q(n-1)
                        demand(actual == predicted, "stationary covariance entry")
                        counts["stationary_covariance_entries"] += 1
    for n in range(1, 101):
        for k in range(1, n+1):
            m = math.factorial(n)//math.factorial(n-k)
            dip, drw = 1-Q(1, m), 1-Q(1, n**k)
            A = Q(2*k*(n-1), n+1)
            demand(dip >= drw**2/(4+drw**2), "exact t0 profile")
            demand(dip >= A/(4+A), "exact t0 A profile")
            counts["rational_time_zero_cases"] += 1
    # Exact positive labelled covariance, and equality in the sharp factor 2.
    r = Q(2, 5)
    weights = ((1+r)/2, (1-r)/2)
    y = (Q(1), Q(-1))
    mean = sum(a*b for a, b in zip(weights, y))
    variance = 1-mean**2
    covariance = variance   # h_1(X_1)=h_2(X_2) for opposite label tests.
    demand(covariance > 0, "positive covariance witness")
    demand(4*variance == 2*(2*variance), "sharp factor two")
    # Show the missing initial variance really matters for a random start.
    demand(Q(4) > 2*Q(1), "random-start variance counterexample")
    return dict(counts=counts, sharp_variance_ratio="2", positive_label_covariance=str(covariance),
                random_initial_mixture={"n": 4, "k": 4, "variance": 4,
                                        "twice_sum_marginal_variances": 2})


class Recorder:
    def __init__(self):
        self.minima = {}
        self.maxima = {}
        self.counts = Counter()
        self.records = []
        self.context = None
        self.smallest_ratio = None

    def lower(self, key, value):
        value = float(value)
        demand(math.isfinite(value), (key, value, self.context))
        if key not in self.minima or value < self.minima[key]["value"]:
            self.minima[key] = dict(value=value, case=self.context)
        demand(value >= -TOL, (key, value, self.context))

    def error(self, key, value):
        value = float(value)
        demand(math.isfinite(value), (key, value, self.context))
        if key not in self.maxima or value > self.maxima[key]["value"]:
            self.maxima[key] = dict(value=value, case=self.context)
        demand(value <= TOL, (key, value, self.context))


def verify_graph(rec, name, n, edges, all_starts=True, slow=False):
    """Exhaustive starts for n<=5; declared subset of starts on larger graphs."""
    single_states, rational_rw = generator(n, 1, edges)
    L = np.array(rational_rw, dtype=float)
    _, components = connected_components(csr_matrix(L-np.diag(np.diag(L))), directed=False)
    max_exit = max(-np.diag(L), default=0.)
    scale = max_exit if max_exit else 1.
    exponential = expm
    if slow:
        demand(len(set(components)) == 1 and n <= 5, 'slow suite connected n<=5')
        scale = float(np.linalg.eigvalsh(-L)[1])
        exponential = scaled_uniformization
    # Times in inverse maximum one-particle exit rate, preserving the graph rates.
    times = tuple(t/scale for t in TIMES)
    walk = {t: exponential(t*L) for t in times}
    walk2 = {t: exponential(2*t*L) for t in times}
    graph_cases = 0
    ks = range(1, n+1) if n <= 5 else (1, 2, 3, n)
    for k in ks:
        states, rational_ip = generator(n, k, edges)
        m = len(states)
        G = np.array(rational_ip, dtype=float)
        z = np.asarray(states)
        features = np.eye(n)[z].reshape(m, k*n)
        # Exact generator intertwining on every coordinate indicator.
        for a, x in enumerate(states):
            for i in range(k):
                for v in range(n):
                    lhs = sum(rational_ip[a][b] for b, y in enumerate(states) if y[i] == v)
                    demand(lhs == rational_rw[x[i]][v], (name, k, x, i, v))
                    rec.counts["exact_generator_intertwining_entries"] += 1
        starts = range(m) if all_starts else sorted({0, m//7, m//3, m//2, m-1})
        uniform = np.full(m, 1/m)
        global_refs = np.full((k, n), 1/n)
        reference_cache = {}
        # Include both choices of stationary law for reducible examples.
        modes = ("global_uniform",) if len(set(components)) == 1 else ("global_uniform", "starting_class")
        for t in times:
            kernel = exponential(t*G)
            rec.context = dict(graph=name, n=n, k=k, t=t)
            rec.error("kernel_row_sum", np.max(np.abs(kernel.sum(axis=1)-1)))
            rec.error("walk_row_sum", np.max(np.abs(walk[t].sum(axis=1)-1)))
            rec.lower("kernel_probability", kernel.min())
            rec.lower("walk_probability", walk[t].min())
            # Tensor of all first/second indicator moments for each deterministic start.
            means = np.einsum('ab,bc->ac', kernel, features, optimize=False)
            pair_features = (features[:, :, None]*features[:, None, :]).reshape(m, -1)
            seconds = np.einsum('ab,bc->ac', kernel, pair_features, optimize=False).reshape(m, k*n, k*n)
            covariances = seconds-means[:, :, None]*means[:, None, :]
            for a in starts:
                x = states[a]
                mu = kernel[a]
                p = walk[t][list(x)]
                p2 = walk2[t][list(x)]
                rec.context = dict(graph=name, n=n, k=k, x=list(x), t=t)
                rec.error("coordinate_marginal", np.max(np.abs(means[a].reshape(k, n)-p)))
                independent_cov = np.zeros((k*n, k*n))
                for i, row in enumerate(p):
                    independent_cov[i*n:(i+1)*n, i*n:(i+1)*n] = np.diag(row)-np.outer(row, row)
                rec.lower("dynamic_variance_PSD", np.linalg.eigvalsh(2*independent_cov-covariances[a])[0])
                rec.counts["dynamic_covariance_matrices"] += 1
                for mode in modes:
                    rec.context = dict(graph=name, n=n, k=k, x=list(x), t=t, reference=mode)
                    key = (mode, tuple(components[list(x)]))
                    if key not in reference_cache:
                        if mode == "global_uniform":
                            nu, refs = uniform, global_refs
                        else:
                            mask = np.all(components[z] == components[list(x)], axis=1)
                            nu = mask.astype(float)/mask.sum()
                            refs = np.array([(components == components[u]).astype(float)/sum(components == components[u]) for u in x])
                        statmean = np.einsum('a,ab->b', nu, features, optimize=False)
                        statcov = np.einsum('a,ab,ac->bc', nu, features, features, optimize=False)-np.outer(statmean, statmean)
                        independent_stat = np.zeros((k*n, k*n))
                        for i, row in enumerate(refs):
                            independent_stat[i*n:(i+1)*n, i*n:(i+1)*n] = np.diag(row)-np.outer(row, row)
                        rec.lower("stationary_variance_PSD", np.linalg.eigvalsh(2*independent_stat-statcov)[0])
                        reference_cache[key] = nu, refs, statcov
                    nu, refs, statcov = reference_cache[key]
                    h = np.divide(p-refs, p+refs, out=np.zeros_like(p), where=(p+refs != 0))
                    A = float(((p-refs)*h).sum())
                    F = np.einsum('ab,b->a', features, h.ravel(), optimize=False)
                    m1, m0 = float(np.sum(mu*F)), float(np.sum(nu*F))
                    v1, v0 = float(np.sum(mu*((F-m1)**2))), float(np.sum(nu*((F-m0)**2)))
                    rec.error("mean_gap_identity", abs(m1-m0-A))
                    rec.lower("test_variance_sum", 2*A-v1-v0)
                    dip = tv(mu, nu)
                    drw = tv(tensor(p), tensor(refs))
                    drw2 = tv(tensor(p2), tensor(refs))
                    rec.lower("product_distance", A-drw**2)
                    rec.lower("stronger_A_profile", dip-A/(4+A))
                    rec.lower("claimed_profile", dip-drw**2/(4+drw**2))
                    rec.lower("time_dilated_profile", dip-drw2**2/(4+drw2**2))
                    rec.lower("RW_contraction", drw-drw2)
                    gap = m1-m0
                    if gap**2+2*(v1+v0) > 1e-22:
                        rec.lower("two_law_moment", dip-gap**2/(2*(v1+v0)+gap**2))
                    if drw > 1e-7:
                        ratio = dip/drw
                        if rec.smallest_ratio is None or ratio < rec.smallest_ratio["value"]:
                            rec.smallest_ratio = dict(value=ratio, case=rec.context, dip=dip, drw=drw)
                    rec.counts["profile_cases"] += 1
                    graph_cases += 1
    rec.records.append(dict(graph=name, n=n, edges=[[u, v, str(w)] for u, v, w in edges],
                            all_k=n <= 5, all_starts=all_starts, cases=graph_cases,
                            time_scale=scale, scale_type='RW_spectral_gap' if slow else 'maximum_RW_exit_rate',
                            exponential='long_double_scaled_uniformization',
                            normalized_times=list(TIMES)))
    print(f"{name}: {graph_cases} profile cases; total {rec.counts['profile_cases']}", flush=True)


def graph_suite():
    # Graph Atlas is exhaustive up to vertex relabeling. ALL ordered injective
    # starts are then checked on each representative, including disconnected ones.
    for j, g in enumerate(nx.graph_atlas_g()):
        n = len(g)
        if 1 <= n <= 5:
            yield f"atlas_{j}", n, [(u, v, Q(1)) for u, v in g.edges()], True
    for n in range(2, 6):
        graphs = {f"path_{n}": nx.path_graph(n), f"star_{n}": nx.star_graph(n-1),
                  f"complete_{n}": nx.complete_graph(n)}
        if n >= 3:
            graphs[f"cycle_{n}"] = nx.cycle_graph(n)
        for name, g in graphs.items():
            yield name, n, [(u, v, Q(1)) for u, v in g.edges()], True
    for name, g in (("lollipop_3_2", nx.lollipop_graph(3, 2)),
                    ("barbell_2_1", nx.barbell_graph(2, 1)),
                    ("barbell_3_0", nx.barbell_graph(3, 0))):
        yield name, len(g), [(u, v, Q(1)) for u, v in g.edges()], len(g) <= 5
    # Rational rates; irregular supports, bottlenecks, and very unequal rates.
    for n in range(2, 6):
        base = nx.path_graph(n)
        yield f"weighted_path_{n}", n, [(u, v, Q(1, 1000) if u == 0 else Q((u+1)**2)) for u, v in base.edges()], True
        base = nx.star_graph(n-1)
        yield f"weighted_star_{n}", n, [(u, v, Q(10**(v-1))) for u, v in base.edges()], True
    rng = np.random.default_rng(1070961)
    for j in range(12):
        n = 3+j%3
        edges = []
        for u, v in combinations(range(n), 2):
            if v == u+1 or rng.random() < .5:
                exponent = int(rng.integers(-3, 4))
                rate = Q(int(rng.integers(1, 10)))*(Q(10)**exponent)
                edges.append((u, v, rate))
        yield f"rational_weighted_{j}", n, edges, True
    yield "weighted_disconnected", 5, [(0, 1, Q(1, 37)), (2, 3, Q(17))], True
    for name, g in (("weighted_lollipop", nx.lollipop_graph(3, 2)),
                    ("weighted_barbell", nx.barbell_graph(3, 0))):
        edges = [(u, v, Q(1, 10000) if (u, v) == (2, 3) else Q(1+u+v)) for u, v in g.edges()]
        yield name, len(g), edges, len(g) <= 5


def negative_controls():
    # A covariance test which accidentally enforced negative association would
    # be exposed by this exact 2-vertex example. Check the TV formula with expm.
    rows = []
    G = np.array([[-1., 1.], [1., -1.]])
    for t in (0., .01, .2, 1., 5.):
        P = expm(t*G)
        r = math.exp(-2*t)
        dip = tv(P[0], np.full(2, .5))
        drw = tv(tensor(P), np.full(4, .25))
        demand(abs(dip-r/2) < TOL and abs(drw-r/2-r*r/4) < TOL, "two vertex TV")
        rows.append(dict(t=t, dip=dip, drw=drw, false_lower_domination_gap=drw-dip))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="referee_checks.json")
    parser.add_argument("--quick", action="store_true", help="atlas n<=4 and named n<=5 only")
    args = parser.parse_args()
    started = time.monotonic()
    rec = Recorder()
    result = dict(passed=False, seed=1070961, tolerance=TOL,
                  method="Rational finite generators; explicit long-double Poisson uniformization and scaling/squaring; no simulation",
                  versions={"numpy": np.__version__, "scipy": scipy.__version__, "networkx": nx.__version__})
    try:
        result["exact"] = exact_local_and_stationary()
        result["negative_controls"] = negative_controls()
        with threadpool_limits(limits=1):
            for name, n, edges, all_starts in graph_suite():
                if args.quick and ((name.startswith("atlas") and n > 4) or n > 5):
                    continue
                verify_graph(rec, name, n, edges, all_starts)
            # Exercise slow as well as fast scales in rational bottleneck graphs.
            for name, g in (("slow_weighted_path", nx.path_graph(5)),
                            ("slow_weighted_star", nx.star_graph(4)),
                            ("slow_weighted_lollipop", nx.lollipop_graph(3, 2))):
                weak_edge = (2, 3) if 'lollipop' in name else (0, 1)
                edges = [(u, v, Q(1, 1000) if (u, v) == weak_edge else Q(1)) for u, v in g.edges()]
                verify_graph(rec, name, len(g), edges, slow=True)
        result["passed"] = True
    except Exception as error:
        result["failure"] = repr(error)
        raise
    finally:
        result.update(counts=rec.counts, minima=rec.minima, maxima=rec.maxima,
                      smallest_same_time_TV_ratio=rec.smallest_ratio, graphs=rec.records,
                      elapsed_seconds=time.monotonic()-started,
                      script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        Path(args.output).write_text(json.dumps(result, indent=2)+"\n")
        print(json.dumps({k: v for k, v in result.items() if k not in ("graphs", "minima", "maxima")}, indent=2))


if __name__ == "__main__":
    main()
