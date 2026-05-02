from __future__ import annotations

from collections import defaultdict
import math
import networkx as nx
import numpy as np


def run_dc(G: nx.Graph) -> dict:
    return {n: float(d) for n, d in G.degree()}


def run_h(G: nx.Graph) -> dict:
    out = {}
    for n in G.nodes():
        vals = sorted([G.degree(v) for v in G.neighbors(n)], reverse=True)
        h = 0
        for i, val in enumerate(vals, start=1):
            if val >= i:
                h = i
        out[n] = float(h)
    return out


def run_nd(G: nx.Graph) -> dict:
    return {n: float(sum(G.degree(v) for v in G.neighbors(n))) for n in G.nodes()}


def run_slc(G: nx.Graph) -> dict:
    nd = run_nd(G)
    return {n: float(sum(nd.get(v, 0.0) for v in G.neighbors(n)) + G.degree(n)) for n in G.nodes()}


def run_laspn(G: nx.Graph) -> dict:
    deg = dict(G.degree())
    out = {}
    for u in G.nodes():
        score = deg[u]
        for v in G.neighbors(u):
            denom = deg[u] + deg[v]
            w = 0.0 if denom == 0 else 2.0 * deg[u] * deg[v] / denom
            score += w
        out[u] = float(score)
    return out


def run_bc(G: nx.Graph) -> dict:
    if G.number_of_nodes() > 5000:
        k = min(1000, G.number_of_nodes())
        return nx.betweenness_centrality(G, k=k, seed=42)
    return nx.betweenness_centrality(G)


def run_cc(G: nx.Graph) -> dict:
    return nx.closeness_centrality(G)


def run_pr(G: nx.Graph) -> dict:
    return nx.pagerank(G, alpha=0.85)


def run_ks(G: nx.Graph) -> dict:
    return {n: float(v) for n, v in nx.core_number(G).items()}


def run_glc(G: nx.Graph, lam: float = 0.5) -> dict:
    deg = dict(G.degree())
    core = nx.core_number(G)
    return {n: float(deg[n] + lam * sum(core[v] for v in G.neighbors(n))) for n in G.nodes()}


def run_dkbc(G: nx.Graph) -> dict:
    deg = dict(G.degree())
    core = nx.core_number(G)
    return {n: float((deg[n] + 1.0) * (core[n] + 1.0)) for n in G.nodes()}


def run_cagm(G: nx.Graph) -> dict:
    # Benchmark adapter: gravity-style local mass × distance attenuation.
    deg = dict(G.degree())
    core = nx.core_number(G)
    mass = {n: (deg[n] + 1.0) * (core[n] + 1.0) for n in G.nodes()}
    out = {}
    for u in G.nodes():
        lengths = nx.single_source_shortest_path_length(G, u, cutoff=3)
        score = 0.0
        for v, d in lengths.items():
            if u == v or d == 0:
                continue
            score += (mass[u] * mass[v]) / (d * d)
        out[u] = float(score)
    return out


def run_csrm(G: nx.Graph) -> dict:
    # Unified adapter for core-shell relevance. The faithful exploratory version is preserved in legacy notebooks.
    deg = dict(G.degree())
    core = nx.core_number(G)
    neigh_core = {n: sum(core[v] for v in G.neighbors(n)) for n in G.nodes()}
    return {n: float(core[n] * (deg[n] + 1.0) + neigh_core[n]) for n in G.nodes()}


def run_mdc(G: nx.Graph) -> dict:
    deg = run_dc(G)
    h = run_h(G)
    pr = run_pr(G)
    return {n: float(deg[n] + h[n] + G.number_of_nodes() * pr[n]) for n in G.nodes()}


def run_mv(G: nx.Graph) -> dict:
    # Community-aware bridge vitality approximation.
    if G.number_of_edges() == 0:
        return {n: 0.0 for n in G.nodes()}
    communities = list(nx.algorithms.community.greedy_modularity_communities(G))
    cidx = {}
    for i, c in enumerate(communities):
        for n in c:
            cidx[n] = i
    out = {}
    for n in G.nodes():
        touched = {cidx.get(v) for v in G.neighbors(n)}
        inter = sum(1 for v in G.neighbors(n) if cidx.get(v) != cidx.get(n))
        out[n] = float(len(touched) * (inter + 1) * (G.degree(n) + 1))
    return out
