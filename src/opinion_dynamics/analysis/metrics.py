"""M32.1: descriptive metrics on snapshots, independent of simulation engines."""
from dataclasses import dataclass
from math import isfinite, sqrt, pi
from statistics import stdev, mean, pvariance
from typing import Mapping, Iterable

import networkx as nx
import numpy as np

from opinion_dynamics.core.domain import StateSnapshot


def scott_bandwidth(initial: StateSnapshot) -> float:
    """Calibrate once per paired initial population; reject degenerate calibration."""
    values = tuple(initial.opinions.values())
    if len(values) < 2 or max(values) == min(values):
        raise ValueError('Scott calibration requires at least two distinct initial opinions')
    return stdev(values) * len(values) ** (-.2)


@dataclass(frozen=True)
class PolarizationMeasure:
    bandwidth: float
    alpha: float = .5
    grid_size: int = 1001

    def __post_init__(self):
        if not isfinite(self.bandwidth) or self.bandwidth <= 0:
            raise ValueError('Positive finite bandwidth required')
        if not isfinite(self.alpha) or not .25 <= self.alpha <= 1:
            raise ValueError('DER alpha must be between .25 and 1')
        if type(self.grid_size) is not int or self.grid_size < 101:
            raise ValueError('Expected at least 101 grid points')
        if (self.grid_size - 1) * self.bandwidth < 10:
            raise ValueError('Grid too coarse for bandwidth; increase grid_size')

    def density(self, state: StateSnapshot):
        """Gaussian KDE reflected at 0 and 1, each kernel normalized on [0,1]."""
        x = np.linspace(0., 1., self.grid_size)
        values = np.asarray(list(state.opinions.values()))
        h = self.bandwidth
        centers = (values, -values, 2-values)
        kernels = sum(np.exp(-.5*((x[:, None]-c[None, :])/h)**2)
                      for c in centers) / (sqrt(2*pi)*h)
        w = np.full(x.shape, 1/(self.grid_size-1))
        w[[0,-1]] *= .5
        kernels /= np.sum(kernels*w[:, None], axis=0)
        return x, kernels.mean(axis=1), w

    def __call__(self, state: StateSnapshot) -> float:
        """Trapezoid quadrature, exact empirical consensus handled separately.

        Positive fixed bandwidth creates a nonzero near-consensus smoothing floor.
        No claim of continuity at the special-case exact consensus value.
        """
        values = state.opinions.values()
        if max(values) == min(values):
            return 0.
        x, f, w = self.density(state)
        mass = f*w
        moment = x*mass
        left_mass, left_moment = np.cumsum(mass), np.cumsum(moment)
        distances = (x*left_mass-left_moment +
                     moment.sum()-left_moment-x*(mass.sum()-left_mass))
        return float(np.sum(w*f**(1+self.alpha)*np.maximum(distances,0)))


def selectivity(state: StateSnapshot, focal: int, available: Iterable[int],
                selected: Iterable[int]) -> float | None:
    """Relative to uniform choice from all available non-self candidates."""
    a, s = tuple(available), tuple(selected)
    if (focal in a or len(set(a)) != len(a) or len(set(s)) != len(s)
            or not set(s).issubset(a)):
        raise ValueError('Invalid opportunity/selection set')
    if not s:
        return None
    return mean(abs(state[focal]-state[j]) for j in a) - mean(
        abs(state[focal]-state[j]) for j in s)


def network_metrics(ids: Iterable[int], edges: Mapping[tuple[int,int], int],
                    state: StateSnapshot) -> dict:
    """Weighted undirected graph; deterministic greedy modularity partition.

    All nodes retained; report coverage/density and ideological composition to
    avoid interpreting high Q on sparse graphs as evidence of echo chambers.
    """
    ids = sorted(ids)
    if set(ids) != set(state.opinions) or len(ids) != len(set(ids)):
        raise ValueError('Graph population does not match state')
    g = nx.Graph()
    g.add_nodes_from(ids)
    for (i,j), weight in sorted(edges.items()):
        if i >= j or i not in g or j not in g or type(weight) is not int or weight <= 0:
            raise ValueError('Expected canonical positive weighted edges')
        g.add_edge(i,j,weight=weight)
    active = sum(d>0 for _,d in g.degree())
    result = dict(edge_count=g.number_of_edges(), interaction_count=sum(edges.values()),
                  active_nodes=active, density=nx.density(g), modularity=None,
                  communities=[], within_community_distance=None)
    if not edges:
        return result
    groups = sorted((sorted(c) for c in nx.community.greedy_modularity_communities(g, weight='weight')),
                    key=lambda c: (c[0],len(c)))
    result['modularity'] = nx.community.modularity(g, groups, weight='weight')
    result['communities'] = groups
    distances = [abs(state[i]-state[j]) for c in groups for k,i in enumerate(c) for j in c[k+1:]]
    result['within_community_distance'] = mean(distances) if distances else None
    return result


def opinion_metrics(state: StateSnapshot, measure: PolarizationMeasure) -> dict:
    v = tuple(state.opinions.values())
    return {'der': measure(state), 'mean': mean(v), 'variance': pvariance(v)}
