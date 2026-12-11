"""Test di riferimento M9.8 — modelli classici, senza implementazione del simulatore.

Adattare in conftest.py la fixture `compute` al codice che verrà scritto.
La fixture restituisce una funzione con contratto:
    compute(model, opinions, batch, *, epsilon, mu=None) -> UpdateResult
`opinions` è un dict[int, float], `batch` una lista di ID. L'adattatore
costruisce snapshot, topologia completa e modello configurato; UpdateResult
espone .updates e .exposures (mappa ricevente -> lista di interlocutori).
La fixture non deve sostituire le formule del simulatore con formule proprie.
Test progettati, non eseguiti contro un'implementazione reale.
"""
import pytest
from statistics import mean, pvariance

TOL = 1e-12


@pytest.mark.parametrize("initial,epsilon,mu,expected", [
    pytest.param((.25, .75), .60, .25, (.375, .625), id="D01-influenza"),
    pytest.param((.25, .75), .40, .25, (.25, .75), id="D02-distanza"),
    pytest.param((.25, .75), .50, .25, (.25, .75), id="D03-soglia-stretta"),
    pytest.param((.25, .75), .60, .50, (.50, .50), id="D04-compromesso-massimo"),
    pytest.param((.40, .40), .60, .25, (.40, .40), id="D05-identiche"),
    pytest.param((0., 1.), 1., .50, (0., 1.), id="D06-estremi"),
])
def test_deffuant_examples(compute, initial, epsilon, mu, expected):
    result = compute("deffuant", dict(enumerate(initial)), [0, 1], epsilon=epsilon, mu=mu)
    assert result.updates == pytest.approx(dict(enumerate(expected)), abs=TOL, rel=0)
    # Anche gli incontri senza influenza devono comparire nelle esposizioni.
    assert result.exposures == {0: [1], 1: [0]}


@pytest.mark.parametrize("initial,epsilon,mu", [
    ((.125, .375, .875), .5, .25),
    ((.875, .125, .5), .875, .5),
    ((.125, .875, .5), .5, .125),
    ((.25, .25, 1.), .25, .5),
])
def test_deffuant_invariants(compute, initial, epsilon, mu):
    before = dict(enumerate(initial))
    result = compute("deffuant", before.copy(), [0, 1], epsilon=epsilon, mu=mu)
    reverse = compute("deffuant", before.copy(), [1, 0], epsilon=epsilon, mu=mu)
    assert set(result.updates) == {0, 1}
    assert result.updates == pytest.approx(reverse.updates, abs=TOL, rel=0)
    after = before | result.updates
    assert all(0 <= x <= 1 for x in after.values())
    assert mean(after.values()) == pytest.approx(mean(before.values()), abs=TOL, rel=0)
    assert pvariance(after.values()) <= pvariance(before.values()) + TOL
    d = abs(before[0] - before[1])
    expected_d = (1 - 2*mu)*d if d < epsilon else d
    assert abs(after[0] - after[1]) == pytest.approx(expected_d, abs=TOL, rel=0)
    assert result.exposures == {0: [1], 1: [0]}


@pytest.mark.parametrize("initial,epsilon,expected,exposures", [
    pytest.param((0., .5, 1.), 1., (.5, .5, .5), {0:[1,2], 1:[0,2], 2:[0,1]}, id="HK01-consenso"),
    pytest.param((0., .5, 1.), .2, (0., .5, 1.), {0:[], 1:[], 2:[]}, id="HK02-isolati"),
    pytest.param((.1, .3, .7, .9), .3, (.2, .2, .8, .8), {0:[1], 1:[0], 2:[3], 3:[2]}, id="HK03-cluster"),
    pytest.param((0., .25, .5), .25, (.125, .25, .375), {0:[1], 1:[0,2], 2:[1]}, id="HK04-sincronia-soglia"),
])
def test_hk_examples(compute, initial, epsilon, expected, exposures):
    before = dict(enumerate(initial))
    batch = list(before)
    result = compute("hk", before.copy(), batch, epsilon=epsilon)
    reverse = compute("hk", before.copy(), batch[::-1], epsilon=epsilon)
    assert result.updates == pytest.approx(dict(enumerate(expected)), abs=TOL, rel=0)
    assert result.updates == pytest.approx(reverse.updates, abs=TOL, rel=0)
    # L'ordine delle esposizioni non ha significato nella media sincrona.
    assert {i: sorted(v) for i,v in result.exposures.items()} == exposures
    assert all(min(initial) - TOL <= v <= max(initial) + TOL for v in result.updates.values())
