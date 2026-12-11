from fractions import Fraction
from pathlib import Path

import pytest

from opinion_dynamics.core.domain import StateSnapshot, Topology, UpdateBatch
from opinion_dynamics.classical.events import EventCollector, InteractionEvent
from opinion_dynamics.classical.opinion_model import UpdateResult
from opinion_dynamics.analysis.network_visualization import (
    build_potential_graph, build_exposure_graph, save_network_visualization,
)

nx = pytest.importorskip('networkx')


def make_archive():
    archive = EventCollector(StateSnapshot({20: .25, 10: .5, 30: .75}), Topology([20, 10, 30]))
    archive.record(InteractionEvent(1, Fraction(2, 3), UpdateBatch([20, 10]),
                                    UpdateResult({20: .3, 10: .45}, {20: [10], 10: []})))
    archive.record(InteractionEvent(2, Fraction(4, 3), UpdateBatch([20, 10]),
                                    UpdateResult({20: .3, 10: .45}, {20: [10], 10: [20]})))
    return archive


def test_potential_complete_undirected():
    graph = build_potential_graph(make_archive())
    assert tuple(graph.nodes) == (20, 10, 30)
    assert not graph.is_directed()
    assert graph.number_of_edges() == 3
    assert nx.number_of_selfloops(graph) == 0


def test_direction_weights_and_isolated_agents():
    graph = build_exposure_graph(make_archive())
    assert graph.is_directed()
    assert graph[10][20]['weight'] == 2
    assert graph[20][10]['weight'] == 1
    assert graph.degree(30) == 0
    assert graph.nodes[20]['opinion'] == .3


def test_window_excludes_left_includes_right():
    archive = make_archive()
    first = build_exposure_graph(archive, end_time=Fraction(2, 3))
    last = build_exposure_graph(archive, start_time=Fraction(2, 3), end_time=Fraction(4, 3))
    assert list(first.edges(data='weight')) == [(10, 20, 1)]
    assert set(last.edges(data='weight')) == {(10, 20, 1), (20, 10, 1)}


def test_zero_window_and_initial_opinions():
    graph = build_exposure_graph(make_archive(), end_time=0)
    assert graph.number_of_edges() == 0
    assert graph.nodes[20]['opinion'] == .25


def test_reject_invalid_times_and_failed_archive():
    archive = make_archive()
    for kwargs in ({'end_time': 1}, {'end_time': 2}, {'start_time': -1}, {'start_time': 1, 'end_time': 0}):
        with pytest.raises(ValueError):
            build_exposure_graph(archive, **kwargs)
    with pytest.raises(TypeError):
        build_exposure_graph(archive, end_time=1.0)
    archive.mark_failed()
    with pytest.raises(ValueError):
        build_exposure_graph(archive)


def test_real_archives_agree_with_event_counts():
    root = Path(__file__).resolve().parents[1] / "examples" / "classical"
    for directory in ('deffuant_demo_output', 'hk_demo_output'):
        archive = EventCollector.load(root / directory / 'epsilon_0.125.json')
        graph = build_exposure_graph(archive)
        assert {(u, v): w for u, v, w in graph.edges(data='weight')} == archive.exposure_counts()
        assert graph.graph['end_time'] == 100


def test_export_does_not_change_archive(tmp_path):
    pytest.importorskip('matplotlib')
    archive = make_archive()
    path = tmp_path / 'archive.json'
    archive.save(path)
    original_bytes = path.read_bytes()
    output = tmp_path / 'networks.png'
    save_network_visualization(archive, output, title='Test')
    assert output.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    archive.save(path)
    assert path.read_bytes() == original_bytes
    with pytest.raises(FileExistsError):
        save_network_visualization(archive, output, title='Test')
