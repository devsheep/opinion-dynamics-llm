from fractions import Fraction
from random import Random

import pytest

from opinion_dynamics.classical.deffuant import DeffuantDynamics
from opinion_dynamics.core.domain import Topology
from opinion_dynamics.classical.events import EventCollector
from opinion_dynamics.classical.scheduler import Scheduler
from opinion_dynamics.analysis.visualization import collect_opinion_series, save_visualizations


def make_archive(tmp_path):
    initial_opinions = {20: .25, 10: .5, 30: .75}
    scheduler = Scheduler(initial_opinions, Topology(initial_opinions), DeffuantDynamics(.5, .25, Random(42)))
    scheduler.run_until(2)
    path = tmp_path / 'events.json'
    scheduler.save_events(path)
    return EventCollector.load(path), path


def test_exact_times_and_agent_order(tmp_path):
    archive, _ = make_archive(tmp_path)
    series = collect_opinion_series(archive)
    assert series.agent_ids == (20, 10, 30)
    assert series.times == (Fraction(0), Fraction(2, 3), Fraction(4, 3), Fraction(2))
    assert series.opinions[0] == (.25, .5, .75)
    for step, row in enumerate(series.opinions):
        assert row == tuple(archive.state_at(step)[agent_id] for agent_id in series.agent_ids)


def test_reject_failed_archive(tmp_path):
    archive, _ = make_archive(tmp_path)
    archive.mark_failed()
    with pytest.raises(ValueError):
        collect_opinion_series(archive)


def test_initial_only(tmp_path):
    archive, _ = make_archive(tmp_path)
    initial_only = EventCollector(archive.initial_state, archive.topology)
    series = collect_opinion_series(initial_only)
    assert series.times == (Fraction(0),)
    assert len(series.opinions) == 1


def test_export_png_without_mutating_log(tmp_path):
    pytest.importorskip('matplotlib')
    archive, path = make_archive(tmp_path)
    original_bytes = path.read_bytes()
    original_events = archive.events
    output = tmp_path / 'figures'
    save_visualizations(archive, output, title='Test')
    for filename in ('trajectories.png', 'distributions.png'):
        assert (output / filename).read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    assert archive.events == original_events
    assert path.read_bytes() == original_bytes
    with pytest.raises(FileExistsError):
        save_visualizations(archive, output, title='Test')
