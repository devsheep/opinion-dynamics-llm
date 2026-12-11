"""Adattatore ai modelli reali per la suite matematica M9.8."""
import pytest
from opinion_dynamics.classical.deffuant import DeffuantOpinionModel
from opinion_dynamics.classical.hk import HKOpinionModel
from opinion_dynamics.core.domain import StateSnapshot, Topology, UpdateBatch


@pytest.fixture
def compute():
    def run(model, opinions, batch, *, epsilon, mu=None):
        if model == 'hk':
            concrete = HKOpinionModel(epsilon)
        elif model == 'deffuant':
            concrete = DeffuantOpinionModel(epsilon, mu)
        else:
            raise ValueError(f'Modello sconosciuto: {model}')
        return concrete.compute_updates(
            UpdateBatch(batch), StateSnapshot(opinions), Topology(opinions))
    return run
