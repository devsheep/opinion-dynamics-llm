"""Adattatore ai modelli reali per la suite matematica M9.8."""
import pytest
from deffuant import DeffuantOpinionModel
from hk import HKOpinionModel
from domain import StateSnapshot, Topology, UpdateBatch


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
