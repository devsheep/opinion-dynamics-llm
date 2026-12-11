"""M10.1: Deffuant–Weisbuch classico, scalare e simmetrico."""
from dataclasses import dataclass
from random import Random

from opinion_dynamics.core.domain import StateSnapshot, Topology, UpdateBatch, _validate_opinion
from opinion_dynamics.classical.opinion_model import PairwiseOpinionModel, UpdateResult
from opinion_dynamics.classical.scheduling import PairwiseDynamics


@dataclass(frozen=True, slots=True)
class DeffuantOpinionModel(PairwiseOpinionModel):
    epsilon: float
    mu: float

    def __post_init__(self) -> None:
        epsilon = _validate_opinion(self.epsilon)
        mu = _validate_opinion(self.mu)
        if not 0 < mu <= .5:
            raise ValueError('mu deve appartenere a (0, 0.5]')
        object.__setattr__(self, 'epsilon', epsilon)
        object.__setattr__(self, 'mu', mu)

    def _compute_updates(self, batch: UpdateBatch, state: StateSnapshot,
                         topology: Topology) -> UpdateResult:
        first_agent_id, second_agent_id = batch.participants
        first_opinion = state[first_agent_id]
        second_opinion = state[second_agent_id]
        opinion_distance = abs(first_opinion - second_opinion)

        # La soglia è stretta; l'incontro avviene anche senza influenza.
        if opinion_distance < self.epsilon:
            opinion_shift = self.mu * (second_opinion - first_opinion)
            first_new_opinion = first_opinion + opinion_shift
            second_new_opinion = second_opinion - opinion_shift
        else:
            first_new_opinion = first_opinion
            second_new_opinion = second_opinion

        updates = {
            first_agent_id: first_new_opinion,
            second_agent_id: second_new_opinion,
        }
        exposures = {
            first_agent_id: [second_agent_id],
            second_agent_id: [first_agent_id],
        }
        return UpdateResult(updates, exposures)


class DeffuantDynamics(PairwiseDynamics):
    """Composizione del modello con campionamento uniforme delle coppie."""
    __slots__ = ()

    def __init__(self, epsilon: float, mu: float, rng: Random) -> None:
        super().__init__(DeffuantOpinionModel(epsilon, mu), rng)
