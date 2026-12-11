"""M11.1: Hegselmann–Krause scalare, omogeneo e sincrono."""
from dataclasses import dataclass
from statistics import mean

from opinion_dynamics.core.domain import StateSnapshot, Topology, UpdateBatch, _validate_opinion
from opinion_dynamics.classical.opinion_model import SynchronousOpinionModel, UpdateResult
from opinion_dynamics.classical.scheduling import SynchronousDynamics


@dataclass(frozen=True, slots=True)
class HKOpinionModel(SynchronousOpinionModel):
    epsilon: float

    def __post_init__(self) -> None:
        object.__setattr__(self, 'epsilon', _validate_opinion(self.epsilon))

    def _compute_updates(self, batch: UpdateBatch, state: StateSnapshot,
                         topology: Topology) -> UpdateResult:
        updates = {}
        exposures = {}

        # Tutte le letture usano lo stesso snapshot pre-batch.
        for agent_id in batch.participants:
            current_opinion = state[agent_id]
            compatible_neighbors = []
            for neighbor_id in topology.neighbors(agent_id):
                opinion_distance = abs(current_opinion - state[neighbor_id])
                if opinion_distance <= self.epsilon:
                    compatible_neighbors.append(neighbor_id)

            # Auto-inclusione nella media, ma non nelle esposizioni sociali.
            confidence_opinions = [current_opinion]
            for neighbor_id in compatible_neighbors:
                confidence_opinions.append(state[neighbor_id])

            new_opinion = mean(confidence_opinions)
            updates[agent_id] = new_opinion
            exposures[agent_id] = compatible_neighbors

        return UpdateResult(updates, exposures)


class HKDynamics(SynchronousDynamics):
    """Composizione con scheduling globale deterministico."""
    __slots__ = ()

    def __init__(self, epsilon: float) -> None:
        super().__init__(HKOpinionModel(epsilon))
