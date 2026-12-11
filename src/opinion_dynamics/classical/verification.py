"""Controlli strutturali di completamento, non validazione del modello."""
from fractions import Fraction
from opinion_dynamics.classical.events import EventCollector


def verify_completed_run(archive: EventCollector, horizon: int | Fraction,
                         batch_size: int) -> None:
    """Verifica un archivio rispetto all'orizzonte e al protocollo attesi.

    Il chiamante deve fornire i valori previsti dal protocollo originale.
    Non dimostra che le formule o le esposizioni siano scientificamente corrette.
    """
    if type(horizon) not in (int, Fraction) or horizon < 0:
        raise ValueError('Orizzonte esatto non negativo richiesto')
    n = len(archive.topology.agent_ids)
    if type(batch_size) is not int or not 1 <= batch_size <= n:
        raise ValueError('Dimensione batch non valida')
    expected = Fraction(horizon) * n / batch_size
    if expected.denominator != 1:
        raise ValueError('Orizzonte non raggiungibile con batch interi')
    if archive.failed:
        raise ValueError('Esecuzione fallita')
    events = archive.events
    if len(events) != expected:
        raise ValueError('Numero di batch diverso da quello atteso')
    for k, event in enumerate(events, 1):
        if (event.step != k or len(event.batch) != batch_size
                or event.normalized_time != Fraction(k * batch_size, n)):
            raise ValueError('Evento incompatibile con il protocollo atteso')
