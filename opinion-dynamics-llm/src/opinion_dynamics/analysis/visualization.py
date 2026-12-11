"""M13.1 — Visualizzazione offline delle traiettorie e distribuzioni.

Il modulo legge archivi: non crea agenti, non usa RNG e non esegue il modello.
"""
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from statistics import mean, pvariance

from opinion_dynamics.classical.events import EventCollector


@dataclass(frozen=True, slots=True)
class OpinionSeries:
    """Una riga per stato, con tempo esatto e ordine degli ID esplicito."""
    agent_ids: tuple[int, ...]
    times: tuple[Fraction, ...]
    opinions: tuple[tuple[float, ...], ...]


def collect_opinion_series(archive: EventCollector) -> OpinionSeries:
    """Ricostruisce le opinioni dopo ogni batch, incluso lo stato iniziale."""
    if archive.failed:
        raise ValueError("Archivio fallito: escluso dalla visualizzazione ordinaria")

    agent_ids = archive.topology.agent_ids
    events = archive.events
    times = []
    opinions = []
    for step, snapshot in archive.replay():
        normalized_time = Fraction(0) if step == 0 else events[step - 1].normalized_time
        times.append(normalized_time)
        opinions.append(tuple(snapshot[agent_id] for agent_id in agent_ids))

    return OpinionSeries(agent_ids, tuple(times), tuple(opinions))


def plot_trajectories(series: OpinionSeries, *, title: str):
    """Una traiettoria per agente; asse orizzontale in tau, non in batch."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    times = [float(time) for time in series.times]
    for index, agent_id in enumerate(series.agent_ids):
        agent_opinions = [row[index] for row in series.opinions]
        axis.plot(times, agent_opinions, label=f"Agente {agent_id}", linewidth=1.3)
    axis.set(title=title, xlabel="Tempo normalizzato τ", ylabel="Opinione", ylim=(-0.02, 1.02))
    axis.grid(alpha=0.2)
    if len(series.agent_ids) <= 12:
        axis.legend(ncol=2, fontsize=8)
    return figure


def plot_distributions(series: OpinionSeries, *, title: str):
    """Istogrammi iniziale/finale con stessi bordi e conteggi assoluti."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    bin_edges = [index / 10 for index in range(11)]
    for axis, opinions, label in zip(axes, (series.opinions[0], series.opinions[-1]), ("Iniziale", "Ultima registrata")):
        axis.hist(opinions, bins=bin_edges, edgecolor="white")
        axis.set(title=f"{label}\nMedia={mean(opinions):.4f}; varianza={pvariance(opinions):.4f}", xlabel="Opinione", xlim=(0, 1))
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Numero di agenti")
    figure.suptitle(title)
    return figure


def save_visualizations(archive: EventCollector, output_dir: str | Path, *, title: str) -> None:
    """Esporta due figure PNG; non modifica l'archivio."""
    import matplotlib.pyplot as plt

    series = collect_opinion_series(archive)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    for filename, plot in (("trajectories.png", plot_trajectories), ("distributions.png", plot_distributions)):
        figure = plot(series, title=title)
        try:
            figure.savefig(output_dir / filename, dpi=160)
        finally:
            plt.close(figure)
