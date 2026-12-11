"""M13.2 — Reti offline, senza influire sulla dinamica o sul replay."""
from collections import Counter
from fractions import Fraction
from pathlib import Path

from opinion_dynamics.classical.events import EventCollector


def build_potential_graph(archive: EventCollector):
    """Topologia statica non orientata; conserva anche i nodi isolati."""
    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(archive.topology.agent_ids)
    for agent_id in archive.topology.agent_ids:
        for neighbor_id in archive.topology.neighbors(agent_id):
            graph.add_edge(agent_id, neighbor_id)
    return graph


def build_exposure_graph(
    archive: EventCollector,
    *,
    start_time: int | Fraction = 0,
    end_time: int | Fraction | None = None,
):
    """Esposizioni in (start_time, end_time]; colore = opinione a end_time.

    L'estremo finale deve essere uno stato registrato. Gli estremi sono esatti;
    start_time può cadere fra due batch, senza interpolare gli eventi.
    """
    import networkx as nx

    if archive.failed:
        raise ValueError("Archivio fallito: escluso dalla visualizzazione ordinaria")
    events = archive.events
    last_time = events[-1].normalized_time if events else Fraction(0)
    if end_time is None:
        end_time = last_time
    if type(start_time) not in (int, Fraction) or type(end_time) not in (int, Fraction):
        raise TypeError("Tempi esatti: usare int o Fraction")
    start_time = Fraction(start_time)
    end_time = Fraction(end_time)
    if not 0 <= start_time <= end_time <= last_time:
        raise ValueError("Finestra esterna all'archivio o invertita")

    end_step = 0
    counts = Counter()
    for event in events:
        if event.normalized_time > end_time:
            break
        end_step = event.step
        if event.normalized_time <= start_time:
            continue
        for receiver_id, source_ids in event.exposures.items():
            for source_id in source_ids:
                counts[(source_id, receiver_id)] += 1

    recorded_time = events[end_step - 1].normalized_time if end_step else Fraction(0)
    if recorded_time != end_time:
        raise ValueError("end_time deve coincidere con uno stato registrato")

    snapshot = archive.state_at(end_step)
    graph = nx.DiGraph(start_time=start_time, end_time=end_time)
    for agent_id in archive.topology.agent_ids:
        graph.add_node(agent_id, opinion=snapshot[agent_id])
    for (source_id, receiver_id), count in counts.items():
        graph.add_edge(source_id, receiver_id, weight=count)
    return graph


def plot_social_networks(
    archive: EventCollector,
    *,
    start_time: int | Fraction = 0,
    end_time: int | Fraction | None = None,
    title: str,
):
    """Confronto con layout circolare fisso, colori delle opinioni in [0,1]."""
    import math
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    import networkx as nx

    potential_graph = build_potential_graph(archive)
    exposure_graph = build_exposure_graph(archive, start_time=start_time, end_time=end_time)
    agent_ids = archive.topology.agent_ids
    # Il layout non usa opinioni, pesi o casualità: niente comunità artificiali.
    positions = nx.circular_layout(potential_graph)
    opinions = [exposure_graph.nodes[agent_id]['opinion'] for agent_id in agent_ids]
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.5), layout='constrained')
    for axis, graph in zip(axes, (potential_graph, exposure_graph)):
        nx.draw_networkx_nodes(
            graph, positions, ax=axis, nodelist=agent_ids, node_color=opinions,
            cmap=plt.get_cmap('viridis'), vmin=0, vmax=1, node_size=420,
            edgecolors='0.25', linewidths=0.8,
        )
        nx.draw_networkx_labels(graph, positions, ax=axis, font_size=9,
                                bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.8, 'pad': 1})
        axis.set_aspect('equal')
        axis.set_axis_off()
        axis.margins(0.18)
    nx.draw_networkx_edges(potential_graph, positions, ax=axes[0],
                           width=0.8, alpha=0.35, edge_color='0.45', arrows=False)
    edge_widths = []
    for _, _, attributes in exposure_graph.edges(data=True):
        edge_widths.append(0.6 + math.log2(attributes['weight']))
    nx.draw_networkx_edges(
        exposure_graph, positions, ax=axes[1], width=edge_widths,
        edge_color='0.35', alpha=0.65, arrows=True, arrowsize=11,
        node_size=420, connectionstyle='arc3,rad=0.12',
    )
    start = exposure_graph.graph['start_time']
    end = exposure_graph.graph['end_time']
    total = sum(attributes['weight'] for _, _, attributes in exposure_graph.edges(data=True))
    axes[0].set_title(f'Topologia potenziale\n{potential_graph.number_of_edges()} coppie')
    axes[1].set_title(f'Esposizioni ({start}, {end}]\n{exposure_graph.number_of_edges()} archi diretti; {total} esposizioni')
    figure.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap='viridis'), ax=axes,
                    shrink=0.75, label=f'Opinione a τ = {end}')
    figure.suptitle(title)
    figure.supxlabel('Frecce: sorgente → ricevente | Spessore: 0,6 + log₂(conteggio) pt', fontsize=9)
    return figure


def save_network_visualization(
    archive: EventCollector,
    output_path: str | Path,
    *,
    start_time: int | Fraction = 0,
    end_time: int | Fraction | None = None,
    title: str,
) -> None:
    """Esporta PNG senza sovrascrivere file né modificare l'archivio."""
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    figure = plot_social_networks(archive, start_time=start_time, end_time=end_time, title=title)
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open('xb') as output_file:
            figure.savefig(output_file, format='png', dpi=160)
    finally:
        plt.close(figure)
