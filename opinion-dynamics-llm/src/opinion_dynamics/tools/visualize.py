"""CLI per la visualizzazione di un archivio già esistente."""
import argparse
from pathlib import Path

from opinion_dynamics.classical.events import EventCollector
from opinion_dynamics.analysis.visualization import save_visualizations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="Dinamica delle opinioni (archivio)")
    args = parser.parse_args()

    archive = EventCollector.load(args.archive)
    save_visualizations(archive, args.output, title=args.title)


if __name__ == "__main__":
    main()
