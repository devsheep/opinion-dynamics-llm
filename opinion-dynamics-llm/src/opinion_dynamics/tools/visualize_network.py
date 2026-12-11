"""CLI offline per il confronto fra topologia potenziale ed esposizioni."""
import argparse
from fractions import Fraction
from pathlib import Path

from opinion_dynamics.classical.events import EventCollector
from opinion_dynamics.analysis.network_visualization import save_network_visualization


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start-time', type=Fraction, default=Fraction(0))
    parser.add_argument('--end-time', type=Fraction)
    parser.add_argument('--title', default='Reti sociali (archivio)')
    args = parser.parse_args()

    archive = EventCollector.load(args.archive)
    save_network_visualization(
        archive, args.output, start_time=args.start_time,
        end_time=args.end_time, title=args.title,
    )


if __name__ == '__main__':
    main()
