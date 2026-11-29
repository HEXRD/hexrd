"""Command line for recording and replaying an EIGER acquisition."""

import argparse
from pathlib import Path

from hexrd.hedm.replay import prepare as prepare, replay as replay

descr = 'Replay recorded frames as an EIGER detector stream'


def configure_parser(sub_parsers: argparse._SubParsersAction) -> None:
    p = sub_parsers.add_parser('eiger-replay', description=descr, help=descr)
    commands = p.add_subparsers(dest='action', required=True)
    prepare = commands.add_parser(
        'prepare', help='encode full FCH5 images once before timed playback'
    )
    prepare.add_argument('source', type=Path)
    prepare.add_argument('recording', type=Path)
    prepare.add_argument(
        '--scale',
        type=int,
        default=1,
        help='integer multiplier for fractional counts (Sven: 2)',
    )
    stream = commands.add_parser('stream', help='serve one recorded acquisition')
    stream.add_argument('recording', type=Path)
    stream.add_argument('--bind', default='tcp://127.0.0.1:31001')
    stream.add_argument('--rate', type=float, default=100.0)
    for command in (prepare, stream):
        command.add_argument('--frames', type=int, help='limit number of frames')
        command.set_defaults(func=execute)


def execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.action == 'prepare':
        prepare(args.source, args.recording, args.scale, args.frames)
    else:
        replay(args.recording, args.bind, args.rate, args.frames)
