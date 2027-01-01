"""CPU-only OR1 loss receipt or per-corpus choice from isolated training traces."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jepa_play import readiness as R


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('check')
    choose = commands.add_parser('select')
    choose.add_argument('--corpus', choices=R.LANES, help='default: report both independently')
    for key in ('fit-dir', 'log', 'manifest', 'out'):
        check.add_argument('--' + key, type=Path, required=True)
    for key in ('traces', 'out'):
        choose.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'check':
        manifest = R.read(args.manifest)
        result = R.check_fit(args.fit_dir, args.log.read_text(), manifest, manifest['kind'])
    else:
        result = R.select(R.read(args.traces), args.corpus)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
    if args.command == 'select':
        return int(any(decision['verdict'] == 'incomplete' for decision in result.values()))
    return int(result.get('verdict') in ('fail', 'incomplete'))


if __name__ == '__main__':
    sys.exit(main())
