"""Residual shift and criteria for selection inside a gate."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import selection  # noqa: E402

selection.configure()
import selection_base_analysis as AN  # noqa: E402


def relabel(argv):
    js = Path(argv[argv.index('--json') + 1])
    md = Path(argv[argv.index('--md') + 1])
    res = json.load(open(js))
    res['study'] = 'selection'
    json.dump(res, open(js, 'w'), indent=1, default=float)
    lines = md.read_text().split('\n')
    lines[0] = lines[0].replace('selection_dev', 'selection')
    md.write_text('\n'.join(lines))


if __name__ == '__main__':
    AN.main()
    relabel(sys.argv)
