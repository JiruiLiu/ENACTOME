"""Export the Figure 1 overview and manuscript data panels as 600-dpi PNG files."""
import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from enactome.paths import OUTPUTS, PACKAGE_ROOT
from . import style, render

PANEL_LETTERS = {
 'figure2':'abcdef','figure3':'dfghi','figure4':'cdefgh','figure5':'bcdfg',
 'supplementary_figure1':'abcdefghijklmn','supplementary_figure2':'abcdefghijklmnop',
 'supplementary_figure3':'abcdefghi','supplementary_figure4':'abcd',
 'supplementary_figure5':'abcdefghi','supplementary_figure6':'abcde',
 'supplementary_figure7':'abcdefghij','supplementary_figure8':'abcdef'}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUTS/'figures')
    parser.add_argument('--figures', nargs='*', default=None,
                        help='For example: figure2 supplementary_figure3. Default: all.')
    args = parser.parse_args()
    allowed = {'figure1', *PANEL_LETTERS}
    selected = set(args.figures or allowed)
    if selected - allowed:
        parser.error(f'Unknown figures: {sorted(selected - allowed)}')
    output = args.output.expanduser().resolve()
    # Staging tables and geometry checks are temporary. Only PNGs are published.
    with TemporaryDirectory(prefix='enactome-figures-') as directory:
        work = Path(directory)
        destination_root = work/'render'
        style.configure(work/'checks')
        render.SOURCE_OUTPUT = work/'checks'
        for name in sorted(selected):
            source = destination_root/'panels'/name
            if name == 'figure1':
                source.mkdir(parents=True, exist_ok=True)
                shutil.copy2(PACKAGE_ROOT/'docs/images/figure1.png', source)
                expected = {'figure1.png'}
            else:
                render.build(name, destination_root)
                expected = {f'{name}_{letter}.png' for letter in PANEL_LETTERS[name]}
            actual = {p.name for p in source.glob('*.png')}
            assert actual == expected, (name, actual, expected)
            destination = output/'panels'/name
            destination.mkdir(parents=True, exist_ok=True)
            for filename in sorted(expected): shutil.copy2(source/filename, destination/filename)
            for stale in destination.glob(name+'_*.png'):
                if stale.name not in expected: stale.unlink()
    print(f'PNG panels: {output}')


if __name__ == '__main__':
    main()
