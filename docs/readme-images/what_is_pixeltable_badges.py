"""Write what-is-pixeltable-{python,typescript}-{light,dark}.svg: the four points of what_is_pixeltable.py, each
with a numbered chip, and the code of what_is_pixeltable_files.py, with the same chip on a tinted band behind each
point's code lines.

Each point has a solid color, for its number chip and side bar, and a tint, for the band behind its code lines. The
colors meet WCAG 2.0 AA: each numeral on its chip and each code color on each tint reaches 4.5:1, and each solid on the
plate 3:1. The solids also differ in lightness, which keeps them apart for color-blind readers. Requires the packages
of what_is_pixeltable.py and the Noto Sans Mono fonts in /usr/share/fonts.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from pygments.token import Token
from what_is_pixeltable import POINTS, SANS, SANS_BOLD, TEXT_LINE, TEXT_SIZE, TITLE_SIZE, WIDTH, Canvas, Example, Font
from what_is_pixeltable_files import APPS, UDFS, SourceFile

MONO = Font('/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf', 'n')
MONO_BOLD = Font('/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf', 'N')


@dataclass
class PointColor:
    solid: str  # number chip and side bar
    tint: str  # band behind the point's code lines


@dataclass
class Palette:
    plate: str
    card: str
    header: str
    rule: str
    title: str  # titles and file names
    text: str
    code: str
    keyword: str
    string: str  # strings and numbers
    numeral: str  # number on a chip
    points: list[PointColor]


PALETTES = {
    'light': Palette(
        plate='#f3efe6',
        card='#fffdf9',
        header='#f9f5ee',
        rule='#dcd4c6',
        title='#000d2b',
        text='#6a6c72',
        code='#000d2b',
        keyword='#4a5471',
        string='#606369',
        numeral='#ffffff',
        points=[
            PointColor('#5461a7', '#ececf9'),
            PointColor('#8b720f', '#fff3d5'),
            PointColor('#914428', '#f9e4d8'),
            PointColor('#771b3f', '#f6dde4'),
        ],
    ),
    'dark': Palette(
        plate='#201d1a',
        card='#272421',
        header='#2e2c29',
        rule='#46413c',
        title='#ece8e0',
        text='#a7a39c',
        code='#e8e5df',
        keyword='#b1b5cb',
        string='#afaba4',
        numeral='#201d1a',
        points=[
            PointColor('#aaaee5', '#31313f'),
            PointColor('#e6c66a', '#403827'),
            PointColor('#de9273', '#3c2d25'),
            PointColor('#c57189', '#3b282e'),
        ],
    ),
}

PAD = 20.0
CHIP = 22.0
BAND_CHIP = 19.0
NUMBER_SIZE = 12.5
POINT_GAP = 28.0
COLUMN_GAP = 22.0
CODE_SIZE = 12.0
CODE_LINE = 21.0
HEADER_H = 38.0
NAME_SIZE = 12.5
CODE_PAD_Y = 12.0
# room for the band chips left of the code
GUTTER = 38.0
PANEL_GAP = 16.0


@dataclass
class Panel:
    file: SourceFile
    x: float
    y: float
    w: float
    h: float

    def line_top(self, i: int) -> float:
        return self.y + HEADER_H + CODE_PAD_Y + i * CODE_LINE


def colored_lines(example: Example, palette: Palette) -> list[list[tuple[str, str]]]:
    """Split the code into lines of (text, color), with keywords, strings and numbers set off from the rest."""
    lines: list[list[tuple[str, str]]] = [[]]
    for ttype, value in example.lexer.get_tokens(example.code):
        if re.fullmatch(r'\d+(\.\d+)?', value) is not None or ttype in Token.Literal.String:
            color = palette.string
        elif ttype in Token.Keyword or ttype in Token.Operator.Word or ttype in Token.Name.Decorator:
            color = palette.keyword
        else:
            color = palette.code
        for j, part in enumerate(value.split('\n')):
            if j > 0:
                lines.append([])
            if part != '':
                lines[-1].append((part, color))
    code_lines = example.code.splitlines()
    # the lexer splits a decorator into several tokens; color the whole decorator as one
    for i, line in enumerate(code_lines):
        if line.lstrip().startswith('@'):
            lines[i] = [(text, palette.keyword) for text, _ in lines[i]]
    return lines[: len(code_lines)]


def chip(canvas: Canvas, n: int, x: float, cy: float, size: float, solid: str, numeral: str) -> None:
    canvas.body.append(
        f'<rect x="{x:.2f}" y="{cy - size / 2:.2f}" width="{size:g}" height="{size:g}" rx="5" fill="{solid}"/>'
    )
    label = str(n)
    label_x = x + size / 2 - SANS_BOLD.width(label, NUMBER_SIZE) / 2
    canvas.text(SANS_BOLD, label, label_x, cy + NUMBER_SIZE * 0.36, NUMBER_SIZE, numeral)


def draw_panel(canvas: Canvas, panel: Panel, palette: Palette) -> None:
    x, y, w, h, r = panel.x, panel.y, panel.w, panel.h, 8
    canvas.body.append(
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{palette.card}"/>'
    )
    hy = y + HEADER_H
    canvas.body.append(
        f'<path d="M{x:.2f},{hy:.2f} V{y + r:.2f} Q{x:.2f},{y:.2f} {x + r:.2f},{y:.2f} H{x + w - r:.2f} '
        f'Q{x + w:.2f},{y:.2f} {x + w:.2f},{y + r:.2f} V{hy:.2f} z" fill="{palette.header}"/>'
    )
    canvas.body.append(f'<path d="M{x:.2f},{hy:.2f} H{x + w:.2f}" stroke="{palette.rule}" stroke-width="1"/>')
    canvas.body.append(
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="none" '
        f'stroke="{palette.rule}" stroke-width="1"/>'
    )
    canvas.text(MONO_BOLD, panel.file.name, x + 16, y + HEADER_H / 2 + NAME_SIZE * 0.35, NAME_SIZE, palette.title)


def render(lang: str, theme: str) -> str:
    palette = PALETTES[theme]
    canvas = Canvas(defs={}, body=[])
    char_width = MONO.advance('x', CODE_SIZE)
    all_files = [*APPS.values(), UDFS]
    panel_w = GUTTER + max(len(line) for f in all_files for line in f.example.code.splitlines()) * char_width + 14
    panel_x = WIDTH - PAD - panel_w
    code_x = panel_x + GUTTER
    title_x = PAD + CHIP + 12
    text_w = panel_x - COLUMN_GAP - title_x

    blocks = []
    for title, text in POINTS:
        title_lines = SANS_BOLD.wrap(title, TITLE_SIZE, text_w)
        text_lines = SANS.wrap(text, TEXT_SIZE, text_w)
        blocks.append((title_lines, text_lines, (len(title_lines) + len(text_lines)) * TEXT_LINE))
    # the points start at even intervals, as far apart as the tallest point needs
    pitch = max(b[2] for b in blocks) + POINT_GAP
    stack_h = (len(blocks) - 1) * pitch + blocks[-1][2]

    # both languages share the panel heights, which keeps the points in the same place
    app_lines = max(len(f.example.code.splitlines()) for f in APPS.values())
    app_h = HEADER_H + 2 * CODE_PAD_Y + app_lines * CODE_LINE
    udfs_h = HEADER_H + 2 * CODE_PAD_Y + len(UDFS.example.code.splitlines()) * CODE_LINE
    code_h = app_h + PANEL_GAP + udfs_h
    # the stack of points and the two panels share a vertical midpoint
    content_h = max(stack_h, code_h)
    stack_y = PAD + (content_h - stack_h) / 2
    code_y = PAD + (content_h - code_h) / 2
    height = content_h + 2 * PAD
    app = Panel(APPS[lang], panel_x, code_y, panel_w, app_h)
    udfs = Panel(UDFS, panel_x, code_y + app_h + PANEL_GAP, panel_w, udfs_h)
    # (panel, first line, last line) for each point
    targets = [(app, first, last) for first, last in app.file.example.targets] + [
        (udfs, first, last) for first, last in UDFS.example.targets
    ]

    canvas.body.append(
        f'<rect x="0.5" y="0.5" width="{WIDTH - 1:g}" height="{height - 1:g}" rx="10" fill="{palette.plate}" '
        f'stroke="{palette.rule}" stroke-width="1"/>'
    )
    for k, ((title_lines, text_lines, block_h), point) in enumerate(zip(blocks, palette.points)):
        top = stack_y + k * pitch
        chip_cy = top + TEXT_LINE / 2
        chip(canvas, k + 1, PAD, chip_cy, CHIP, point.solid, palette.numeral)
        bar_x = PAD + CHIP / 2
        canvas.body.append(
            f'<path d="M{bar_x:.2f},{chip_cy + CHIP / 2 + 6:.2f} V{top + block_h - 4:.2f}" stroke="{point.solid}" '
            f'stroke-width="2" stroke-linecap="round"/>'
        )
        baseline = top + TEXT_LINE / 2 + TITLE_SIZE * 0.35
        for line in title_lines:
            canvas.text(SANS_BOLD, line, title_x, baseline, TITLE_SIZE, palette.title)
            baseline += TEXT_LINE
        for line in text_lines:
            canvas.text(SANS, line, title_x, baseline, TEXT_SIZE, palette.text)
            baseline += TEXT_LINE

    for panel in (app, udfs):
        draw_panel(canvas, panel, palette)
    for k, ((panel, first, last), point) in enumerate(zip(targets, palette.points)):
        y0 = panel.line_top(first) + 1
        y1 = panel.line_top(last) + CODE_LINE - 1
        canvas.body.append(
            f'<rect x="{panel.x + 6:.2f}" y="{y0:.2f}" width="{panel.w - 12:.2f}" height="{y1 - y0:.2f}" rx="5" '
            f'fill="{point.tint}"/>'
        )
        chip(canvas, k + 1, panel.x + 9, (y0 + y1) / 2, BAND_CHIP, point.solid, palette.numeral)
    for panel in (app, udfs):
        for i, tokens in enumerate(colored_lines(panel.file.example, palette)):
            x = code_x
            baseline = panel.line_top(i) + CODE_LINE / 2 + CODE_SIZE * 0.35
            for part, color in tokens:
                x = canvas.text(MONO, part, x, baseline, CODE_SIZE, color)

    language = {'python': 'Python', 'typescript': 'TypeScript'}[lang]
    title = f'What is Pixeltable ({language}): ' + '; '.join(f'{p[0]}: {p[1]}' for p in POINTS)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {WIDTH:.0f} {height:.0f}" role="img">\n<title>{title}</title>\n'
        f'<defs>\n' + '\n'.join(canvas.defs.values()) + '\n</defs>\n' + '\n'.join(canvas.body) + '\n</svg>\n'
    )


if __name__ == '__main__':
    out_dir = Path(__file__).parent
    for lang in APPS:
        for theme in PALETTES:
            (out_dir / f'what-is-pixeltable-{lang}-{theme}.svg').write_text(render(lang, theme))
