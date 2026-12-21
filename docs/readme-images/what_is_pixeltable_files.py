"""Write what-is-pixeltable-{python,typescript}-files-{light,dark}.svg: the four points of what_is_pixeltable.py, with
arrows to an application file and to udfs.py below it, which defines the application's UDF.

Requires the same packages and fonts as what_is_pixeltable.py.
"""

import math
from dataclasses import dataclass
from pathlib import Path

from pygments.lexers import PythonLexer, TypeScriptLexer
from what_is_pixeltable import (
    CODE_LINE,
    CODE_PAD,
    CODE_SIZE,
    LEFT_WIDTH,
    MARGIN,
    MONO,
    POINT_GAP,
    POINTS,
    SANS,
    SANS_BOLD,
    TEXT_LINE,
    TEXT_SIZE,
    THEMES,
    TITLE_SIZE,
    WIDTH,
    Canvas,
    Example,
    colored_tokens,
)


@dataclass
class SourceFile:
    name: str
    example: Example


# the UDF file is Python in both languages: the TypeScript SDK calls project UDFs by their Python path
UDFS = SourceFile(
    'udfs.py',
    Example(
        PythonLexer(),
        """\
import pixeltable as pxt

@pxt.udf
def summarize(video: pxt.Video) -> str:
    return my_model.summarize(video)
""",
        [(2, 4)],
    ),
)

APPS = {
    'python': SourceFile(
        'app.py',
        Example(
            PythonLexer(),
            """\
import pixeltable as pxt
from udfs import summarize

TableModel = pxt.model_base()

class Videos(TableModel, name='videos'):
    video: pxt.Video
    first_frame = video.extract_frame(timestamp=0.0)
    summary = summarize(video)
""",
            [(5, 5), (6, 6), (7, 8)],
        ),
    ),
    'typescript': SourceFile(
        'app.ts',
        Example(
            TypeScriptLexer(),
            """\
import * as pxt from '@pixeltable/sdk';
const summarize = pxt.fn('udfs.summarize');

export const TableModel = pxt.modelBase();

export class Videos extends TableModel('videos') {
  video = pxt.video();
  first_frame = this.video.extractFrame({ timestamp: 0.0 });
  summary = summarize(this.video);
}
""",
            [(5, 5), (6, 6), (7, 8)],
        ),
    ),
}

# GitHub's default border color, for the line under each file name
BORDER = {'light': '#d1d9e0', 'dark': '#3d444d'}
NAME_SIZE = 11.0
HEADER_H = 26.0
PANEL_GAP = 16.0


@dataclass
class Panel:
    file: SourceFile
    y: float
    h: float

    def line_top(self, i: int) -> float:
        return self.y + HEADER_H + CODE_PAD + i * CODE_LINE


def render(lang: str, theme: str) -> str:
    colors = THEMES[theme]
    canvas = Canvas(defs={}, body=[])
    char_width = MONO.advance('x', CODE_SIZE)
    all_files = [*APPS.values(), UDFS]
    panel_w = max(len(line) for f in all_files for line in f.example.code.splitlines()) * char_width + 2 * CODE_PAD
    panel_x = WIDTH - 2 * MARGIN - panel_w
    code_x = panel_x + CODE_PAD

    blocks = []
    for title, text in POINTS:
        title_lines = SANS_BOLD.wrap(title, TITLE_SIZE, LEFT_WIDTH)
        text_lines = SANS.wrap(text, TEXT_SIZE, LEFT_WIDTH)
        blocks.append((title_lines, text_lines, (len(title_lines) + len(text_lines)) * TEXT_LINE))
    stack_h = sum(b[2] for b in blocks) + (len(blocks) - 1) * POINT_GAP

    # both languages share the panel heights, which keeps the points and arrows in the same place
    app_lines = max(len(f.example.code.splitlines()) for f in APPS.values())
    app_h = HEADER_H + app_lines * CODE_LINE + 2 * CODE_PAD
    udfs_h = HEADER_H + len(UDFS.example.code.splitlines()) * CODE_LINE + 2 * CODE_PAD
    # the stack of points and the two panels share a vertical midpoint
    code_h = app_h + PANEL_GAP + udfs_h
    stack_y = max(0.0, (code_h - stack_h) / 2)
    code_y = max(0.0, (stack_h - code_h) / 2)
    app = Panel(APPS[lang], code_y, app_h)
    udfs = Panel(UDFS, code_y + app_h + PANEL_GAP, udfs_h)
    height = max(code_y + code_h, stack_y + stack_h) + 4 + 2 * MARGIN

    # (panel, first line, last line) for each point
    targets = [(app, first, last) for first, last in app.file.example.targets] + [
        (udfs, first, last) for first, last in UDFS.example.targets
    ]

    for panel in (app, udfs):
        canvas.body.append(
            f'<rect x="{panel_x:.2f}" y="{panel.y:.2f}" width="{panel_w:.2f}" height="{panel.h:.2f}" rx="6" '
            f'fill="{colors["code_bg"]}"/>'
        )
        line_y = panel.y + HEADER_H
        canvas.body.append(
            f'<path d="M{panel_x:.2f},{line_y:.2f} H{panel_x + panel_w:.2f}" '
            f'stroke="{BORDER[theme]}" stroke-width="1"/>'
        )
        canvas.text(MONO, panel.file.name, code_x, panel.y + HEADER_H / 2 + NAME_SIZE * 0.35, NAME_SIZE, colors['text'])
        for i, tokens in enumerate(colored_tokens(panel.file.example, colors)):
            x = code_x
            baseline = panel.line_top(i) + CODE_LINE / 2 + CODE_SIZE * 0.35
            for part, color in tokens:
                x = canvas.text(MONO, part, x, baseline, CODE_SIZE, color)

    y = stack_y
    for (title_lines, text_lines, block_h), (panel, first, last) in zip(blocks, targets):
        code_lines = panel.file.example.code.splitlines()
        indent = min(len(code_lines[i]) - len(code_lines[i].lstrip()) for i in range(first, last + 1))
        longest = max(len(code_lines[i]) for i in range(first, last + 1))
        hx0 = code_x + indent * char_width - 5
        hx1 = code_x + longest * char_width + 5
        hy0 = panel.line_top(first) + 2
        hy1 = panel.line_top(last) + CODE_LINE - 2
        canvas.body.append(
            f'<rect x="{hx0:.2f}" y="{hy0:.2f}" width="{hx1 - hx0:.2f}" height="{hy1 - hy0:.2f}" rx="4" '
            f'fill="{colors["accent"]}" fill-opacity="0.1" stroke="{colors["accent"]}" stroke-opacity="0.6"/>'
        )
        sx = max(SANS_BOLD.width(line, TITLE_SIZE) for line in title_lines) + 17
        sy = y + len(title_lines) * TEXT_LINE / 2
        ex, ey = hx0 - 2, (hy0 + hy1) / 2
        angle = math.atan2(ey - sy, ex - sx)
        cos, sin = math.cos(angle), math.sin(angle)
        # the line stops at the base of the arrowhead, 7px before the tip
        bx, by = ex - 7 * cos, ey - 7 * sin
        head = f'M{ex:.2f},{ey:.2f} L{bx + 4 * sin:.2f},{by - 4 * cos:.2f} L{bx - 4 * sin:.2f},{by + 4 * cos:.2f} z'
        canvas.body.append(
            f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="3" fill="{colors["accent"]}"/>'
            f'<path d="M{sx:.2f},{sy:.2f} L{bx:.2f},{by:.2f}" stroke="{colors["accent"]}" stroke-width="1.5"/>'
            f'<path d="{head}" fill="{colors["accent"]}"/>'
        )
        baseline = y + TEXT_LINE / 2 + TITLE_SIZE * 0.35
        for line in title_lines:
            canvas.text(SANS_BOLD, line, 0, baseline, TITLE_SIZE, colors['title'])
            baseline += TEXT_LINE
        for line in text_lines:
            canvas.text(SANS, line, 0, baseline, TEXT_SIZE, colors['text'])
            baseline += TEXT_LINE
        y += block_h + POINT_GAP

    language = {'python': 'Python', 'typescript': 'TypeScript'}[lang]
    title = f'What is Pixeltable ({language}): ' + '; '.join(f'{p[0]}: {p[1]}' for p in POINTS)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {WIDTH:.0f} {height:.0f}" role="img">\n<title>{title}</title>\n'
        f'<defs>\n' + '\n'.join(canvas.defs.values()) + '\n</defs>\n'
        f'<rect width="{WIDTH:.0f}" height="{height:.0f}" rx="8" fill="{colors["page_bg"]}"/>\n'
        f'<g transform="translate({MARGIN:g},{MARGIN:g})">\n' + '\n'.join(canvas.body) + '\n</g>\n</svg>\n'
    )


if __name__ == '__main__':
    out_dir = Path(__file__).parent
    for lang in APPS:
        for theme in THEMES:
            (out_dir / f'what-is-pixeltable-{lang}-files-{theme}.svg').write_text(render(lang, theme))
