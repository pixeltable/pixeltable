"""Write what-is-pixeltable-{light,dark}.svg: four points about Pixeltable, with arrows to a code example.

The SVGs draw all text as glyph outlines: an SVG in an <img> tag cannot load web fonts, and system fonts differ
between platforms.
Requires fonttools and pygments, and the DejaVu and Liberation fonts in /usr/share/fonts.
"""

import math
from dataclasses import dataclass
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from pygments.lexers import PythonLexer
from pygments.token import Token, _TokenType

# for illustration only: real code defines summarize() before the class; this order keeps the arrows apart
CODE = """\
import pixeltable as pxt

TableModel = pxt.model_base()

class Videos(TableModel, name='videos'):
    video: pxt.Video
    first_frame = video.extract_frame(timestamp=0.0)
    summary = summarize(video)

@pxt.udf
def summarize(video: pxt.Video) -> str:
    return my_model.summarize(video)
"""

# (title, text, 0-based first and last line of the arrow's target in CODE)
POINTS = [
    (
        'Multi-user, transactional database management system',
        'Tables, transactions, atomicity and queries, just like Postgres.',
        4,
        4,
    ),
    (
        'Media and document column types',
        'Video, audio, images, documents and arrays; Pixeltable handles the files, locally or in S3.',
        5,
        5,
    ),
    (
        'Complex orchestration logic via computed columns and views',
        'Model inference and media transformations are part of your data schema.',
        6,
        7,
    ),
    (
        'Fully extensible with custom logic',
        'Add any transformation or API call as a user-defined function, aggregate or iterator.',
        9,
        11,
    ),
]

# GitHub's light and dark colors for page text and code
THEMES = {
    'light': {
        'page_bg': '#ffffff',
        'title': '#1f2328',
        'text': '#59636e',
        'code_bg': '#f6f8fa',
        'code': '#1f2328',
        'accent': '#0969da',
        'keyword': '#cf222e',
        'entity': '#8250df',
        'string': '#0a3069',
        'constant': '#0550ae',
        'variable': '#953800',
        'comment': '#59636e',
    },
    'dark': {
        'page_bg': '#0d1117',
        'title': '#f0f6fc',
        'text': '#9198a1',
        'code_bg': '#151b23',
        'code': '#f0f6fc',
        'accent': '#4493f8',
        'keyword': '#ff7b72',
        'entity': '#d2a8ff',
        'string': '#a5d6ff',
        'constant': '#79c0ff',
        'variable': '#ffa657',
        'comment': '#9198a1',
    },
}

CODE_SIZE = 13.0
CODE_LINE = 20.0
CODE_PAD = 16.0
TITLE_SIZE = 14.5
TEXT_SIZE = 13.5
TEXT_LINE = 19.0
LEFT_WIDTH = 300.0
POINT_GAP = 14.0
# width of the README column on github.com
WIDTH = 838.0
# the background in the page color shows as a card in a viewer that picks the other theme's image
MARGIN = 12.0


class Font:
    def __init__(self, path: str, key: str) -> None:
        self.font = TTFont(path)
        self.key = key
        self.glyphs = self.font.getGlyphSet()
        self.cmap = self.font.getBestCmap()
        self.upm = self.font['head'].unitsPerEm
        self.hmtx = self.font['hmtx']

    def advance(self, ch: str, size: float) -> float:
        return self.hmtx[self.cmap[ord(ch)]][0] * size / self.upm

    def width(self, text: str, size: float) -> float:
        return sum(self.advance(ch, size) for ch in text)

    def outline(self, ch: str, size: float) -> str:
        pen = SVGPathPen(self.glyphs, ntos=lambda v: f'{v:.2f}'.rstrip('0').rstrip('.'))
        scale = size / self.upm
        self.glyphs[self.cmap[ord(ch)]].draw(TransformPen(pen, (scale, 0, 0, -scale, 0, 0)))
        return pen.getCommands()

    def wrap(self, text: str, size: float, width: float) -> list[str]:
        lines = ['']
        for word in text.split():
            candidate = f'{lines[-1]} {word}'.strip()
            if self.width(candidate, size) <= width or lines[-1] == '':
                lines[-1] = candidate
            else:
                lines.append(word)
        return lines


MONO = Font('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 'm')
SANS = Font('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf', 's')
SANS_BOLD = Font('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf', 'b')


@dataclass
class Canvas:
    defs: dict[str, str]
    body: list[str]

    def text(self, font: Font, text: str, x: float, baseline: float, size: float, color: str) -> float:
        """Draw text with its left end at x; return the x after its last glyph."""
        for ch in text:
            if ch != ' ':
                glyph_id = f'{font.key}{size:g}-{ord(ch)}'.replace('.', '_')
                if glyph_id not in self.defs:
                    self.defs[glyph_id] = f'<path id="{glyph_id}" d="{font.outline(ch, size)}"/>'
                self.body.append(f'<use href="#{glyph_id}" x="{x:.2f}" y="{baseline:.2f}" fill="{color}"/>')
            x += font.advance(ch, size)
        return x


def token_color(ttype: _TokenType, colors: dict[str, str]) -> str:
    if ttype in Token.Keyword.Constant or ttype in Token.Literal.Number or ttype in Token.Name.Builtin:
        return colors['constant']
    if ttype in Token.Keyword or ttype in Token.Operator.Word:
        return colors['keyword']
    if ttype in Token.Name.Function or ttype in Token.Name.Class or ttype in Token.Name.Decorator:
        return colors['entity']
    if ttype in Token.Literal.String:
        return colors['string']
    if ttype in Token.Comment:
        return colors['comment']
    return colors['code']


def colored_tokens(colors: dict[str, str]) -> list[list[tuple[str, str]]]:
    """Split CODE into lines of (text, color), colored as on GitHub: a keyword argument name gets the variable color,
    and a decorator line the entity color.
    """
    tokens = [(ttype, value) for ttype, value in PythonLexer().get_tokens(CODE) if value != '']
    lines: list[list[tuple[str, str]]] = [[]]
    depth = 0
    for i, (ttype, value) in enumerate(tokens):
        if value in '([{':
            depth += 1
        elif value in ')]}':
            depth -= 1
        color = token_color(ttype, colors)
        following = next((v for _, v in tokens[i + 1 :] if v.strip() != ''), '')
        if ttype in Token.Name and depth > 0 and following == '=':
            color = colors['variable']
        for j, part in enumerate(value.split('\n')):
            if j > 0:
                lines.append([])
            if part != '':
                lines[-1].append((part, color))
    code_lines = CODE.splitlines()
    for i, line in enumerate(code_lines):
        if line.lstrip().startswith('@'):
            lines[i] = [(text, colors['entity']) for text, _ in lines[i]]
    return lines[: len(code_lines)]


def render(theme: str) -> str:
    colors = THEMES[theme]
    canvas = Canvas(defs={}, body=[])
    code_lines = CODE.splitlines()
    char_width = MONO.advance('x', CODE_SIZE)
    panel_w = max(len(line) for line in code_lines) * char_width + 2 * CODE_PAD
    panel_h = len(code_lines) * CODE_LINE + 2 * CODE_PAD
    panel_x = WIDTH - 2 * MARGIN - panel_w

    blocks = []
    for title, text, first, last in POINTS:
        title_lines = SANS_BOLD.wrap(title, TITLE_SIZE, LEFT_WIDTH)
        text_lines = SANS.wrap(text, TEXT_SIZE, LEFT_WIDTH)
        blocks.append((title_lines, text_lines, first, last, (len(title_lines) + len(text_lines)) * TEXT_LINE))
    # center the stack of points on the span of their target lines
    stack_h = sum(b[4] for b in blocks) + (len(blocks) - 1) * POINT_GAP
    target_mid = CODE_PAD + (blocks[0][2] + blocks[-1][3] + 1) * CODE_LINE / 2
    panel_y = max(0.0, stack_h / 2 - target_mid)
    y = panel_y + target_mid - stack_h / 2
    tops = []
    for block in blocks:
        tops.append(y)
        y += block[4] + POINT_GAP
    height = max(panel_y + panel_h, y - POINT_GAP) + 4 + 2 * MARGIN

    def line_top(i: int) -> float:
        return panel_y + CODE_PAD + i * CODE_LINE

    canvas.body.append(
        f'<rect x="{panel_x:.2f}" y="{panel_y:.2f}" width="{panel_w:.2f}" height="{panel_h:.2f}" rx="6" '
        f'fill="{colors["code_bg"]}"/>'
    )
    for k, (title_lines, text_lines, first, last, _) in enumerate(blocks):
        indent = min(len(code_lines[i]) - len(code_lines[i].lstrip()) for i in range(first, last + 1))
        longest = max(len(code_lines[i]) for i in range(first, last + 1))
        hx0 = panel_x + CODE_PAD + indent * char_width - 5
        hx1 = panel_x + CODE_PAD + longest * char_width + 5
        hy0 = line_top(first) + 2
        hy1 = line_top(last) + CODE_LINE - 2
        canvas.body.append(
            f'<rect x="{hx0:.2f}" y="{hy0:.2f}" width="{hx1 - hx0:.2f}" height="{hy1 - hy0:.2f}" rx="4" '
            f'fill="{colors["accent"]}" fill-opacity="0.1" stroke="{colors["accent"]}" stroke-opacity="0.6"/>'
        )
        sx, sy = LEFT_WIDTH + 12, tops[k] + TEXT_LINE / 2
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
        baseline = tops[k] + TEXT_LINE / 2 + TITLE_SIZE * 0.35
        for line in title_lines:
            canvas.text(SANS_BOLD, line, 0, baseline, TITLE_SIZE, colors['title'])
            baseline += TEXT_LINE
        for line in text_lines:
            canvas.text(SANS, line, 0, baseline, TEXT_SIZE, colors['text'])
            baseline += TEXT_LINE

    for i, line in enumerate(colored_tokens(colors)):
        x = panel_x + CODE_PAD
        baseline = line_top(i) + CODE_LINE / 2 + CODE_SIZE * 0.35
        for part, color in line:
            x = canvas.text(MONO, part, x, baseline, CODE_SIZE, color)

    title = 'What is Pixeltable: ' + '; '.join(f'{p[0]}: {p[1]}' for p in POINTS)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {WIDTH:.0f} {height:.0f}" role="img">\n<title>{title}</title>\n'
        f'<defs>\n' + '\n'.join(canvas.defs.values()) + '\n</defs>\n'
        f'<rect width="{WIDTH:.0f}" height="{height:.0f}" rx="8" fill="{colors["page_bg"]}"/>\n'
        f'<g transform="translate({MARGIN:g},{MARGIN:g})">\n' + '\n'.join(canvas.body) + '\n</g>\n</svg>\n'
    )


if __name__ == '__main__':
    out_dir = Path(__file__).parent
    for theme in THEMES:
        (out_dir / f'what-is-pixeltable-{theme}.svg').write_text(render(theme))
