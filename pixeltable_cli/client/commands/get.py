import json
import sys

from pixeltable_cli import models

from ..parser import Parser, parse_cols
from ..utils import EXIT_ERROR, get_request, validate_path_arg

EPILOG = """\
Examples:
  pxt get my_dir/my_table 42                    # single-column PK, int value
  pxt get my_dir/my_table some_string_id        # single-column PK, string value
  pxt get my_dir/my_table 42 abc                # composite PK (2 cols), in defined PK order
  pxt get my_dir/my_table 42 --cols id,text     # restrict to listed columns
  pxt get my_dir/my_table 42 --json
  pxt get my_dir/my_table 01a092a5-d30a-779b-96b2-c8eaecac1657   # single-column PK, uuid value
  pxt get my_dir/my_table 2024-01-02            # single-column PK, date value (ISO 8601)

Notes:
  `pxt get` supports String, Int, Float, UUID, Bool, Date and Timestamp PK columns; a
  PK of any other type produces an error. `pxt get` parses each PK value by its column
  type: a string column takes '42' as the string '42', an int column as the number 42.
  A bool column takes true or false, a date or timestamp column an ISO 8601 value such
  as 2024-01-02 or 2024-01-02T03:04:05. A value that does not parse produces an error.
  Use 'pxt describe <table>' to see the primary_key columns and their order.
  Unstored computed columns are skipped by default; pass them explicitly via --cols to
  include them.
  The table must have a primary key defined."""


def run(argv: list[str]) -> None:
    ap = Parser(prog='pxt get', epilog=EPILOG)
    ap.add_argument('path')
    ap.add_argument('pk', nargs='*', help='primary key values in PK column order')
    ap.add_argument('--cols', help='comma-separated column subset')
    ap.add_argument('--json', action='store_true', dest='as_json')
    args = ap.parse_args(argv)

    if not args.pk:
        ap.error('pk values are required for table row lookup')
    # Reject empty/whitespace-only PK tokens: argparse accepts pxt get t '' (or a stray
    # space), and an empty PK would silently produce a 'no row found' that masks the typo.
    if any(v.strip() == '' for v in args.pk):
        ap.error('PK values must not be empty or whitespace-only')
    cols = parse_cols(args.cols, ap)
    cols_csv = ','.join(cols) if cols is not None else None
    resp = models.GetResponse.model_validate(
        get_request('/api/tables/row', params={'path': validate_path_arg(args.path), 'pk': args.pk, 'cols': cols_csv})
    )

    if args.as_json:
        print(json.dumps(resp.model_dump(), indent=2, default=str))
    elif resp.row is not None:
        for k, v in resp.row.items():
            print(f'{k}\t{v}')
    if resp.row is None:
        sys.stdout.flush()
        pk_pairs = ', '.join(f'{n}={v!r}' for n, v in zip(resp.pk_columns, args.pk))
        print(f'pxt: no row found for {{{pk_pairs}}} [ROW_NOT_FOUND]', file=sys.stderr)
        sys.exit(EXIT_ERROR)
