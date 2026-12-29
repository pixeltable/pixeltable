from __future__ import annotations

import json
import os
import typing
from pathlib import Path
from typing import Any

import pixeltable as pxt
from pixeltable import exceptions as excs
from pixeltable.io.export import replace_media_with_fileurl
from pixeltable.utils.file_io import atomic_write

if typing.TYPE_CHECKING:
    import pixeltable as pxt


def import_json(
    tbl_path: str,
    filepath_or_url: str | os.PathLike,
    *,
    schema_overrides: dict[str, Any] | None = None,
    primary_key: str | list[str] | None = None,
    comment: str | None = None,
    **kwargs: Any,
) -> pxt.Table:
    """
    Creates a new base table from a JSON file. This is a convenience method and is
    equivalent to calling [`create_table()`][pixeltable.create_table] with
    `pxt.create_table(tbl_path, source=filepath_or_url, extra_args=kwargs, ...)`.
    The contents of `filepath_or_url` are read and parsed as JSON internally (using `json.loads(**kwargs)`).

    Args:
        tbl_path: The name of the table to create.
        filepath_or_url: The path or URL of the JSON file.
        schema_overrides: If specified, then columns in `schema_overrides` will be given the specified types
            (see [`import_rows()`][pixeltable.io.import_rows]).
        primary_key: The primary key of the table (see [`create_table()`][pixeltable.create_table]).
        comment: A comment to attach to the table (see [`create_table()`][pixeltable.create_table]).
        kwargs: Additional keyword arguments to pass to `json.loads`.

    Returns:
        A handle to the newly created [`Table`][pixeltable.Table].
    """
    return pxt.create_table(
        tbl_path,
        source=filepath_or_url,
        schema_overrides=schema_overrides,
        primary_key=primary_key,
        comment=comment,
        extra_args=kwargs,
    )


def export_json(table_or_query: pxt.Table | pxt.Query, file_path: str | os.PathLike) -> None:
    """
    Exports a query result or table to a JSONL file.

    Pixeltable column types are mapped to JSON values as follows:

    - String: string
    - Int: number
    - Float: number
    - Bool: boolean
    - Timestamp: ISO 8601 string
    - Date: ISO 8601 string
    - UUID: string
    - Json: native JSON value (object, array, etc.)
    - Array: nested JSON array (via `tolist()`)
    - Binary: excluded from export (not representable in JSON)
    - Image, Video, Audio, Document: file path or URL string

    Export fails with an error if a row contains a non-finite number.

    Args:
        table_or_query: Table or Query to export.
        file_path: Path to the output JSONL file.
    """

    query: pxt.Query
    if isinstance(table_or_query, pxt.catalog.Table):
        query = table_or_query.select()
    else:
        query = table_or_query

    # KNOWN RACE: query._effective_select_list is accessed here outside any xact; query.cursor()
    # below opens its own xact and re-resolves. For SELECT * queries, a concurrent schema
    # mutation can produce a layout mismatch.
    select_list_exprs = [e for e, _ in query._effective_select_list]
    query = query._replace_select_list(replace_media_with_fileurl(select_list_exprs))

    cursor = query.cursor()

    file_path = Path(file_path)

    with atomic_write(file_path, mode='w', encoding='utf-8') as f:
        for row_number, row in enumerate(cursor, start=1):
            values = row.to_json()
            try:
                json.dump(values, f, ensure_ascii=False, allow_nan=False)
            except ValueError as err:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_DATA_FORMAT,
                    f'Cannot export a non-finite number in row {row_number} to JSON. '
                    'Filter the affected rows or replace those values before calling `export_json()`.',
                ) from err
            f.write('\n')
