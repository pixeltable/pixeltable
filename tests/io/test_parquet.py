import datetime
import pathlib
from typing import Any, Literal

import numpy as np
import pandas as pd
import PIL.Image
import pyarrow as pa
import pyarrow.parquet as pa_parquet
import pytest
from PIL.Image import Transpose

import pixeltable as pxt
from pixeltable.catalog import RowCountStats
from pixeltable.utils.arrow import to_pydict

from ..conftest import SampleFileServer
from ..utils import (
    DatabaseRoot,
    assert_schema_eq,
    ensure_s3_pytest_resources_access,
    get_image_files,
    make_test_arrow_table,
    pxt_raises,
    rerun_on_network_error,
    skip_test_if_not_installed,
    validate_update_status,
)


def validate_parquet_files(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    """Validate that the parquet files in the directory match the rows."""
    pq_table = pa_parquet.read_table(str(path))
    assert pq_table.num_rows == len(rows)

    col_names = list(rows[0].keys())
    assert set(pq_table.column_names) == set(col_names)

    pydict = to_pydict(pq_table)
    for col_name in col_names:
        for i, row in enumerate(rows):
            expected = row[col_name]
            actual = pydict[col_name][i]
            if isinstance(expected, np.ndarray):
                array_val: np.ndarray
                if isinstance(actual, np.ndarray):
                    array_val = actual
                else:
                    assert isinstance(actual, list)
                    array_val = np.array(actual)
                if array_val.shape != expected.shape:
                    array_val = array_val.reshape(expected.shape)
                assert np.array_equal(array_val, expected), f'Row {i}, column {col_name}: arrays differ'
            else:
                assert actual == expected, f'Row {i}, column {col_name}: {actual} != {expected}'


@pxt.udf
def fail_on_value(i: int, bad_val: int) -> int:
    if i == bad_val:
        raise ValueError(f'bad value {i}')
    return i


class TestParquet:
    @pytest.mark.db_roots(
        'local', reason='uses import_pandas; an in-memory DataFrame source is not yet supported over the proxy'
    )
    def test_import_parquet_examples(self, uses_db: None, tmp_path: pathlib.Path) -> None:
        skip_test_if_not_installed('pyarrow')

        pdts = []
        pqts = []
        test_path = 'tests/data/datasets/'
        file_list = [
            'bank_failures.parquet',
            'gold_vs_bitcoin.parquet',
            'iris.parquet',
            'search_trends.parquet',
            'table.parquet',
            'taq.parquet',
            'titanic.parquet',
            'userdata.parquet',
            'v0.7.1.parquet',
            # This one fails on Pandas 3.0 (bug in Pandas?)
            # 'v0.7.1.column-metadata-handling-2.parquet',
            'v0.7.1.some-named-index.parquet',
            'v0.7.1.all-named-index.parquet',
            # 'transactions-t4-20.parquet'
        ]
        for i, fn in enumerate(file_list):
            xfile = test_path + fn
            try:
                pddf = pd.read_parquet(xfile)
            except Exception as e:
                raise RuntimeError(f'Error reading {fn} with pandas: {e}') from e
            print(len(pddf))
            print(pddf.dtypes)
            print(pddf.head())
            pdname = 'pdtable_' + str(i)
            pdts.append(pxt.io.import_pandas(pdname, pddf))
            pqname = 'pqtable_' + str(i)
            pqts.append(pxt.io.import_parquet(pqname, parquet_path=xfile))

        for fn, pdt, pqt in zip(file_list, pdts, pqts):
            print(fn, 'row count: ', pqt.count())
            if pdt.columns != pqt.columns:
                print(pdt.columns)
                print(pqt.columns)
            assert pdt.count() == pqt.count()

        for fn, pqt in zip(file_list, pqts):
            len1 = pqt.count()
            xfile = test_path + fn
            pqt.insert(xfile)
            assert pqt.count() == len1 * 2

    @pytest.mark.parametrize(
        'source',
        [
            'https://raw.githubusercontent.com/apache/parquet-testing/master/data/alltypes_plain.parquet',
            's3://pxt-test/pytest-resources/alltypes_plain.parquet',
        ],
    )
    @rerun_on_network_error()
    def test_import_parquet_from_remote(self, db_root: DatabaseRoot, source: str) -> None:
        p = db_root.make_catalog_path
        skip_test_if_not_installed('pyarrow')
        if source.startswith('s3://'):
            ensure_s3_pytest_resources_access()
        tab = pxt.create_table(p('from_remote_parquet'), source=source, source_format='parquet')
        assert tab.count() == 8
        for col in (
            'id',
            'bool_col',
            'tinyint_col',
            'smallint_col',
            'int_col',
            'bigint_col',
            'float_col',
            'double_col',
        ):
            assert col in tab.columns()
        rows = tab.order_by(tab.id).collect()
        r0, r1 = rows[0], rows[1]
        assert r0['id'] == 0 and r0['bool_col'] is True
        assert r0['tinyint_col'] == 0 and r0['smallint_col'] == 0 and r0['int_col'] == 0
        assert r0['bigint_col'] == 0 and r0['float_col'] == 0.0 and r0['double_col'] == 0.0
        assert r1['id'] == 1 and r1['bool_col'] is False
        assert r1['tinyint_col'] == 1 and r1['smallint_col'] == 1 and r1['int_col'] == 1
        assert r1['bigint_col'] == 10 and r1['double_col'] == 10.1
        assert abs(r1['float_col'] - 1.1) < 1e-5  # float32 precision

    @pytest.mark.db_roots(
        'local', 'proxy', reason='Fails due to UTC datetimes returned by cloud-hosted tables [PXT-1321]'
    )
    def test_import_parquet(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        p = db_root.make_catalog_path
        skip_test_if_not_installed('pyarrow')
        import pyarrow as pa
        from pyarrow import parquet

        from pixeltable.utils.arrow import iter_tuples

        parquet_dir = tmp_path / 'test_data'
        parquet_dir.mkdir()
        _ = make_test_arrow_table(parquet_dir)

        tab = pxt.io.import_parquet(p('test_parquet'), parquet_path=parquet_dir)
        assert p('test_parquet') in pxt.list_tables(p(''))
        assert tab is not None
        num_elts = tab.count()
        arrow_tab: pa.Table = parquet.read_table(str(parquet_dir))
        assert num_elts == arrow_tab.num_rows
        assert set(tab.columns()) == set(arrow_tab.column_names)

        result_set = tab.order_by(tab.c_id).collect()

        for tup, arrow_tup in zip(result_set, iter_tuples(arrow_tab)):
            assert tup['c_id'] == arrow_tup['c_id']
            for col, val in tup.items():
                if val is None:
                    assert arrow_tup[col] is None
                    continue

                if isinstance(val, np.ndarray):
                    assert (val == arrow_tup[col]).all()
                elif isinstance(val, datetime.datetime):
                    assert val == arrow_tup[col].astimezone(None)
                else:
                    assert val == arrow_tup[col]

    def test_array_dtype_round_trip(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('test_dtypes'),
            {
                'idx': pxt.Int | None,
                'f32': pxt.Array[(2,), np.float32] | None,
                'f64': pxt.Array[(2,), np.float64] | None,
                'i32': pxt.Array[(2,), np.int32] | None,
                'u8': pxt.Array[(2,), np.uint8] | None,
            },
        )
        rows = [
            {
                'idx': i,
                'f32': np.array([i, 0.5], dtype=np.float32),
                'f64': np.array([i + 1e-10, 0.1], dtype=np.float64),
                'i32': np.array([i, -i], dtype=np.int32),
                'u8': np.array([i, 255], dtype=np.uint8),
            }
            for i in range(3)
        ]
        validate_update_status(t.insert(rows), expected_rows=len(rows))

        export_path = tmp_path / 'export.pq'
        pxt.io.export_parquet(t.order_by(t.idx), export_path)
        t2 = pxt.io.import_parquet(p('test_dtypes_rt'), parquet_path=export_path)
        assert_schema_eq(t2, t)
        for row, orig in zip(t2.order_by(t2.idx).collect(), t.order_by(t.idx).collect()):
            for col in ('f32', 'f64', 'i32', 'u8'):
                assert row[col].dtype == orig[col].dtype and np.array_equal(row[col], orig[col]), col

    def test_insert_parquet(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        p = db_root.make_catalog_path
        skip_test_if_not_installed('pyarrow')

        parquet_dir = tmp_path / 'test_data'
        parquet_dir.mkdir()
        _ = make_test_arrow_table(parquet_dir)

        # This test passes only a directory to the parquet reader. The source_format must be explicit in this case.
        tab = pxt.io.import_parquet(p('test_parquet'), parquet_path=str(parquet_dir), source_format='parquet')
        len1 = tab.count()
        tab.insert(parquet_dir, source_format='parquet')
        assert tab.count() == len1 * 2

    def test_insert_parquet_nested(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        p = db_root.make_catalog_path
        skip_test_if_not_installed('pyarrow')

        # a directory whose parquet files live in subdirectories; the reader discovers them recursively. In hosted
        # mode the client ships the tree and the daemon reassembles it, so the nesting must survive the round-trip.
        parquet_dir = tmp_path / 'nested_data'
        (parquet_dir / 'sub1').mkdir(parents=True)
        (parquet_dir / 'sub2').mkdir(parents=True)
        make_test_arrow_table(parquet_dir / 'sub1')
        make_test_arrow_table(parquet_dir / 'sub2')

        tab = pxt.io.import_parquet(p('nested_parquet'), parquet_path=str(parquet_dir), source_format='parquet')
        len1 = tab.count()
        assert len1 == 10  # 5 rows in each of the two subdirectory files
        tab.insert(str(parquet_dir), source_format='parquet')
        assert tab.count() == len1 * 2

    def test_insert_row_groups_single_version(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        """An insert from a Parquet file with several row groups creates one version of the table and of each view."""
        p = db_root.make_catalog_path
        parquet_path = tmp_path / 'batches.parquet'
        pa_parquet.write_table(pa.table({'n': list(range(6))}), str(parquet_path), row_group_size=2)
        assert pa_parquet.ParquetFile(str(parquet_path)).num_row_groups == 3

        t = pxt.create_table(p('tbl'), {'n': pxt.Int})
        t.insert([{'n': 100}])
        v = pxt.create_view(p('v'), t, additional_columns={'n2': t.n * 2})
        fv = pxt.create_view(p('fv'), v.where(v.n % 2 == 0))
        assert t.get_metadata()['version'] == 1
        assert v.get_metadata()['version'] == 0
        assert fv.get_metadata()['version'] == 0

        validate_update_status(
            t.insert(str(parquet_path), source_format='parquet'),
            expected_row_counts=RowCountStats(inserted_rows=6),
            expected_cascade_row_counts=RowCountStats(inserted_rows=9),
        )
        assert t.get_metadata()['version'] == 2
        assert v.get_metadata()['version'] == 1
        assert fv.get_metadata()['version'] == 1
        assert v.select(v.n, v.n2).order_by(v.n).collect()['n2'] == [0, 2, 4, 6, 8, 10, 200]
        assert fv.select(fv.n).order_by(fv.n).collect()['n'] == [0, 2, 4, 100]

        t.revert()
        assert t.select(t.n).collect()['n'] == [100]
        assert v.select(v.n2).collect()['n2'] == [200]
        assert fv.select(fv.n).collect()['n'] == [100]

    @pytest.mark.db_roots('local', reason='Parquet source references local media files')
    def test_insert_media_row_groups(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        """A multi-row-group media insert populates its computed image view and creates one version of each table."""
        image_path = get_image_files()[0]
        with PIL.Image.open(image_path) as image:
            width, height = image.size
        row_group_size = 1000
        num_rows = 3 * row_group_size + 1
        parquet_path = tmp_path / 'media.parquet'
        pa_parquet.write_table(
            pa.table({'n': list(range(num_rows)), 'img': [str(image_path)] * num_rows}),
            parquet_path,
            row_group_size=row_group_size,
        )
        t = pxt.create_table(db_root.make_catalog_path('media'), {'n': pxt.Int, 'img': pxt.Image})
        v = pxt.create_view(
            db_root.make_catalog_path('rotated'), t, additional_columns={'rot': t.img.transpose(Transpose.ROTATE_90)}
        )

        validate_update_status(
            t.insert(str(parquet_path), source_format='parquet'),
            expected_row_counts=RowCountStats(inserted_rows=num_rows),
            expected_cascade_row_counts=RowCountStats(inserted_rows=num_rows),
        )
        assert t.get_metadata()['version'] == 1
        assert v.get_metadata()['version'] == 1
        assert t.select(t.n).order_by(t.n).collect()['n'] == list(range(num_rows))
        result = v.select(v.n, width=v.rot.width, height=v.rot.height).order_by(v.n).collect()
        assert result['n'] == list(range(num_rows))
        assert result['width'] == [height] * num_rows
        assert result['height'] == [width] * num_rows

    def test_insert_empty_dir(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        if db_root.id != 'proxy':
            pytest.skip('rejecting an empty directory is specific to the hosted insert path')
        p = db_root.make_catalog_path
        empty_dir = tmp_path / 'empty'
        empty_dir.mkdir()
        tab = pxt.create_table(p('empty_src'), {'c_id': pxt.Int | None})
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='empty directory'):
            tab.insert(str(empty_dir), source_format='parquet')

    @pytest.mark.db_roots(
        'local',
        reason='export is read-side (collect then write a local parquet); dual-mode conversion is a separate follow-up',
    )
    def test_export_parquet_simple(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        p = db_root.make_catalog_path
        skip_test_if_not_installed('pyarrow')
        from zoneinfo import ZoneInfo

        import pyarrow as pa
        from pyarrow import parquet

        t = pxt.create_table(
            p('test1'),
            {'c1': pxt.Int | None, 'c2': pxt.String | None, 'c3': pxt.Timestamp | None, 'c4': pxt.Json | None},
        )

        tz = ZoneInfo('America/Anchorage')
        ts1 = datetime.datetime(2012, 1, 1, 12, 0, 0, 25, tz)
        ts2 = datetime.datetime(2012, 2, 1, 12, 0, 0, 25, tz)
        json_val1 = {'int_val': 100, 'str_val': 'hello'}
        json_val2 = {'int_val': 200, 'str_val': 'world'}
        t.insert(
            [{'c1': 1, 'c2': 'row1', 'c3': ts1, 'c4': json_val1}, {'c1': 2, 'c2': 'row2', 'c3': ts2, 'c4': json_val2}]
        )

        export_file1 = tmp_path / 'test1.pq'
        pxt.io.export_parquet(t, export_file1)
        assert export_file1.exists()
        pq1 = parquet.read_table(str(export_file1))
        assert pq1.num_rows == 2
        assert pq1.column_names == ['c1', 'c2', 'c3', 'c4']
        assert pq1.schema.types[:3] == [pa.int64(), pa.string(), pa.timestamp('us', tz='UTC')]
        assert pa.types.is_struct(pq1.schema.types[3])
        assert pa.array(pq1.column('c1'), type='int64').equals(pa.array([1, 2]))
        assert pa.array(pq1.column('c2'), type='str').equals(pa.array(['row1', 'row2']))
        assert pa.array(pq1.column('c3')).equals(  # type: ignore[call-overload]
            pa.array([ts1.astimezone(datetime.timezone.utc), ts2.astimezone(datetime.timezone.utc)])
        )
        c4_data = pq1.column('c4').to_pylist()
        assert c4_data == [json_val1, json_val2]

        export_file2 = tmp_path / 'test2.pq'
        pxt.io.export_parquet(t.select(t.c1, t.c2), export_file2)
        assert export_file2.exists()
        pq2 = parquet.read_table(str(export_file2))
        assert pq2.num_rows == 2
        assert pq2.column_names == ['c1', 'c2']
        assert pa.array(pq2.column('c1'), type='int64').equals(pa.array([1, 2]))
        assert pa.array(pq2.column('c2'), type='str').equals(pa.array(['row1', 'row2']))

        export_file3 = tmp_path / 'test3.pq'
        pxt.io.export_parquet(t.where(t.c1 == 1), str(export_file3))
        assert export_file3.exists()
        pq3 = parquet.read_table(str(export_file3))
        assert pq3.num_rows == 1
        assert pq3.column_names == ['c1', 'c2', 'c3', 'c4']
        assert pa.array(pq3.column('c1'), type='int64').equals(pa.array([1]))
        assert pa.array(pq3.column('c2'), type='str').equals(pa.array(['row1']))
        assert pa.array(pq3.column('c3')).equals(  # type: ignore[call-overload]
            pa.array([ts1.astimezone(datetime.timezone.utc)])
        )
        c4_data = pq3.column('c4').to_pylist()
        assert c4_data == [json_val1]

        it = pxt.io.import_parquet(p('imported_test1'), parquet_path=str(export_file1))
        assert it.count() == t.count()
        assert_schema_eq(it, t)
        assert it.select(it.c1).order_by(it.c1).collect() == t.select(t.c1).order_by(t.c1).collect()
        assert it.select(it.c2).order_by(it.c1).collect() == t.select(t.c2).order_by(t.c1).collect()
        c3_result = it.select(it.c3).order_by(it.c1).collect()
        assert c3_result == t.select(t.c3).order_by(t.c1).collect(), c3_result
        assert it.select(it.c4).order_by(it.c1).collect() == t.select(t.c4).order_by(t.c1).collect()

        it = pxt.io.import_parquet(p('imported_test2'), parquet_path=str(export_file2))
        assert it.count() == t.count()
        assert it.columns() == ['c1', 'c2']
        assert it.c1.col_type == t.c1.col_type
        assert it.c2.col_type == t.c2.col_type
        assert it.select(it.c1).order_by(it.c1).collect() == t.select(t.c1).order_by(t.c1).collect()
        assert it.select(it.c2).order_by(it.c1).collect() == t.select(t.c2).order_by(t.c1).collect()

        it = pxt.io.import_parquet(p('imported_test3'), parquet_path=str(export_file3))
        assert it.count() == 1
        assert_schema_eq(it, t)
        assert it.select(it.c1).collect() == t.where(t.c1 == 1).select(t.c1).collect()
        assert it.select(it.c2).collect() == t.where(t.c1 == 1).select(t.c2).collect()
        assert it.select(it.c3).collect() == t.where(t.c1 == 1).select(t.c3).collect()
        assert it.select(it.c4).collect() == t.where(t.c1 == 1).select(t.c4).collect()

    @pytest.mark.db_roots('local', reason='export writes to a local Parquet directory')
    def test_export_parquet_empty(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        skip_test_if_not_installed('pyarrow')
        p = db_root.make_catalog_path
        t = pxt.create_table(p('source'), {'id': pxt.Int | None})
        t.insert(id=1)

        export_path = tmp_path / 'empty.parquet'
        pxt.io.export_parquet(t.where(t.id < 0), export_path)

        imported = pxt.io.import_parquet(p('imported'), parquet_path=export_path)
        assert_schema_eq(imported, t)
        assert imported.count() == 0

    @pytest.mark.db_roots(
        'local',
        reason='export is read-side (collect then write a local parquet); dual-mode conversion is a separate follow-up',
    )
    def test_export_parquet(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        p = db_root.make_catalog_path
        skip_test_if_not_installed('pyarrow')
        import pyarrow as pa
        from pyarrow import parquet

        parquet_dir = tmp_path / 'test_data'
        parquet_dir.mkdir()
        orig_file_path = make_test_arrow_table(parquet_dir)

        tab = pxt.io.import_parquet(p('test_parquet'), parquet_path=str(parquet_dir), source_format='parquet')
        assert p('test_parquet') in pxt.list_tables(p(''))
        assert tab is not None
        result_before = tab.order_by(tab.c_id).collect()

        export_path = tmp_path / 'exported'
        pxt.io.export_parquet(tab.select(), export_path)
        assert export_path.exists()

        # verify the data is same by reading it back into pixeltable
        exported_tab = pxt.io.import_parquet(p('exported'), parquet_path=str(export_path))
        assert p('exported') in pxt.list_tables(p(''))
        assert exported_tab is not None
        assert tab.count() == exported_tab.count()
        assert_schema_eq(exported_tab, tab)
        result_after = exported_tab.order_by(exported_tab.c_id).collect()
        for tup1, tup2 in zip(result_before, result_after):
            for (col1, val1), (col2, val2) in zip(tup1.items(), tup2.items()):
                assert col1 == col2
                if isinstance(val1, np.ndarray):
                    assert val1.all() == val2.all()
                else:
                    assert val1 == val2

        # verify the data is same by reading it back into pyarrow table
        exported_arrow_tab: pa.Table = parquet.read_table(str(export_path))
        orig_arrow_tab: pa.Table = parquet.read_table(orig_file_path)
        assert exported_arrow_tab.num_rows == orig_arrow_tab.num_rows
        assert exported_arrow_tab.column_names == orig_arrow_tab.column_names
        # assert exported_arrow_tab.equals(orig_arrow_tab)
        # and
        # assert exported_arrow_tab.schema == orig_arrow_tab.schema
        # Doesn't work because of two differences:
        # - c_id and c_int32 is DataType(int32) in pyarrow which maps
        #   to DataType(int64) in pixeltable (_pa_to_pt). So schema for
        #   these columns differ (values dont).
        # - c_timestamp has timezone=None. pyarrow interprets it as
        #   DataType(timestamp(us)) whereas pixeltable interprets is
        #   as DataType(timestamp(us, 'default timezone'))
        #   So the schema and value of that column differ.
        #

    def test_export_parquet_if_exists(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_if_exists'), {'a': pxt.Int | None})
        t.insert([{'a': 1}, {'a': 2}])
        export_path = tmp_path / 'exported'

        def exported_values() -> list[int]:
            return sorted(pa_parquet.read_table(str(export_path)).column('a').to_pylist())

        pxt.io.export_parquet(t, export_path, if_exists='replace')
        assert exported_values() == [1, 2]

        with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match='already exists'):
            pxt.io.export_parquet(t, export_path)
        with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match='already exists'):
            pxt.io.export_parquet(t, export_path, if_exists='error')
        assert exported_values() == [1, 2]

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match="`if_exists` must be one of: \\['error', 'replace'\\]"):
            pxt.io.export_parquet(t, export_path, if_exists='append')  # type: ignore[arg-type]

        unrelated = tmp_path / '.old_exported'
        unrelated.mkdir()
        (unrelated / 'keep.txt').write_text('keep')
        t.insert([{'a': 3}])
        pxt.io.export_parquet(t, export_path, if_exists='replace')
        assert exported_values() == [1, 2, 3]
        assert sorted(f.name for f in tmp_path.iterdir()) == ['.old_exported', 'exported']
        assert (unrelated / 'keep.txt').read_text() == 'keep'

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='bad value 3'):
            pxt.io.export_parquet(t.select(a=fail_on_value(t.a, 3)), export_path, if_exists='replace')
        assert exported_values() == [1, 2, 3]

        file_path = tmp_path / 'file.parquet'
        file_path.write_text('not a directory')
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='is a file, not a directory'):
            pxt.io.export_parquet(t, file_path, if_exists='replace')
        assert file_path.read_text() == 'not a directory'

        link_path = tmp_path / 'link'
        link_path.symlink_to(export_path, target_is_directory=True)
        dangling_path = tmp_path / 'dangling'
        dangling_path.symlink_to(tmp_path / 'missing', target_is_directory=True)
        modes: tuple[Literal['error', 'replace'], ...] = ('error', 'replace')
        for path in (link_path, dangling_path):
            for mode in modes:
                with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='is a symbolic link'):
                    pxt.io.export_parquet(t, path, if_exists=mode)
        assert exported_values() == [1, 2, 3]
        assert not (tmp_path / 'missing').exists()

    def test_export_parquet_image(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        p = db_root.make_catalog_path
        tab = pxt.create_table(p('test_image'), {'c1': pxt.Image | None})
        tab.insert([{'c1': get_image_files()[0]}])

        export_path = tmp_path / 'exported_image.parquet'
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="Cannot export image column 'c1'"):
            pxt.io.export_parquet(tab.select(), export_path)

        pxt.io.export_parquet(tab.select(), export_path, inline_images=True)
        assert export_path.exists()

        # Test that we can reimport the image (it will come back as bytes)
        _ = pxt.io.import_parquet(p('imported_image'), parquet_path=str(export_path))

    def test_import_images(
        self, db_root: DatabaseRoot, tmp_path: pathlib.Path, sample_file_server: SampleFileServer
    ) -> None:
        p = db_root.make_catalog_path
        valid_images = get_image_files()

        # Parquet with valid image paths/URLs
        img_url = sample_file_server.url(valid_images[3], db_root)
        img_data = pa.table({'image_path': [str(f) for f in valid_images[:3]] + [img_url]})
        img_pq = tmp_path / 'valid.parquet'
        pa_parquet.write_table(img_data, str(img_pq))

        img_t = pxt.create_table(
            p('valid_images'),
            source=str(img_pq),
            source_format='parquet',
            schema_overrides={'image_path': pxt.Image | None},
        )
        assert img_t.count() == 4

        # Bad media (a missing local path, an unreachable URL) is validated in the insert plan locally, honoring
        # on_error. Over the proxy the source rows are shipped and the missing local path is rejected during the
        # daemon's pre-insert row validation (before on_error applies), so this is exercised in local mode only.
        if db_root.id != 'local':
            return

        # Parquet with invalid local path and invalid URL
        bad_data = pa.table(
            {
                'image_path': [
                    valid_images[0],
                    'not_a_real_image.jpg',
                    sample_file_server.url('not_a_real_image.jpg'),
                    valid_images[1],
                ]
            }
        )
        bad_pq = tmp_path / 'bad.parquet'
        pa_parquet.write_table(bad_data, str(bad_pq))

        # on_error='abort' fails
        with pxt_raises(pxt.ErrorCode.PROVIDER_ERROR, match='Failed to download'):
            _ = pxt.create_table(
                p('bad_data_tbl'),
                source=str(bad_pq),
                source_format='parquet',
                schema_overrides={'image_path': pxt.Image | None},
                on_error='abort',
            )

        # on_error='ignore' succeeds
        error_t = pxt.create_table(
            p('bad_ignore'),
            source=str(bad_pq),
            source_format='parquet',
            schema_overrides={'image_path': pxt.Image | None},
            on_error='ignore',
        )
        assert error_t.count() == 4
        errors = error_t.select(msg=error_t.image_path.errormsg).where(error_t.image_path.errormsg != None).collect()
        assert len(errors) == 2

    def test_export_array(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_array1'), {'idx': pxt.Int | None, 'a1': pxt.Array[(10, 10), np.int64] | None})
        rows = [{'idx': i, 'a1': np.ones((10, 10), dtype=np.int64) * i} for i in range(1000)]
        validate_update_status(t.insert(rows), expected_rows=len(rows))

        export_path = tmp_path / 'export.pq'
        pxt.io.export_parquet(t.order_by(t.idx), export_path)
        validate_parquet_files(export_path, rows)

    def test_export_null_fixed_shape_array(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_null_array'), {'idx': pxt.Int | None, 'a1': pxt.Array[(2, 2), np.int64] | None})
        rows: list[dict[str, Any]] = [{'idx': 0, 'a1': np.ones((2, 2), dtype=np.int64)}, {'idx': 1, 'a1': None}]
        validate_update_status(t.insert(rows), expected_rows=len(rows))

        export_path = tmp_path / 'export.pq'
        if int(pa.__version__.split('.')[0]) < 26:
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='PyArrow 26'):
                pxt.io.export_parquet(t.order_by(t.idx), export_path)
            return

        pxt.io.export_parquet(t.order_by(t.idx), export_path)
        validate_parquet_files(export_path, rows)

        imported = pxt.io.import_parquet(p('imported_null_array'), parquet_path=export_path)
        imported_rows = imported.order_by(imported.idx).collect()
        assert np.array_equal(imported_rows[0]['a1'], rows[0]['a1'])
        assert imported_rows[1]['a1'] is None

    def test_export_float_precision(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        p = db_root.make_catalog_path
        skip_test_if_not_installed('pyarrow')
        import pyarrow as pa
        from pyarrow import parquet

        t = pxt.create_table(p('test_float'), {'idx': pxt.Int | None, 'f': pxt.Float | None})
        values = [1.0000000001, 16777217.0, 1e300, -1e-300, 0.1, None]
        validate_update_status(t.insert([{'idx': i, 'f': v} for i, v in enumerate(values)]), expected_rows=len(values))

        export_path = tmp_path / 'export.pq'
        pxt.io.export_parquet(t.order_by(t.idx), export_path)
        pq_tab = parquet.read_table(str(export_path))
        assert pq_tab.schema.field('f').type == pa.float64()
        assert pq_tab.column('f').to_pylist() == values

        imported = pxt.io.import_parquet(p('test_float_rt'), parquet_path=str(export_path))
        assert imported.order_by(imported.idx).select(imported.f).collect()['f'] == values

    def test_export_ragged_array(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_array1'), {'idx': pxt.Int | None, 'a1': pxt.Array[(None, None), np.int64] | None})
        rng = np.random.default_rng(0)
        rows = [
            {'idx': i, 'a1': np.ones((rng.integers(1, 10) + 1, rng.integers(1, 10) + 1), dtype=np.int64) * i}
            for i in range(1000)
        ]
        validate_update_status(t.insert(rows), expected_rows=len(rows))

        export_path = tmp_path / 'export.pq'
        pxt.io.export_parquet(t.order_by(t.idx), export_path)
        validate_parquet_files(export_path, rows)

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Cannot export array column'):
            u = pxt.create_table(p('test_array2'), {'idx': pxt.Int | None, 'a1': pxt.Array[np.int64] | None})
            validate_update_status(u.insert(rows), expected_rows=len(rows))
            export_path = tmp_path / 'error.pq'
            pxt.io.export_parquet(u.order_by(u.idx), export_path)
