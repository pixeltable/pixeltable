import logging
import pathlib
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pytest

import pixeltable as pxt
from pixeltable.runtime import get_runtime
from pixeltable.utils.fault_injection import FaultLocation

from ..fault_injection import ExceptionFault
from ..utils import (
    DatabaseRoot,
    create_all_datatypes_tbl,
    iceberg_catalog,
    pxt_raises,
    skip_test_if_not_installed,
    validate_update_status,
)

if TYPE_CHECKING:
    from pyiceberg.catalog import Catalog


class TestIceberg:
    @classmethod
    def _catalog(cls, tmp_path: pathlib.Path) -> Any:
        return iceberg_catalog(tmp_path / 'warehouse')

    def test_export_all_types(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        """Export a table with every supported type and verify the Iceberg output."""
        skip_test_if_not_installed('pyiceberg')
        p = db_root.make_catalog_path
        t = create_all_datatypes_tbl(name=p('all_datatype_tbl'), arrow_compatible_json=True)

        # Iceberg has no fixed-shape tensor type; the caller is expected to project the
        # column to a list before exporting.
        query = t.select(
            t.row_id,
            t.c_audio,
            t.c_bool,
            t.c_date,
            t.c_float,
            t.c_image,
            t.c_int,
            t.c_json,
            t.c_string,
            t.c_timestamp,
            t.c_uuid,
            t.c_binary,
            t.c_video,
            t.c_document,
            c_array=t.c_array.to_list(),
        )

        rows = query.collect()
        catalog = TestIceberg._catalog(tmp_path)
        pxt.io.export_iceberg(query, catalog, 'pxt.all_types')

        iceberg_tbl = catalog.load_table('pxt.all_types')
        exported = iceberg_tbl.scan().to_arrow().to_pylist()

        assert len(exported) == len(rows)

        for exp_row, orig_row in zip(exported, rows):
            assert exp_row['c_string'] == orig_row['c_string']
            assert exp_row['c_int'] == orig_row['c_int']
            assert exp_row['c_float'] == pytest.approx(orig_row['c_float'])
            assert exp_row['c_bool'] == orig_row['c_bool']
            assert exp_row['c_date'] == orig_row['c_date']
            assert exp_row['c_uuid'] == orig_row['c_uuid']
            assert exp_row['c_binary'] == orig_row['c_binary']

            # JSON columns map to a unified struct in Iceberg; keys absent from a given source row
            # are filled with None (or [] for list-typed fields), so compare only the keys actually
            # present in the original row.
            for k, v in orig_row['c_json'].items():
                assert exp_row['c_json'][k] == v, k

            assert exp_row['c_array'] == orig_row['c_array']

            for col in ['c_video', 'c_audio', 'c_document']:
                assert isinstance(exp_row[col], str), f'{col} should be a string'
                assert exp_row[col] != '', f'{col} should not be empty'

            # Image bytes are inlined into the Iceberg row as `pa.binary()`.
            assert isinstance(exp_row['c_image'], bytes)
            assert len(exp_row['c_image']) > 0

    def test_export_fixed_shape_tensor_errors(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        """Fixed-shape array columns should raise; Iceberg has no analogous type."""
        skip_test_if_not_installed('pyiceberg')
        p = db_root.make_catalog_path
        catalog = TestIceberg._catalog(tmp_path)

        fixed = pxt.create_table(p('test_iceberg_tensor'), {'c_array': pxt.Array[(4,), pxt.Float] | None})
        fixed.insert([{'c_array': np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)}])
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='fixed-shape tensor'):
            pxt.io.export_iceberg(fixed, catalog, 'pxt.tensor_fixed')

    def test_export_variable_shape_array(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        """Variable-shape arrays map to pa.list_(...) and are exported as Iceberg lists."""
        skip_test_if_not_installed('pyiceberg')
        p = db_root.make_catalog_path
        variable = pxt.create_table(p('test_iceberg_tensor_var'), {'c_array': pxt.Array[(None,), pxt.Float] | None})
        variable.insert(
            [
                {'c_array': np.array([1.0, 2.0, 3.0], dtype=np.float32)},
                {'c_array': np.array([4.0, 5.0], dtype=np.float32)},
            ]
        )

        catalog = TestIceberg._catalog(tmp_path)
        pxt.io.export_iceberg(variable, catalog, 'pxt.tensor_var')

        exported = catalog.load_table('pxt.tensor_var').scan().to_arrow().to_pylist()
        assert sorted(r['c_array'] for r in exported) == [[1.0, 2.0, 3.0], [4.0, 5.0]]

    def test_export_with_nulls(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        """Verify null handling across multiple types."""
        skip_test_if_not_installed('pyiceberg')
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('test_iceberg_nulls'),
            {
                'c_int': pxt.Int | None,
                'c_string': pxt.String | None,
                'c_float': pxt.Float | None,
                'c_json': pxt.Json | None,
                'c_timestamp': pxt.Timestamp | None,
            },
        )
        t.insert(
            [
                {'c_int': 1, 'c_string': None, 'c_float': None, 'c_json': None, 'c_timestamp': None},
                {'c_int': None, 'c_string': 'hello', 'c_float': 1.5, 'c_json': {'a': 1}, 'c_timestamp': None},
            ]
        )

        catalog = TestIceberg._catalog(tmp_path)
        pxt.io.export_iceberg(t, catalog, 'pxt.nulls')

        iceberg_tbl = catalog.load_table('pxt.nulls')
        exported = iceberg_tbl.scan().to_arrow().sort_by([('c_int', 'ascending')]).to_pylist()

        # First row: c_int=1, others null
        first = next(r for r in exported if r['c_int'] == 1)
        assert first['c_string'] is None
        assert first['c_float'] is None
        assert first['c_json'] is None
        assert first['c_timestamp'] is None

        # Second row: c_int=None, c_string='hello'
        second = next(r for r in exported if r['c_int'] is None)
        assert second['c_string'] == 'hello'

    def test_export_with_query(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        """Test export with filtering and column selection."""
        skip_test_if_not_installed('pyiceberg')
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_iceberg_query'), {'c_int': pxt.Int | None, 'c_string': pxt.String | None})
        rows = [{'c_int': i, 'c_string': f'row_{i}'} for i in range(10)]
        validate_update_status(t.insert(rows), expected_rows=10)

        catalog = TestIceberg._catalog(tmp_path)

        # Filtered
        pxt.io.export_iceberg(t.where(t.c_int < 5), catalog, 'pxt.filtered')
        filtered = catalog.load_table('pxt.filtered').scan().to_arrow()
        assert filtered.num_rows == 5

        # Column subset
        pxt.io.export_iceberg(t.select(t.c_string), catalog, 'pxt.subset')
        subset = catalog.load_table('pxt.subset').scan().to_arrow()
        assert subset.num_rows == 10
        assert subset.column_names == ['c_string']

    def test_if_exists(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        """Verify error/replace/append branches of if_exists."""
        skip_test_if_not_installed('pyiceberg')
        p = db_root.make_catalog_path

        t = pxt.create_table(p('test_iceberg_if_exists'), {'c_int': pxt.Int | None, 'c_string': pxt.String | None})
        t.insert([{'c_int': i, 'c_string': f'row_{i}'} for i in range(5)])

        catalog = TestIceberg._catalog(tmp_path)

        pxt.io.export_iceberg(t, catalog, 'pxt.if_exists')
        assert catalog.load_table('pxt.if_exists').scan().to_arrow().num_rows == 5

        # Default: error
        with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match='already exists'):
            pxt.io.export_iceberg(t, catalog, 'pxt.if_exists')

        # Replace: drops + recreates, ends with same row count and leaves no temp table.
        pxt.io.export_iceberg(t.where(t.c_int < 3), catalog, 'pxt.if_exists', if_exists='replace')
        assert catalog.load_table('pxt.if_exists').scan().to_arrow().num_rows == 3
        leftover = [name for _, name in catalog.list_tables('pxt') if name.startswith('if_exists__pxt_tmp_')]
        assert leftover == []

        # Append: doubles the row count
        pxt.io.export_iceberg(t.where(t.c_int < 3), catalog, 'pxt.if_exists', if_exists='append')
        assert catalog.load_table('pxt.if_exists').scan().to_arrow().num_rows == 6

        # Invalid if_exists value
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='must be one of'):
            pxt.io.export_iceberg(t, catalog, 'pxt.if_exists', if_exists='badval')  # type: ignore[arg-type]

        # Replace + preflight failure: existing table must be preserved.
        bad = pxt.create_table(p('test_iceberg_replace_bad'), {'c_array': pxt.Array[(4,), pxt.Float] | None})
        bad.insert([{'c_array': np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)}])
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='fixed-shape tensor'):
            pxt.io.export_iceberg(bad, catalog, 'pxt.if_exists', if_exists='replace')
        assert catalog.load_table('pxt.if_exists').scan().to_arrow().num_rows == 6

        # Invalid table_name: empty namespace or empty name segments must be rejected up front.
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='namespace-qualified'):
            pxt.io.export_iceberg(t, catalog, '.tbl')
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='namespace-qualified'):
            pxt.io.export_iceberg(t, catalog, 'ns.')

    def test_failure_handling(
        self, db_root: DatabaseRoot, fault_injection: None, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify that export failures preserve the existing table and attempt temporary-table cleanup."""
        skip_test_if_not_installed('pyiceberg')
        p = db_root.make_catalog_path

        t = pxt.create_table(p('test_iceberg_faults'), {'c_int': pxt.Int | None, 'c_string': pxt.String | None})
        t.insert([{'c_int': i, 'c_string': f'row_{i}'} for i in range(5)])

        catalog = TestIceberg._catalog(tmp_path)
        pxt.io.export_iceberg(t, catalog, 'pxt.faults')
        assert catalog.load_table('pxt.faults').scan().to_arrow().num_rows == 5

        # Replace path: a failure while writing the temp table or just before the swap must preserve
        # the existing table and drop the temp table.
        for loc in (FaultLocation.IO_EXPORT_ICEBERG_WRITE_TEMP, FaultLocation.IO_EXPORT_ICEBERG_BEFORE_SWAP):
            fault = ExceptionFault(RuntimeError('synthetic failure'))
            get_runtime().fault_manager.inject_fault(loc, fault)
            with pxt_raises(pxt.ErrorCode.INTERNAL_ERROR, match='failed to write'):
                pxt.io.export_iceberg(t.where(t.c_int < 3), catalog, 'pxt.faults', if_exists='replace')
            fault.assert_count(1)
            assert catalog.load_table('pxt.faults').scan().to_arrow().num_rows == 5
            leftover = [name for _, name in catalog.list_tables('pxt') if '__pxt_tmp_' in name]
            assert leftover == []

        # A failed cleanup must preserve the write error and leave the target intact.
        write_error = RuntimeError('synthetic write failure')
        fault = ExceptionFault(write_error)
        get_runtime().fault_manager.inject_fault(FaultLocation.IO_EXPORT_ICEBERG_WRITE_TEMP, fault)

        drop_calls: list[str] = []

        def fail_drop(identifier: str) -> None:
            drop_calls.append(identifier)
            raise OSError('synthetic cleanup failure')

        visible: list[str] = []

        # caplog cannot see this warning: the pixeltable logger does not propagate and the console
        # handler keeps only user_visible records, so collect it here with the same check.
        class _VisibleWarnings(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if getattr(record, 'user_visible', False):
                    visible.append(record.getMessage())

        handler = _VisibleWarnings()
        pixeltable_logger = logging.getLogger('pixeltable')
        pixeltable_logger.addHandler(handler)
        try:
            with monkeypatch.context() as patch:
                patch.setattr(catalog, 'drop_table', fail_drop)
                with pxt_raises(pxt.ErrorCode.INTERNAL_ERROR, match='synthetic write failure') as failure:
                    pxt.io.export_iceberg(t, catalog, 'pxt.faults', if_exists='replace')
        finally:
            pixeltable_logger.removeHandler(handler)
        assert isinstance(failure.value.__cause__, RuntimeError)
        assert failure.value.__cause__.args == write_error.args
        fault.assert_count(1)
        assert catalog.load_table('pxt.faults').scan().to_arrow().num_rows == 5
        leftover = [name for _, name in catalog.list_tables('pxt') if name.startswith('faults__pxt_tmp_')]
        assert len(drop_calls) == 1
        assert len(leftover) == 1
        assert drop_calls[0] == f'pxt.{leftover[0]}'
        assert any(
            leftover[0] in message and 'failed to drop temporary Iceberg table' in message for message in visible
        )

        # Append path: a mid-append failure must roll back, leaving the existing table unchanged.
        fault = ExceptionFault(RuntimeError('synthetic failure'))
        get_runtime().fault_manager.inject_fault(FaultLocation.IO_EXPORT_ICEBERG_APPEND, fault)
        with pxt_raises(pxt.ErrorCode.INTERNAL_ERROR, match='failed to append'):
            pxt.io.export_iceberg(t, catalog, 'pxt.faults', if_exists='append')
        fault.assert_count(1)
        assert catalog.load_table('pxt.faults').scan().to_arrow().num_rows == 5

    @pytest.mark.db_roots('local', reason='Uses a local SQLite Iceberg catalog and does not need a hosted database.')
    @pytest.mark.parametrize(
        ('target_exists', 'fail_stage', 'check_fails'),
        [
            (False, 'rename', False),
            (True, 'drop', False),
            (True, 'rename', False),
            (False, 'rename', True),
            (True, 'drop_before', True),
        ],
    )
    def test_replace_swap_failure_preserves_temp(
        self, db_root: DatabaseRoot, tmp_path: pathlib.Path, target_exists: bool, fail_stage: str, check_fails: bool
    ) -> None:
        """A failed catalog swap must not let cleanup remove the completed export."""
        skip_test_if_not_installed('pyiceberg')
        p = db_root.make_catalog_path

        t = pxt.create_table(p('test_iceberg_swap_failure'), {'c_int': pxt.Int | None, 'c_string': pxt.String | None})
        expected_rows = [{'c_int': i, 'c_string': f'row_{i}'} for i in range(3)]
        t.insert(expected_rows)

        catalog = TestIceberg._catalog(tmp_path)
        if target_exists:
            pxt.io.export_iceberg(t.where(t.c_int == 0), catalog, 'pxt.swap_failure')
            assert catalog.load_table('pxt.swap_failure').scan().to_arrow().num_rows == 1

        class FailingCatalog:
            def __init__(self, inner: 'Catalog') -> None:
                self._inner = inner

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

            def drop_table(self, identifier: str, *args: Any, **kwargs: Any) -> Any:
                if fail_stage == 'drop_before' and identifier == 'pxt.swap_failure':
                    raise PermissionError('synthetic failure before dropping target')
                result = self._inner.drop_table(identifier, *args, **kwargs)
                if fail_stage == 'drop' and identifier == 'pxt.swap_failure':
                    raise OSError('synthetic failure after dropping target')
                return result

            def table_exists(self, identifier: str) -> bool:
                if check_fails:
                    raise OSError('synthetic target lookup failure')
                return self._inner.table_exists(identifier)

            def rename_table(self, *args: Any, **kwargs: Any) -> None:
                if fail_stage == 'rename':
                    raise OSError('synthetic rename failure')
                self._inner.rename_table(*args, **kwargs)

        catalog_with_failure: Any = FailingCatalog(catalog)
        with pxt_raises(pxt.ErrorCode.INTERNAL_ERROR, match='failed to write') as failure:
            pxt.io.export_iceberg(t, catalog_with_failure, 'pxt.swap_failure', if_exists='replace')

        from pyiceberg.exceptions import NoSuchTableError

        if fail_stage == 'drop_before':
            assert catalog.load_table('pxt.swap_failure').scan().to_arrow().to_pylist() == expected_rows[:1]
        else:
            with pytest.raises(NoSuchTableError):
                catalog.load_table('pxt.swap_failure')

        temp_names = [name for _, name in catalog.list_tables('pxt') if name.startswith('swap_failure__pxt_tmp_')]
        assert len(temp_names) == 1
        assert temp_names[0] in failure.value.message
        temp_rows = catalog.load_table(f'pxt.{temp_names[0]}').scan().to_arrow().to_pylist()
        assert sorted(temp_rows, key=lambda row: row['c_int']) == expected_rows

    @pytest.mark.db_roots('local', reason='Uses a local SQLite Iceberg catalog and does not need a hosted database.')
    @pytest.mark.parametrize('fail_stage', ['drop_before', 'rename_after'])
    def test_replace_swap_failure_cleans_temp_if_target_exists(
        self, db_root: DatabaseRoot, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, fail_stage: str
    ) -> None:
        """A failed swap must not accumulate temp tables when the target remains available."""
        skip_test_if_not_installed('pyiceberg')
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_iceberg_swap_cleanup'), {'c_int': pxt.Int | None, 'c_string': pxt.String | None})
        expected_rows = [{'c_int': i, 'c_string': f'row_{i}'} for i in range(3)]
        t.insert(expected_rows)
        catalog = TestIceberg._catalog(tmp_path)
        pxt.io.export_iceberg(t.where(t.c_int == 0), catalog, 'pxt.swap_cleanup')

        drop_table = catalog.drop_table
        rename_table = catalog.rename_table

        def failing_drop(identifier: str) -> None:
            if identifier == 'pxt.swap_cleanup':
                raise PermissionError('synthetic failure before dropping target')
            drop_table(identifier)

        def failing_rename(from_identifier: str, to_identifier: str) -> None:
            rename_table(from_identifier, to_identifier)
            raise OSError('synthetic failure after renaming target')

        if fail_stage == 'drop_before':
            monkeypatch.setattr(catalog, 'drop_table', failing_drop)
        else:
            monkeypatch.setattr(catalog, 'rename_table', failing_rename)

        for _ in range(3):
            with pxt_raises(pxt.ErrorCode.INTERNAL_ERROR, match='failed to write') as failure:
                pxt.io.export_iceberg(t, catalog, 'pxt.swap_cleanup', if_exists='replace')
            target_rows = catalog.load_table('pxt.swap_cleanup').scan().to_arrow().to_pylist()
            assert sorted(target_rows, key=lambda row: row['c_int']) == (
                expected_rows[:1] if fail_stage == 'drop_before' else expected_rows
            )
            assert catalog.list_tables('pxt') == [('pxt', 'swap_cleanup')]
            assert '__pxt_tmp_' not in failure.value.message

    def test_append_schema_mismatch(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        """Appending a query whose schema doesn't match the existing Iceberg table should raise."""
        skip_test_if_not_installed('pyiceberg')
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('test_iceberg_mismatch'),
            {'c_int': pxt.Int | None, 'c_string': pxt.String | None, 'c_float': pxt.Float | None},
        )
        t.insert([{'c_int': 1, 'c_string': 'a', 'c_float': 1.0}])

        catalog = TestIceberg._catalog(tmp_path)
        pxt.io.export_iceberg(t, catalog, 'pxt.mismatch')

        # Subset of columns: missing 'c_float'
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match='not compatible'):
            pxt.io.export_iceberg(t.select(t.c_int, t.c_string), catalog, 'pxt.mismatch', if_exists='append')

    def test_export_json_invalid_rejected(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        """JSON columns whose values cannot be reduced to a single arrow type must be rejected."""
        skip_test_if_not_installed('pyiceberg')
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_iceberg_bad_json'), {'c_json': pxt.Json | None})
        catalog = TestIceberg._catalog(tmp_path)

        # Mixed struct and list shapes across rows: pa.infer_type() can't unify them.
        t.insert([{'c_json': {'a': 1}}, {'c_json': [1, 2, 3]}])
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='mixed types'):
            pxt.io.export_iceberg(t, catalog, 'pxt.bad_json')
        t.delete()

        # List with incompatible element types: infer succeeds but coercion fails at batch build.
        t.insert([{'c_json': [1, 'a', 2]}])
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='cannot be coerced'):
            pxt.io.export_iceberg(t, catalog, 'pxt.bad_json')
        t.delete()

        # Struct field with no non-None values: Iceberg has no null-only type.
        t.insert([{'c_json': {'a': None}}, {'c_json': {'a': None}}])
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='every sampled'):
            pxt.io.export_iceberg(t, catalog, 'pxt.bad_json')
        t.delete()

    def test_schema_override(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        """`schema_overrides` pins arrow types for specified columns."""
        skip_test_if_not_installed('pyiceberg')
        p = db_root.make_catalog_path
        catalog = TestIceberg._catalog(tmp_path)

        # Null-only JSON field: an explicit struct override pins the column type so the export succeeds.
        t = pxt.create_table(p('test_iceberg_override_null'), {'c_json': pxt.Json | None})
        t.insert([{'c_json': {'a': None}}, {'c_json': {'a': None}}])
        override = {'c_json': pa.struct([pa.field('a', pa.string())])}
        pxt.io.export_iceberg(t, catalog, 'pxt.override_null', schema_overrides=override)
        exported = catalog.load_table('pxt.override_null').scan().to_arrow()
        assert exported.num_rows == 2
        assert all(r['c_json']['a'] is None for r in exported.to_pylist())

        # Scalar downcast: int64 -> int32 round-trips with matching values.
        t2 = pxt.create_table(p('test_iceberg_override_int'), {'c_int': pxt.Int | None})
        t2.insert([{'c_int': i} for i in range(3)])
        pxt.io.export_iceberg(t2, catalog, 'pxt.override_int', schema_overrides={'c_int': pa.int32()})
        loaded = catalog.load_table('pxt.override_int').scan().to_arrow()
        assert loaded.schema.field('c_int').type == pa.int32()
        assert sorted(r['c_int'] for r in loaded.to_pylist()) == [0, 1, 2]

        # Override that does not fit the data: string values cannot be cast to int64.
        t3 = pxt.create_table(p('test_iceberg_override_bad'), {'c_string': pxt.String | None})
        t3.insert([{'c_string': 'hello'}])
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match='schema_overrides'):
            pxt.io.export_iceberg(t3, catalog, 'pxt.override_bad', schema_overrides={'c_string': pa.int64()})

        # Override key that is not present in the source schema is rejected.
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='not present in the source'):
            pxt.io.export_iceberg(
                t3, catalog, 'pxt.override_extraneous', schema_overrides={'does_not_exist': pa.int64()}
            )

    def test_namespace_auto_create(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        """A non-existent namespace in the table identifier should be created automatically."""
        skip_test_if_not_installed('pyiceberg')
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_iceberg_ns'), {'c_int': pxt.Int | None})
        t.insert([{'c_int': 1}, {'c_int': 2}])

        catalog = TestIceberg._catalog(tmp_path)
        pxt.io.export_iceberg(t, catalog, 'fresh_ns.tbl')

        assert catalog.load_table('fresh_ns.tbl').scan().to_arrow().num_rows == 2
