import datetime
import pathlib
import uuid
from decimal import Decimal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import PIL.Image
import pytest

import pixeltable as pxt
import pixeltable.type_system as ts
from pixeltable.env import Env
from pixeltable.io import import_csv
from pixeltable.io.pandas import import_excel
from pixeltable.runtime import get_runtime
from pixeltable.utils.fault_injection import FaultLocation

from ..fault_injection import ExceptionFault
from ..utils import (
    DatabaseRoot,
    ensure_s3_pytest_resources_access,
    pxt_raises,
    rerun_on_network_error,
    skip_test_if_not_installed,
)

EXPECTED_SCHEMA = {
    'int_col': ts.IntType(nullable=True),
    'float_col': ts.FloatType(nullable=True),
    'float32_col': ts.FloatType(nullable=True),
    'bool_col': ts.BoolType(nullable=True),
    'str_col': ts.StringType(nullable=True),
    'dt_col': ts.TimestampType(nullable=True),
    'aware_dt_col': ts.TimestampType(nullable=True),
    'native_aware_dt_col': ts.TimestampType(nullable=True),
    'date_col': ts.DateType(nullable=True),
    'uuid_col': ts.UUIDType(nullable=True),
    'json_col_1': ts.JsonType(ts.JsonType.TypeSchema([ts.IntType(), ts.IntType()]), nullable=True),
    'json_col_2': ts.JsonType(
        ts.JsonType.TypeSchema({'a': ts.IntType(), 'b': ts.IntType()}, optional_keys=frozenset(('a', 'b'))),
        nullable=True,
    ),
    'array_col_1': ts.ArrayType(shape=(None, 2), dtype=np.dtype('int64'), nullable=True),
    'array_col_2': ts.ArrayType(shape=(None, None), dtype=np.dtype('int64'), nullable=True),
    'array_col_3': ts.ArrayType(shape=(None, None), dtype=np.dtype('float32'), nullable=True),
    'image_col': ts.ImageType(width=100, nullable=True),
}


class TestPandas:
    def make_src_data(self) -> dict[str, object]:
        aware_dates = [
            datetime.datetime(2024, 1, 1, 1, 1, 1, tzinfo=ZoneInfo('Europe/Moscow')),
            datetime.datetime(2024, 1, 1, 1, 1, 1, tzinfo=datetime.timezone.utc),
        ]
        src_data = {
            'int_col': [1, 2],
            'float_col': [1.0, 2.0],
            'float32_col': np.array([1.0, 2.0], dtype=np.float32),
            'bool_col': [True, False],
            'str_col': ['a', 'b'],
            'dt_col': [datetime.datetime(2024, 1, 1, 1, 1, 1), datetime.datetime(2024, 1, 2, 1, 1, 1)],
            'aware_dt_col': aware_dates,
            'native_aware_dt_col': pd.to_datetime(aware_dates, utc=True),
            'date_col': [datetime.date(2024, 1, 1), datetime.date(2024, 1, 2)],
            'uuid_col': [uuid.uuid4(), uuid.uuid4()],
            'json_col_1': [[1, 2], [3, 4]],
            'json_col_2': [{'a': 1}, {'b': 2}],
            'array_col_1': [np.ndarray((1, 2), dtype=np.int64), np.ndarray((3, 2), dtype=np.int64)],
            'array_col_2': [np.ndarray((1, 2), dtype=np.int64), np.ndarray((3, 4), dtype=np.int64)],
            'array_col_3': [np.ndarray((1, 2), dtype=np.float32), np.ndarray((3, 4), dtype=np.float32)],
            'image_col': [PIL.Image.new('RGB', (100, 100)), PIL.Image.new('L', (100, 200))],
        }
        return src_data

    def test_import_pandas_types(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        default_tz = Env.get().default_time_zone

        src_data = self.make_src_data()
        df = pd.DataFrame(src_data)
        df = pd.concat([df, df.iloc[[-1]], df.iloc[[-1]]], ignore_index=True)
        df.loc[2:, 'int_col'] = [3, 4]
        df.loc[2:, 'float_col'] = [np.nan, np.inf]
        df.loc[2:, 'float32_col'] = [np.nan, np.inf]
        df.loc[2, 'dt_col'] = pd.NaT
        df.loc[2, 'aware_dt_col'] = pd.NaT
        df.loc[2, 'native_aware_dt_col'] = pd.NaT
        original = df.copy(deep=True)

        t = pxt.io.import_pandas(p('test_types'), df)
        assert t._get_schema() == EXPECTED_SCHEMA
        res = t.select().order_by(t.int_col).collect()
        assert res['int_col'] == df.int_col.tolist()
        assert _assert_equals_with_nans(res['float_col'], df.float_col.tolist())
        assert _assert_equals_with_nans(res['float32_col'], df.float32_col.tolist())
        assert res['bool_col'] == df.bool_col.tolist()
        assert res['str_col'] == df.str_col.tolist()
        assert res['dt_col'] == [
            datetime.datetime(2024, 1, 1, 1, 1, 1).astimezone(default_tz),
            datetime.datetime(2024, 1, 2, 1, 1, 1).astimezone(default_tz),
            None,
            datetime.datetime(2024, 1, 2, 1, 1, 1).astimezone(default_tz),
        ]
        assert res['aware_dt_col'] == [
            datetime.datetime(2024, 1, 1, 1, 1, 1, tzinfo=ZoneInfo('Europe/Moscow')).astimezone(default_tz),
            datetime.datetime(2024, 1, 1, 1, 1, 1, tzinfo=datetime.timezone.utc),
            None,
            datetime.datetime(2024, 1, 1, 1, 1, 1, tzinfo=datetime.timezone.utc),
        ]
        assert res['native_aware_dt_col'] == res['aware_dt_col']
        assert res['date_col'] == df.date_col.tolist()
        assert res['uuid_col'] == df.uuid_col.tolist()
        assert res['json_col_1'] == df.json_col_1.tolist()
        assert res['json_col_2'] == df.json_col_2.tolist()
        assert t.count() == len(df)
        pd.testing.assert_frame_equal(df, original)

    def test_insert_pandas_types(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        src_data = self.make_src_data()
        df = pd.DataFrame(src_data)
        t = pxt.io.import_pandas(p('test_types'), df)
        assert t._get_schema() == EXPECTED_SCHEMA

        assert t.count() == len(df)
        t.insert(df)
        assert t.count() == 2 * len(df)

    def test_import_pandas_missing_values(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        df = pd.DataFrame(
            {
                'id': [0, 1, 2],
                'bool_obj': pd.Series([True, False, None], dtype=object),
                'bool_obj_numpy_nan': pd.Series([True, False, np.float32('nan')], dtype=object),
                'bool_obj_python_nan': pd.Series([True, False, float('nan')], dtype=object),
                'str_obj': pd.Series(['a', None, 'c'], dtype=object),
                'int_obj': pd.Series([1, None, 3], dtype=object),
                'float_obj': pd.Series([1.5, None, 3.0], dtype=object),
                'str_na': pd.Series(['a', pd.NA, 'c'], dtype='string'),
                'bool_ext': pd.Series([True, pd.NA, False], dtype='boolean'),
                'int_ext': pd.Series([1, pd.NA, 3], dtype='Int64'),
                'float_ext': pd.Series([1.5, pd.NA, 3.0], dtype='Float64'),
            }
        )
        t = pxt.io.import_pandas(p('test_missing'), df)
        md = t.get_metadata()['columns']
        assert md['bool_ext']['type_'] == 'Bool | None'
        assert md['int_ext']['type_'] == 'Int | None'
        assert md['float_ext']['type_'] == 'Float | None'

        res = t.order_by(t.id).collect()
        assert res['bool_obj'] == [True, False, None]
        assert res['bool_obj_numpy_nan'] == [True, False, None]
        assert res['bool_obj_python_nan'] == [True, False, None]
        assert res['str_obj'] == ['a', None, 'c']
        assert res['int_obj'] == [1, None, 3]
        assert res['float_obj'] == [1.5, None, 3.0]
        assert res['str_na'] == ['a', None, 'c']
        assert res['bool_ext'] == [True, None, False]
        assert res['int_ext'] == [1, None, 3]
        assert res['float_ext'] == [1.5, None, 3.0]

    def test_pandas_schema_overrides(self, db_root: DatabaseRoot) -> None:
        """Schema overrides convert timestamp columns to dates and UUID strings to UUIDs."""
        uid = uuid.uuid4()
        df = pd.DataFrame({'n': [1, 2], 'd': pd.to_datetime(['2024-01-01', None]), 'u': [str(uid), None]})
        original = df.copy(deep=True)
        t = pxt.create_table(
            db_root.make_catalog_path('overrides'), {'n': pxt.Int, 'd': pxt.Date | None, 'u': pxt.UUID | None}
        )
        t.insert(df, schema_overrides={'d': ts.DateType(nullable=True), 'u': ts.UUIDType(nullable=True)})
        result = t.order_by(t.n).collect()
        assert result['d'] == [datetime.date(2024, 1, 1), None]
        assert result['u'] == [uid, None]
        pd.testing.assert_frame_equal(df, original)

    def test_insert_pandas_empty_columns(self, db_root: DatabaseRoot) -> None:
        t = pxt.create_table(db_root.make_catalog_path('empty_columns'), {'n': pxt.Int | None})
        t.insert(pd.DataFrame(index=['a', 'b', 'c']))
        assert t.collect()['n'] == [None, None, None]

    @pytest.mark.db_roots('local', reason='fault injection instruments execution in this process')
    def test_insert_pandas_conversion_error(self, db_root: DatabaseRoot, fault_injection: None) -> None:
        """A late conversion error is raised before the insert plan executes."""
        df = pd.DataFrame({'n': ['1'] * 2500, 'f': ['1.5'] * 2500})
        df.loc[1500, 'f'] = 'bad float'
        t = pxt.create_table(db_root.make_catalog_path('invalid'), {'n': pxt.Int, 'f': pxt.Float})
        fault = ExceptionFault(RuntimeError('Insert plan ran before source validation'))
        fault_manager = get_runtime().fault_manager
        fault_manager.inject_fault(FaultLocation.EXEC_ROW_DATA_BEFORE_READ, fault)
        with pytest.raises(ValueError, match="could not convert string to float: 'bad float'"):
            t.insert(df, schema_overrides={'n': ts.IntType(), 'f': ts.FloatType()})
        fault.assert_count(0)
        fault_manager.remove_fault(FaultLocation.EXEC_ROW_DATA_BEFORE_READ)
        assert t.count() == 0

    @pytest.mark.db_roots(
        'local', 'proxy', reason='Fails due to UTC datetimes returned by cloud-hosted tables [PXT-1321]'
    )
    def test_import_pandas_csv(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path

        t1 = import_csv(p('online_foods'), 'tests/data/datasets/onlinefoods.csv')
        assert t1.count() == 388
        assert t1._get_schema() == {
            'age': ts.IntType(nullable=True),
            'gender': ts.StringType(nullable=True),
            'marital_status': ts.StringType(nullable=True),
            'occupation': ts.StringType(nullable=True),
            'monthly_income': ts.StringType(nullable=True),
            'educational_qualifications': ts.StringType(nullable=True),
            'family_size': ts.IntType(nullable=True),
            'latitude': ts.FloatType(nullable=True),
            'longitude': ts.FloatType(nullable=True),
            'pin_code': ts.IntType(nullable=True),
            'output': ts.StringType(nullable=True),
            'feedback': ts.StringType(nullable=True),
            'unnamed__12': ts.StringType(nullable=True),
        }
        assert t1.where((t1.Gender == 'Male') & (t1.Occupation == 'Self Employeed')).count() == 38  # [sic]

        t1a = pxt.create_table(p('online_foods_a'), source='tests/data/datasets/onlinefoods.csv')
        assert t1a.count() == 388

        assert (
            t1.order_by(t1.latitude, t1.longitude, t1.Pin_code).collect()
            == t1a.order_by(t1a.latitude, t1a.longitude, t1a.Pin_code).collect()
        )
        t1a.insert('tests/data/datasets/onlinefoods.csv')
        assert t1a.count() == 2 * 388

        t2 = import_csv(p('ibm'), 'tests/data/datasets/classeurIBM.csv', primary_key='Date')
        assert t2.count() == 4263
        assert t2._get_schema() == {
            'date': ts.StringType(nullable=False),  # Primary key is non-nullable
            'open': ts.FloatType(nullable=True),
            'high': ts.FloatType(nullable=True),
            'low': ts.FloatType(nullable=True),
            'close': ts.FloatType(nullable=True),
            'volume': ts.IntType(nullable=True),
            'adj_close': ts.FloatType(nullable=True),
        }

        t3 = import_csv(p('edge_cases'), 'tests/data/datasets/edge-cases.csv', parse_dates=['ts', 'ts_n'])
        assert t3.count() == 4
        assert t3._get_schema() == {
            'c__int': ts.IntType(nullable=True),
            'float': ts.FloatType(nullable=True),
            'float_n': ts.FloatType(nullable=True),
            'bool': ts.BoolType(nullable=True),
            'string': ts.StringType(nullable=True),
            'string_n': ts.StringType(nullable=True),
            'ts': ts.TimestampType(nullable=True),
            'ts_n': ts.TimestampType(nullable=True),
        }
        result_set = t3.order_by(t3.c__int).collect()
        assert result_set['c__int'] == [2, 3, 5, 22]
        assert result_set['float'] == [1.7, 3.0, 6.2, -1.0]
        _assert_equals_with_nans(result_set['float_n'], [1.0, 5.0, float('nan'), 1.0])
        assert result_set['bool'] == [True, False, True, True]
        assert result_set['string'] == ['fish', 'cake', 'salad', 'egg']
        assert result_set['string_n'] == ['fish', 'cake', None, 'egg']
        # Timestamps coming out of the DB will always be aware; we need to compare them to aware datetimes
        assert result_set['ts'] == [datetime.datetime(2024, 5, n).astimezone(None) for n in range(3, 7)]
        assert result_set['ts_n'] == [
            datetime.datetime(2024, 5, 3).astimezone(None),
            None,
            None,
            datetime.datetime(2024, 5, 6).astimezone(None),
        ]

    @pytest.mark.parametrize(
        'source',
        [
            'https://raw.githubusercontent.com/pixeltable/pixeltable/main/tests/data/datasets/onlinefoods.csv',
            's3://pxt-test/pytest-resources/onlinefoods.csv',
        ],
    )
    @rerun_on_network_error()
    def test_import_csv_from_remote(self, db_root: DatabaseRoot, source: str) -> None:
        p = db_root.make_catalog_path
        if source.startswith('s3://'):
            ensure_s3_pytest_resources_access()
        tab = pxt.create_table(p('from_remote_csv'), source=source)
        assert tab.count() == 388
        assert 'age' in tab.columns()  # source column names are folded, like any other identifier
        assert 'output' in tab.columns()
        assert tab.where((tab.Gender == 'Female') & (tab.Marital_Status == 'Married')).count() == 49

    def test_insert_pandas_csv(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path

        t1 = import_csv(p('online_foods'), 'tests/data/datasets/onlinefoods.csv')
        assert t1.count() == 388
        t1.insert('tests/data/datasets/onlinefoods.csv')
        assert t1.count() == 2 * 388

        t2 = import_csv(p('ibm'), 'tests/data/datasets/classeurIBM.csv', primary_key='Date')
        assert t2.count() == 4263
        with pxt_raises(pxt.ErrorCode.CONSTRAINT_VIOLATION, match='Duplicate primary key'):
            t2.insert('tests/data/datasets/classeurIBM.csv')
        assert t2.count() == 4263

        t3 = import_csv(p('edge_cases'), 'tests/data/datasets/edge-cases.csv', parse_dates=['ts', 'ts_n'])
        assert t3.count() == 4
        t3.insert('tests/data/datasets/edge-cases.csv')
        assert t3.count() == 2 * 4

    @rerun_on_network_error()
    def test_pandas_images(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path

        # Test overriding string type to images
        t4 = import_csv(p('images'), 'tests/data/datasets/images.csv', schema_overrides={'image': pxt.Image | None})
        assert t4.count() == 4
        assert t4._get_schema() == {'name': ts.StringType(nullable=True), 'image': ts.ImageType(nullable=True)}
        result_set = t4.order_by(t4.name).select(t4.image.width).collect()
        assert result_set['width'] == [1024, None, 1024, 962]

    @pytest.mark.parametrize(
        'source',
        [
            'https://raw.githubusercontent.com/pixeltable/pixeltable/main/tests/data/datasets/Financial%20Sample.xlsx',
            's3://pxt-test/pytest-resources/Financial Sample.xlsx',
        ],
    )
    @rerun_on_network_error()
    @pytest.mark.db_roots(
        'local', 'proxy', reason='Fails due to UTC datetimes returned by cloud-hosted tables [PXT-1321]'
    )
    def test_import_excel_from_remote(self, db_root: DatabaseRoot, source: str) -> None:
        p = db_root.make_catalog_path
        skip_test_if_not_installed('openpyxl')
        if source.startswith('s3://'):
            ensure_s3_pytest_resources_access()
        tab = pxt.create_table(p('from_remote_excel'), source=source, source_format='excel')
        assert tab.count() == 700
        assert tab._get_schema()['date'] == ts.TimestampType(nullable=True)
        entry = tab.limit(1).collect()[0]
        assert entry['date'] == datetime.datetime(2014, 1, 1, 0, 0).astimezone(None)

    @pytest.mark.db_roots(
        'local', 'proxy', reason='Fails due to UTC datetimes returned by cloud-hosted tables [PXT-1321]'
    )
    def test_import_pandas_excel(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        skip_test_if_not_installed('openpyxl')

        t4 = import_excel(p('fin_sample'), 'tests/data/datasets/Financial Sample.xlsx')
        assert t4.count() == 700
        assert t4._get_schema()['date'] == ts.TimestampType(nullable=True)
        entry = t4.limit(1).collect()[0]
        assert entry['date'] == datetime.datetime(2014, 1, 1, 0, 0).astimezone(None)

        t5 = import_excel(p('sale_data'), pathlib.Path('tests/data/datasets/SaleData.xlsx'))
        assert t5.count() == 45
        assert t5._get_schema()['orderdate'] == ts.TimestampType(nullable=True)
        # Ensure valid mapping of 'NaT' -> None
        assert t5.where(t5.Units == 278).collect()[0]['orderdate'] is None

        t6 = import_excel(p('questions'), 'docs/resources/rag-demo/Q-A-Rag.xlsx')
        assert t6.count() == 8
        # Ensure that StringType is used when the column contains mixed types
        assert t6._get_schema()['correct_answer'] == ts.StringType(nullable=True)

    def test_insert_pandas_excel(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        skip_test_if_not_installed('openpyxl')

        t4 = import_excel(p('fin_sample'), 'tests/data/datasets/Financial Sample.xlsx')
        assert t4.count() == 700
        t4.insert('tests/data/datasets/Financial Sample.xlsx')
        assert t4.count() == 2 * 700

        t5 = import_excel(p('sale_data'), 'tests/data/datasets/SaleData.xlsx')
        assert t5.count() == 45
        t5.insert('tests/data/datasets/SaleData.xlsx')
        assert t5.count() == 2 * 45

        t6 = import_excel(p('questions'), 'docs/resources/rag-demo/Q-A-Rag.xlsx')
        assert t6.count() == 8
        t6.insert('docs/resources/rag-demo/Q-A-Rag.xlsx')
        assert t6.count() == 2 * 8

    def test_pandas_errors(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            _ = import_csv(
                p('online_foods'),
                'tests/data/datasets/onlinefoods.csv',
                schema_overrides={'Non-Column': pxt.String | None},
            )
        assert 'Some column(s) specified in `schema_overrides` are not present' in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.COLUMN_NOT_FOUND) as exc_info:
            _ = import_csv(p('edge_cases'), 'tests/data/datasets/edge-cases.csv', primary_key=['!!int', 'Non-Column'])
        assert 'Primary key column(s) are not found in the source:' in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            _ = import_csv(
                # String with null values
                p('edge_cases'),
                'tests/data/datasets/edge-cases.csv',
                primary_key='string#n',
            )
        assert 'Primary key column `string#n` cannot contain null values.' in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            _ = import_csv(
                # Timestamp with null values
                p('edge_cases'),
                'tests/data/datasets/edge-cases.csv',
                primary_key='ts_n',
            )
        assert 'Primary key column `ts_n` cannot contain null values.' in str(exc_info.value)

    @pytest.mark.parametrize(
        'fractional, integral',
        [(1.9, [1.0, 2.0]), (Decimal('-1.9'), [Decimal('1.0'), Decimal('2.0')])],
        ids=['float', 'decimal'],
    )
    def test_import_pandas_lossy_to_int(
        self, db_root: DatabaseRoot, fractional: float | Decimal, integral: list[float] | list[Decimal]
    ) -> None:
        p = db_root.make_catalog_path

        df = pd.DataFrame({'pk': [fractional]})
        with pxt_raises(pxt.ErrorCode.INVALID_TYPE) as exc_info:
            _ = pxt.io.import_pandas(p('lossy'), df, schema_overrides={'pk': ts.IntType()}, primary_key='pk')
        assert 'cannot be converted to int without loss' in str(exc_info.value)

        df = pd.DataFrame({'pk': integral})
        t = pxt.io.import_pandas(p('lossless'), df, schema_overrides={'pk': ts.IntType()}, primary_key='pk')
        assert sorted(r['pk'] for r in t.collect()) == [1, 2]

    def test_import_pandas_decimal_nan_is_null(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        df = pd.DataFrame({'pk': [1], 'n': [Decimal('NaN')]})
        t = pxt.io.import_pandas(
            p('nan'), df, schema_overrides={'pk': ts.IntType(), 'n': ts.IntType(nullable=True)}, primary_key='pk'
        )
        assert t.collect()[0]['n'] is None

    @pytest.mark.parametrize('value', [Decimal('NaN'), float('nan')], ids=['decimal-nan', 'float-nan'])
    def test_non_nullable_int_rejects_nan(self, db_root: DatabaseRoot, value: Decimal | float) -> None:
        """A NaN in a non-nullable Int is missing and is rejected, and no row is stored."""
        p = db_root.make_catalog_path
        df = pd.DataFrame({'pk': [1], 'n': [value]})
        path = p('nan')
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='expected non-None', guide='tables'):
            _ = pxt.io.import_pandas(
                path, df, schema_overrides={'pk': ts.IntType(), 'n': ts.IntType()}, primary_key='pk'
            )
        assert pxt.get_table(path).count() == 0

        inserted = pxt.create_table(p('ins'), {'pk': pxt.Int, 'n': pxt.Int}, primary_key='pk')
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='expected non-None', guide='tables'):
            inserted.insert(df, schema_overrides={'pk': ts.IntType(), 'n': ts.IntType()})
        assert inserted.count() == 0

        pk = pxt.create_table(p('pk'), {'pk': pxt.Int}, primary_key='pk')
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='expected non-None', guide='tables'):
            pk.insert(pd.DataFrame({'pk': [value]}), schema_overrides={'pk': ts.IntType()})
        assert pk.count() == 0

    def test_insert_decimal_nan_into_non_nullable_int(self, db_root: DatabaseRoot) -> None:
        """insert() rejects a Decimal NaN in a non-nullable Int even without schema_overrides."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('ins'), {'pk': pxt.Int, 'n': pxt.Int}, primary_key='pk')
        df = pd.DataFrame({'pk': [1, 2], 'n': [Decimal('1'), Decimal('NaN')]})
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='expected non-None', guide='tables'):
            t.insert(df)
        assert t.count() == 0

    @pytest.mark.parametrize('value', [Decimal('Infinity'), Decimal('-Infinity')], ids=['infinity', 'neg-infinity'])
    def test_import_pandas_infinite_decimal_to_int(self, db_root: DatabaseRoot, value: Decimal) -> None:
        p = db_root.make_catalog_path
        df = pd.DataFrame({'pk': [value]})
        with pxt_raises(pxt.ErrorCode.INVALID_TYPE, match='cannot be converted to int without loss'):
            _ = pxt.io.import_pandas(p('inf'), df, schema_overrides={'pk': ts.IntType()}, primary_key='pk')


def _assert_equals_with_nans(a: list[float], b: list[float]) -> bool:
    assert len(a) == len(b)
    for x, y in zip(a, b):
        # Need special handling since x != y is True if x and y are both nan
        if np.isnan(x):
            assert np.isnan(y)
        else:
            assert x == y
    return True
