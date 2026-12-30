# mypy: disable-error-code="misc"
# ruff: noqa: RUF031

import base64
import datetime
import decimal
import gc
import json
import logging
import math
import operator
import os
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, NamedTuple

import numpy as np
import pandas as pd
import PIL.Image
import pytest

import pixeltable as pxt
import pixeltable.type_system as ts
import pixeltable.utils.image as image_utils
from pixeltable import catalog, exceptions as excs, exprs, functions as pxtf
from pixeltable.exprs import ColumnRef, Expr, Literal
from pixeltable.functions.globals import cast
from pixeltable.functions.video import legacy_frame_iterator

from .conftest import SampleFileServer
from .utils import (
    DatabaseRoot,
    ReloadTester,
    assert_columns_eq,
    create_all_datatypes_tbl,
    create_scalars_tbl,
    get_image_files,
    pxt_raises,
    reload_catalog,
    skip_test_if_not_installed,
    validate_update_status,
)


class TestExprs:
    @staticmethod
    @pxt.udf
    def div_0_error(a: int, b: int) -> float:
        return a / b

    @staticmethod
    @pxt.udf
    def required_params_fn(a: float, b: float) -> float:
        return a + b

    @staticmethod
    @pxt.udf
    def mixed_params_fn(a: float, b: float | None) -> float:
        if b is None:
            return a
        return a + b

    @staticmethod
    @pxt.udf
    def optional_params_fn(a: float | None, b: float | None) -> float | None:
        if a is None:
            return b
        if b is None:
            return a
        return a + b

    # error in agg.init()
    @pxt.uda
    class init_exc(pxt.Aggregator):
        def __init__(self) -> None:
            self.sum = 1 / 0

        def update(self, val: int) -> None:
            pass

        def value(self) -> int:
            return 1

    # error in agg.update()
    @pxt.uda
    class update_exc(pxt.Aggregator):
        def __init__(self) -> None:
            self.sum = 0

        def update(self, val: int) -> None:
            self.sum += 1 // val

        def value(self) -> int:
            return 1

    # error in agg.value()
    @pxt.uda
    class value_exc(pxt.Aggregator):
        def __init__(self) -> None:
            self.sum = 0

        def update(self, val: int) -> None:
            self.sum += val

        def value(self) -> float:
            return 1 / self.sum

    @classmethod
    def is_str(cls, object: Any) -> bool:
        return isinstance(object, str) or (isinstance(object, Expr) and object.col_type.is_string_type())

    @classmethod
    def is_int(cls, object: Any) -> bool:
        return isinstance(object, int) or (isinstance(object, Expr) and object.col_type.is_int_type())

    def test_basic(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        assert t['c1'].equals(t.c1)
        assert t['c7']['*'].f5.equals(t.c7['*'].f5)

        assert isinstance(t.c1 == None, Expr)
        assert isinstance(t.c1 < 'a', Expr)
        assert isinstance(t.c1 <= 'a', Expr)
        assert isinstance(t.c1 == 'a', Expr)
        assert isinstance(t.c1 != 'a', Expr)
        assert isinstance(t.c1 > 'a', Expr)
        assert isinstance(t.c1 >= 'a', Expr)
        assert isinstance((t.c1 == 'a') & (t.c2 < 5), Expr)
        assert isinstance((t.c1 == 'a') | (t.c2 < 5), Expr)
        assert isinstance(~(t.c1 == 'a'), Expr)
        with pytest.raises(AttributeError) as excinfo:
            _ = t.does_not_exist
        assert 'unknown' in str(excinfo.value).lower()

    def test_compound_predicates(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        # compound predicates that can be fully evaluated in SQL: verify they run and filter correctly
        and2 = t.where((t.c1 == 'test string') & (t.c2 > 50)).collect()
        assert all(r['c1'] == 'test string' and r['c2'] > 50 for r in and2)
        and3 = t.where((t.c1 == 'test string') & (t.c2 > 50) & (t.c3 < 1.0)).collect()
        assert all(r['c1'] == 'test string' and r['c2'] > 50 and r['c3'] < 1.0 for r in and3)
        or2 = t.where((t.c1 == 'test string') | (t.c2 > 50)).collect()
        assert all(r['c1'] == 'test string' or r['c2'] > 50 for r in or2)
        neg = t.where(~(t.c1 == 'test string')).collect()
        assert all(r['c1'] != 'test string' for r in neg)

        with pytest.raises(TypeError) as exc_info:
            _ = t.where((t.c1 == 'test string') or (t.c6.f1 > 50)).collect()
        assert 'cannot be used in conjunction with python boolean operators' in str(exc_info.value).lower()

        # # compound predicates with Python functions
        # @pt.udf(return_type=BoolType(), param_types=[StringType()])
        # def udf(_: str) -> bool:
        #     return True
        # @pt.udf(return_type=BoolType(), param_types=[IntType()])
        # def udf2(_: int) -> bool:
        #     return True

        # TODO: find a way to test this
        # # & can be split
        # p = (t.c1 == 'test string') & udf(t.c1)
        # assert p.sql_expr() is None
        # sql_pred, other_pred = p.extract_sql_predicate()
        # assert isinstance(sql_pred, sql.sql.expression.BinaryExpression)
        # assert isinstance(other_pred, FunctionCall)
        #
        # p = (t.c1 == 'test string') & udf(t.c1) & (t.c2 > 50)
        # assert p.sql_expr() is None
        # sql_pred, other_pred = p.extract_sql_predicate()
        # assert len(sql_pred.clauses) == 2
        # assert isinstance(other_pred, FunctionCall)
        #
        # p = (t.c1 == 'test string') & udf(t.c1) & (t.c2 > 50) & udf2(t.c2)
        # assert p.sql_expr() is None
        # sql_pred, other_pred = p.extract_sql_predicate()
        # assert len(sql_pred.clauses) == 2
        # assert isinstance(other_pred, CompoundPredicate)
        #
        # # | cannot be split
        # p = (t.c1 == 'test string') | udf(t.c1)
        # assert p.sql_expr() is None
        # sql_pred, other_pred = p.extract_sql_predicate()
        # assert sql_pred is None
        # assert isinstance(other_pred, CompoundPredicate)

    def test_filters(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        _ = t.where(t.c1 == 'test string').show()
        print(_)
        _ = t.where(t.c2 > 50).show()
        print(_)
        _ = t.where(t.c1n == None).show()
        print(_)
        _ = t.where(t.c1n != None).collect()
        print(_)

    def test_bool_literal_operators(self, test_tbl: pxt.Table) -> None:
        # Regression test for PXT-1659: a bool literal on either side of & / | wraps into an expr instead of
        # raising TypeError.
        t = test_tbl
        for e in (t.c4 & True, True & t.c4, t.c4 | False, False | t.c4, (t.c2 > 0) & True, True & (t.c2 > 0)):
            assert e.col_type.is_bool_type(), e

        rows = t.select(t.c2, a=t.c4 & True, b=True & t.c4, c=t.c4 | False, d=False | t.c4).order_by(t.c2).collect()
        assert all(r['a'] == r['b'] == r['c'] == r['d'] == (r['c2'] % 2 == 1) for r in rows)

        with pxt_raises(
            pxt.ErrorCode.TYPE_MISMATCH, match='c4: & requires Bool operands, but the other operand has type `Int`'
        ):
            _ = t.c4 & 5
        with pxt_raises(
            pxt.ErrorCode.TYPE_MISMATCH, match=r'c4: \| requires Bool operands, but the other operand has type `String`'
        ):
            _ = t.c4 | 'x'
        with pxt_raises(
            pxt.ErrorCode.TYPE_MISMATCH, match='c4: & requires Bool operands, but the other operand has type `Int`'
        ):
            _ = t.c4 & t.c2

        # a non-bool column must fail at construction too, in both operand orders (t.c2 is Int)
        not_bool = 'requires Bool operands, but this expression has type `Int`'
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match=f'c2: & {not_bool}'):
            _ = t.c2 & True
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match=f'c2: & {not_bool}'):
            _ = True & t.c2
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match=rf'c2: \| {not_bool}'):
            _ = t.c2 | False
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match=rf'c2: \| {not_bool}'):
            _ = False | t.c2
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match=f'c2: & {not_bool}'):
            _ = t.c2 & t.c4

    def test_exception_handling(self, test_tbl: pxt.Table) -> None:
        t = test_tbl

        # TODO(aaron-siegel): I had to comment this out. We can't let division by zero errors
        #     be handled in SQL; this will fail if we have a query whose where clause is a Python
        #     UDF that excludes the rows triggering the error. We'll need to substitute a different
        #     example, or perhaps ensure we avoid SQL errors in the first place.
        # error in expr that's handled in SQL
        # with pytest.raises(pxt.Error):
        #     _ = t[(t.c2 + 1) / t.c2].show()

        # error in expr that's handled in Python
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION):
            _ = t.select((t.c6.f2 + 1) / (t.c2 - 10)).show()

        # the same, but with an inline function
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION):
            _ = t.select(self.div_0_error(t.c2 + 1, t.c2)).show()

        # error in agg.init()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            _ = t.select(self.init_exc(t.c2)).show()
        assert 'division by zero' in str(exc_info.value)

        # error in agg.update()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION):
            _ = t.select(self.update_exc(t.c2 - 10)).show()

        # error in agg.value()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION):
            _ = t.where(t.c2 <= 2).select(self.value_exc(t.c2 - 1)).show()

    @staticmethod
    @pxt.udf
    def raise_sync(x: int) -> int:
        raise ValueError(f'sync {x}')

    @staticmethod
    @pxt.udf
    async def raise_async(x: int) -> int:
        raise ValueError(f'async {x}')

    @staticmethod
    @pxt.udf(resource_pool='rate-limits:test')
    async def raise_rate_limited(x: int) -> int:
        raise ValueError(f'rate-limited {x}')

    @pytest.mark.db_roots('local', reason='inspects in-process DataRows')
    @pytest.mark.parametrize('udf_name', ['raise_sync', 'raise_async', 'raise_rate_limited'])
    def test_errored_rows_released(self, uses_db: None, udf_name: str) -> None:
        """A row whose evaluation raised is garbage-collected after the insert.

        The recorded exception's traceback references the row through the frame that caught it, so the row is part
        of a reference cycle.
        """

        def num_errored_rows() -> int:
            # pytest's log capture handlers keep the record of each _logger.exception() call in the rate-limits
            # scheduler, and through its traceback the rows
            for logger in (logging.getLogger(), logging.getLogger('pixeltable')):
                for handler in logger.handlers:
                    records = getattr(handler, 'records', None)
                    if isinstance(records, list):
                        records.clear()
            gc.collect()
            return sum(1 for obj in gc.get_objects() if isinstance(obj, exprs.DataRow) and obj.has_exc())

        baseline = num_errored_rows()
        t = pxt.create_table('errored_rows', {'x': pxt.Int})
        t.add_computed_column(y=getattr(self, udf_name)(t.x))
        status = t.insert([{'x': i} for i in range(10)], on_error='ignore')
        assert status.num_excs == 10
        assert num_errored_rows() == baseline

    def test_props(self, test_tbl: pxt.Table, img_tbl: pxt.Table, db_root: DatabaseRoot) -> None:
        t = test_tbl
        # errortype/-msg for computed column
        res = t.select(error=t.c8.errortype).collect()
        assert res.to_pandas()['error'].isna().all()
        res = t.select(error=t.c8.errormsg).collect()
        assert res.to_pandas()['error'].isna().all()

        img_t = img_tbl
        # fileurl
        res = img_t.select(img_t.img.fileurl).collect().to_pandas()
        stored_urls = set(res.iloc[:, 0])
        assert len(stored_urls) == len(res)
        match db_root.id:
            case 'local':
                all_urls = {Path(path).as_uri() for path in get_image_files()}
                assert stored_urls <= all_urls
            case 'proxy':
                # over the proxy each fileurl is a fetchable daemon media URL, not the local source file
                assert all(u.startswith(('http://', 'https://')) and '/media/' in u for u in stored_urls), stored_urls
            case 'cloud':
                assert all(u.startswith('pxt://') and '/buckets/home/' in u for u in stored_urls), stored_urls

        # localpath
        res = img_t.select(img_t.img.localpath).collect().to_pandas()
        stored_paths = set(res.iloc[:, 0])
        assert len(stored_paths) == len(res)
        if db_root.id == 'local':
            all_paths = set(get_image_files())
            assert stored_paths <= all_paths
        else:
            # over the proxy each localpath is a fetched local copy, openable but not the original source file
            assert all(os.path.exists(p) for p in stored_paths), stored_paths

        # errortype/-msg for image column
        res = img_t.select(error=img_t.img.errortype).collect().to_pandas()
        assert res['error'].isna().all()
        res = img_t.select(error=img_t.img.errormsg).collect().to_pandas()
        assert res['error'].isna().all()

        for c in [t.c1, t.c1n, t.c2, t.c3, t.c4, t.c5, t.c6, t.c7]:
            # errortype/errormsg only applies to stored computed and media columns
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as excinfo:
                _ = t.select(c.errortype).show()
            assert 'only valid for' in str(excinfo.value), c.name
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as excinfo:
                _ = t.select(c.errormsg).show()
            assert 'only valid for' in str(excinfo.value)

            # fileurl/localpath only applies to media columns
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as excinfo:
                _ = t.select(t.c1.fileurl).show()
            assert 'only valid for' in str(excinfo.value)
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as excinfo:
                _ = t.select(t.c1.localpath).show()
            assert 'only valid for' in str(excinfo.value)

        # fileurl/localpath doesn't apply to unstored computed img columns
        img_t.add_computed_column(c9=img_t.img.rotate(30), stored=False)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as excinfo:
            _ = img_t.select(img_t.c9.localpath).show()
        assert 'computed unstored' in str(excinfo.value)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as excinfo:
            _ = img_t.select(img_t.c9.errormsg).show()
        assert 'only valid for' in str(excinfo.value)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as excinfo:
            _ = img_t.select(img_t.c9.errortype).show()
        assert 'only valid for' in str(excinfo.value)

    def test_null_args(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        # create table with two columns
        schema: dict[str, Any] = {'c1': pxt.Float | None, 'c2': pxt.Float | None}
        t = pxt.create_table(p('test'), schema)

        t.add_computed_column(c3=self.required_params_fn(t.c1, t.c2))
        t.add_computed_column(c4=self.mixed_params_fn(t.c1, t.c2))
        t.add_computed_column(c5=self.optional_params_fn(t.c1, t.c2))

        # data that tests all combinations of nulls
        data: list[dict[str, Any]] = [
            {'c1': 1.0, 'c2': 1.0},
            {'c1': 1.0, 'c2': None},
            {'c1': None, 'c2': 1.0},
            {'c1': None, 'c2': None},
        ]
        validate_update_status(t.insert(data), expected_rows=4)
        # Intentionally ordering by columns that have Nones
        result = t.order_by(t.c1, t.c2).collect()
        assert result['c3'] == [2.0, None, None, None]
        assert result['c4'] == [2.0, 1.0, None, None]
        assert result['c5'] == [2.0, 1.0, 1.0, None]

    def test_arithmetic_exprs(self, test_tbl: pxt.Table) -> None:
        t = test_tbl

        # Add nullable int and float columns
        t.add_column(c2n=pxt.Int | None)
        t.add_column(c3n=pxt.Float | None)
        t.where(t.c2 % 7 != 0).update({'c2n': t.c2, 'c3n': t.c3})

        _ = t.select(t.c2, t.c6.f3, t.c2 + t.c6.f3, (t.c2 + t.c6.f3) / (t.c6.f3 + 1)).collect()
        _ = t.select(t.c2 + t.c2).collect()
        for op1, op2 in [(t.c2, t.c2), (t.c3, t.c3), (t.c2, t.c2n), (t.c2n, t.c2)]:
            _ = t.select(op1 + op2).collect()
            _ = t.select(op1 - op2).collect()
            _ = t.select(op1 * op2).collect()
            _ = t.where(op2 > 0).select(op1 / op2).collect()
            _ = t.where(op2 > 0).select(op1 % op2).collect()
            _ = t.where(op2 > 0).select(op1 // op2).collect()

        # non-numeric types
        for op1, op2 in [
            (t.c1, t.c2),  # string, int
            (t.c1, 1),  # string, int
            (t.c2, t.c1),  # int, string
            (t.c2, 'a'),  # int, string
            (t.c1, t.c3),  # string, float
            (t.c1, 1.0),  # string, float
            (t.c3, t.c1),  # float, string
            (t.c3, 'a'),  # float, string
        ]:
            with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH):
                _ = t.select(op1 + op2).collect()
            with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH):
                _ = t.select(op1 - op2).collect()
            if (self.is_str(op1) and self.is_int(op2)) or (self.is_int(op1) and self.is_str(op2)):
                _ = t.select(op1 * op2).collect()
            else:
                with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH):
                    _ = t.select(op1 * op2).collect()
            with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH):
                _ = t.select(op1 / op2).collect()
            with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH):
                _ = t.select(op1 % op2).collect()
            with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH):
                _ = t.select(op1 // op2).collect()

        # TODO: test division; requires predicate
        for op1, op2 in [(t.c6.f2, t.c6.f2), (t.c6.f3, t.c6.f3)]:
            _ = t.select(op1 + op2).collect()
            _ = t.select(op1 - op2).collect()
            _ = t.select(op1 * op2).collect()
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION):
                _ = t.select(op1 / op2).collect()

        for op1, op2 in [
            (t.c6.f1, t.c6.f2),
            (t.c6.f1, t.c6.f3),
            (t.c6.f1, 1),
            (t.c6.f1, 1.0),
            (t.c6.f2, t.c6.f1),
            (t.c6.f3, t.c6.f1),
            (t.c6.f2, 'a'),
            (t.c6.f3, 'a'),
        ]:
            with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH):
                _ = t.select(op1 + op2).collect()
            with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH):
                _ = t.select(op1 - op2).collect()
            with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH):
                _ = t.select(op1 * op2).collect()

        # Test literal exprs
        results = (
            t.where(t.c2 == 7)
            .select(
                -t.c2,
                t.c2 + 2,
                t.c2 - 2,
                t.c2 * 2,
                t.c2 / 2,
                t.c2 % 2,
                t.c2 // 2,
                2 + t.c2,
                2 - t.c2,
                2 * t.c2,
                2 / t.c2,
                2 % t.c2,
                2 // t.c2,
            )
            .collect()
        )
        assert list(results[0].values()) == [-7, 9, 5, 14, 3.5, 1, 3, 9, -5, 14, 0.2857142857142857, 2, 0]

        # Test that arithmetic operations give the right answers. We do this two ways:
        # (i) with primitive operators only, to ensure that the arithmetic operations are done in SQL when possible;
        # (ii) with a Python function call interposed, to ensure that the arithmetic operations are always done in
        #     Python;
        # (iii) and (iv), as (i) and (ii) but with JsonType expressions.
        primitive_ops = (t.c2, t.c3)
        forced_python_ops = (t.c2.apply(math.floor, col_type=pxt.Int), t.c3.apply(math.floor, col_type=pxt.Float))
        json_primitive_ops = (t.c6.f2, t.c6.f3)
        json_forced_python_ops = (
            t.c6.f2.apply(math.floor, col_type=pxt.Int),
            t.c6.f3.apply(math.floor, col_type=pxt.Float),
        )
        for int_operand, float_operand in (
            primitive_ops,
            forced_python_ops,
            json_primitive_ops,
            json_forced_python_ops,
        ):
            results = (
                t.where(t.c2 == 7)
                .select(
                    add_int=int_operand + (t.c2 - 4),
                    sub_int=int_operand - (t.c2 - 4),
                    mul_int=int_operand * (t.c2 - 4),
                    truediv_int=int_operand / (t.c2 - 4),
                    mod_int=int_operand % (t.c2 - 4),
                    neg_floordiv_int=(int_operand * -1) // (t.c2 - 4),
                    add_float=float_operand + (t.c3 - 4.0),
                    sub_float=float_operand - (t.c3 - 4.0),
                    mul_float=float_operand * (t.c3 - 4.0),
                    truediv_float=float_operand / (t.c3 - 4.0),
                    mod_float=float_operand % (t.c3 - 4.0),
                    floordiv_float=float_operand // (t.c3 - 4.0),
                    neg_floordiv_float=(float_operand * -1) // (t.c3 - 4.0),
                    add_int_to_nullable=int_operand + (t.c2n - 4),
                    add_float_to_nullable=float_operand + (t.c3n - 4.0),
                )
                .collect()
            )
            assert list(results[0].values()) == [
                10,
                4,
                21,
                2.3333333333333335,
                1,
                -3,
                10.0,
                4.0,
                21.0,
                2.3333333333333335,
                1.0,
                2.0,
                -3.0,
                None,
                None,
            ], f'Failed with operands: {int_operand}, {float_operand}'

        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH) as exc_info:
            t.select(t.c6 + t.c2.apply(math.floor, col_type=pxt.Int)).collect()
        assert '+ requires numeric types, but left operand has type `dict`' in str(exc_info.value)

    def test_unsupported_operand(self, test_tbl: pxt.Table) -> None:
        """An operand that is neither an expression nor a literal raises TYPE_MISMATCH."""
        t = test_tbl
        td = datetime.timedelta(hours=1)
        cases: list[tuple[Callable[[], Expr], str]] = [
            (lambda: t.c2 + object(), r'c2: the other operand of \+ needs to be .* `object`'),
            (lambda: object() - t.c2, r'c2: the other operand of - needs to be .* `object`'),
            (lambda: t.c3 < object(), r'c3: the other operand of < needs to be .* `object`'),
            (lambda: t.c1 + object(), r'c1: the other operand of \+ needs to be .* `object`'),
            (lambda: object() + t.c1, r'c1: the other operand of \+ needs to be .* `object`'),
            (
                lambda: t.c5 * td,
                r'c5: \* is not defined for a timedelta; a timedelta can only be added to or subtracted',
            ),
            (
                lambda: t.c5 > td,
                r'c5: > is not defined for a timedelta; a timedelta can only be added to or subtracted',
            ),
            (lambda: t.c3 < td, r'c3: < is not defined for a timedelta; `timedelta.total_seconds\(\)`'),
            (lambda: td / t.c3, r'c3: / is not defined for a timedelta; `timedelta.total_seconds\(\)`'),
            (lambda: t.c4 & object(), r'c4: the other operand of & needs to be .* `object`'),
            (lambda: object() & t.c4, r'c4: the other operand of & needs to be .* `object`'),
            (lambda: t.c4 | object(), r'c4: the other operand of \| needs to be .* `object`'),
        ]
        for make_expr, match in cases:
            with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match=match):
                _ = make_expr()

    def test_operand_hints(self, db_root: DatabaseRoot) -> None:
        """The error for an operand of the wrong type says how to compute the intended value, where Pixeltable
        has a way."""
        t = pxt.create_table(
            db_root.make_catalog_path('operands'),
            {
                's': pxt.String,
                'n': pxt.Int,
                'j': pxt.Json,
                'ts': pxt.Timestamp,
                'd': pxt.Date,
                'b': pxt.Bool,
                'img': pxt.Image,
            },
        )
        cases: list[tuple[Callable[[], Expr], str, excs.GuideTopic | None]] = [
            (lambda: t.s + t.n, r'`String` and `Int`\. Build the string with `pxtf\.string\.format\(\)`', None),
            (lambda: 1 + t.s, r'`Int` and `String`\. Build the string with `pxtf\.string\.format\(\)`', None),
            (lambda: t.n + t.s, r'`String`\. Build the string with `pxtf\.string\.format\(\)`', None),
            (lambda: t.s + t.j, 'Cast the Json value to a String', 'json'),
            (lambda: t.j + t.s, 'Cast the Json value to a String', 'json'),
            (lambda: t.ts + 1, 'Shift a Timestamp', 'expressions'),
            (lambda: 1 - t.ts, 'Shift a Timestamp', 'expressions'),
            (lambda: t.d + 1, 'Shift a Date', 'expressions'),
            (lambda: t.d - t.d, 'returns the days between two Dates', 'expressions'),
            (lambda: t.b * 2, 'Cast a Bool to a number', 'expressions'),
            # no hint
            (lambda: t.s / t.n, 'left operand has type `String`$', None),
            (lambda: t.ts * 2, 'left operand has type `Timestamp`$', None),
            (lambda: t.img + 1, 'left operand has type `Image`$', None),
        ]
        for make_expr, match, guide in cases:
            with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match=match, guide=guide):
                _ = make_expr()

    @pytest.mark.parametrize('backfill', [True, False], ids=['backfill', 'insert'])
    def test_int_mod(self, db_root: DatabaseRoot, backfill: bool) -> None:
        """Int % matches Python for signed 64-bit boundaries, signs, and nulls in SQL and on insert."""
        t = pxt.create_table(db_root.make_catalog_path('mod_tbl'), {'a': pxt.Int | None, 'b': pxt.Int | None})
        # PostgreSQL's BIGINT limits (signed 64-bit integers).
        int_min, int_max = -(2**63), 2**63 - 1
        # (dividend, divisor)
        # Zero divisors are excluded because SQL and Python error handling differs (PXT-1833).
        operands = [
            (int_min, int_min),
            (int_min, -3),
            (int_min, -1),
            (int_min, 1),
            (int_min, 3),
            (int_min, int_max),
            (int_min, None),
            (int_min + 1, int_min),
            (int_min + 1, -3),
            (int_min + 1, -1),
            (int_min + 1, 1),
            (int_min + 1, 3),
            (int_min + 1, int_max),
            (int_min + 1, None),
            (-7, int_min),
            (-7, -3),
            (-7, -1),
            (-7, 1),
            (-7, 3),
            (-7, int_max),
            (-7, None),
            (-6, int_min),
            (-6, -3),
            (-6, -1),
            (-6, 1),
            (-6, 3),
            (-6, int_max),
            (-6, None),
            (-1, int_min),
            (-1, -3),
            (-1, -1),
            (-1, 1),
            (-1, 3),
            (-1, int_max),
            (-1, None),
            (0, int_min),
            (0, -3),
            (0, -1),
            (0, 1),
            (0, 3),
            (0, int_max),
            (0, None),
            (1, int_min),
            (1, -3),
            (1, -1),
            (1, 1),
            (1, 3),
            (1, int_max),
            (1, None),
            (6, int_min),
            (6, -3),
            (6, -1),
            (6, 1),
            (6, 3),
            (6, int_max),
            (6, None),
            (7, int_min),
            (7, -3),
            (7, -1),
            (7, 1),
            (7, 3),
            (7, int_max),
            (7, None),
            (int_max, int_min),
            (int_max, -3),
            (int_max, -1),
            (int_max, 1),
            (int_max, 3),
            (int_max, int_max),
            (int_max, None),
            (None, int_min),
            (None, -3),
            (None, -1),
            (None, 1),
            (None, 3),
            (None, int_max),
            (None, None),
        ]
        rows = [{'a': a, 'b': b} for a, b in operands]
        # Defining the column before insert exercises Python; adding it afterward exercises SQL backfill.
        if not backfill:
            validate_update_status(t.add_computed_column(stored_mod=t.a % t.b), expected_rows=0)
        validate_update_status(t.insert(rows), expected_rows=len(rows))
        if backfill:
            validate_update_status(t.add_computed_column(stored_mod=t.a % t.b), expected_rows=len(rows))

        res = t.select(t.a, t.b, t.stored_mod, sql_mod=t.a % t.b).collect()
        assert len(res) == len(rows)
        for row in res:
            a, b = row['a'], row['b']
            expected = None if a is None or b is None else a % b
            assert row['stored_mod'] == expected, row
            assert row['sql_mod'] == expected, row
        non_null_results = sum(row['a'] is not None and row['b'] is not None for row in rows)
        assert t.where(t.a % t.b == t.stored_mod).count() == non_null_results
        assert t.where(t.a % t.b == None).count() == len(rows) - non_null_results

        res = (
            t.where(t.a.isin([-7, -6, 0, 6, 7]) & t.b.isin([-3, 3]))
            .select(t.a, t.b, sql_floordiv=t.a // t.b, sql_mod=t.a % t.b)
            .collect()
        )
        assert len(res) == 10
        for row in res:
            assert row['sql_floordiv'] == row['a'] // row['b'], row
            assert row['a'] == row['sql_floordiv'] * row['b'] + row['sql_mod'], row

    def test_pow(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        res = (
            t.where(t.c2 == 2)
            .select(
                pos=t.c2**3,  # int ** non-negative int literal stays int
                neg=t.c2**-2,  # a negative literal exponent is non-integral, matching Python's 2 ** -2 == 0.25
                dyn=t.c2**t.c2,  # a dynamic exponent can't be proven non-negative, so it widens to float
                dyn_neg=t.c2 ** (t.c2 * -1),  # a dynamically-negative exponent is a float, not an error
                float_base=t.c3**2,
                json=t.c6.f2**3,  # a json operand's runtime type is unknown, so the result is a float
            )
            .collect()
        )
        assert res.schema == {
            'pos': 'Int',
            'neg': 'Float',
            'dyn': 'Float',
            'dyn_neg': 'Float',
            'float_base': 'Float',
            'json': 'Float | None',  # a json path is nullable, so the result is nullable
        }
        r = res[0]
        assert r['pos'] == 8 and isinstance(r['pos'], int)
        assert r['neg'] == 2**-2  # 0.25
        assert r['dyn'] == 4.0
        assert r['dyn_neg'] == 2**-2  # 0.25, no error
        assert r['float_base'] == 4.0
        assert r['json'] == 8.0

        # we also get an int result when executing in Python
        forced = t.where(t.c2 == 2).select(p=t.c2.apply(math.floor, col_type=pxt.Int) ** 3).collect()
        assert forced[0]['p'] == 8 and isinstance(forced[0]['p'], int)

    def test_comparison(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        # Test that comparison operations give the right answers. As with arithmetic operations, we do this two ways:
        # (i) with primitive operators only, to ensure that the comparison operations are done in SQL when possible;
        # (ii) with a Python function call interposed, to ensure that the comparison operations are always done in
        #     Python.
        comparison_pairs = (
            (t.c1, 'test string 10'),  # string-to-string
            (t.c2, 50),  # int-to-int
            (t.c3, 50.1),  # float-to-float
            (t.c5, datetime.datetime(2024, 7, 2)),  # datetime-to-datetime
        )
        for expr1, expr2 in comparison_pairs:
            forced_expr1 = expr1.apply(lambda x: x, col_type=expr1.col_type)
            for a_expr, b_expr in ((expr1, expr2), (expr2, expr1), (forced_expr1, expr2), (expr2, forced_expr1)):
                results = t.select(
                    a=a_expr,
                    b=b_expr,
                    eq=a_expr == b_expr,
                    ne=a_expr != b_expr,
                    # One or the other of a_expr or b_expr will always be an Expr, but mypy doesn't understand that
                    lt=a_expr < b_expr,  # type: ignore[operator]
                    le=a_expr <= b_expr,  # type: ignore[operator]
                    gt=a_expr > b_expr,  # type: ignore[operator]
                    ge=a_expr >= b_expr,  # type: ignore[operator]
                ).collect()
                a_results = results['a']
                b_results = results['b']
                assert results['eq'] == [a == b for a, b in zip(a_results, b_results)], f'{a_expr} == {b_expr}'
                assert results['ne'] == [a != b for a, b in zip(a_results, b_results)], f'{a_expr} != {b_expr}'
                assert results['lt'] == [a < b for a, b in zip(a_results, b_results)], f'{a_expr} < {b_expr}'
                assert results['le'] == [a <= b for a, b in zip(a_results, b_results)], f'{a_expr} <= {b_expr}'
                assert results['gt'] == [a > b for a, b in zip(a_results, b_results)], f'{a_expr} > {b_expr}'
                assert results['ge'] == [a >= b for a, b in zip(a_results, b_results)], f'{a_expr} >= {b_expr}'

    def test_computed_col_comparison(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """Comparisons on computed columns give the same results as Python comparisons on the column values."""
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('cmp_tbl'),
            {'k': pxt.Int, 'n': pxt.Int, 's': pxt.String},
            primary_key='k',
            _is_data_versioned=is_data_versioned,
        )
        t.add_computed_column(n2=t.n * 2, stored=False)
        t.add_computed_column(up=t.s.upper(), stored=False)
        t.add_computed_column(big=t.n > 2, stored=False)
        t.add_computed_column(low=t.n < 3)
        validate_update_status(t.insert({'k': i, 'n': i, 's': 'abcde'[i]} for i in range(5)), expected_rows=5)

        # where() on an unstored column, with the constant on either side
        ops = (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge)
        for col, const in ((t.n2, 4), (t.up, 'C'), (t.big, True)):
            vals = t.select(t.k, v=col).order_by(t.k).collect()
            for op in ops:
                res = t.where(op(col, const)).select(t.k).order_by(t.k).collect()
                assert res['k'] == [k for k, v in zip(vals['k'], vals['v']) if op(v, const)], (
                    f'{col} {op.__name__} {const}'
                )
                res = t.where(op(const, col)).select(t.k).order_by(t.k).collect()
                assert res['k'] == [k for k, v in zip(vals['k'], vals['v']) if op(const, v)], (
                    f'{const} {op.__name__} {col}'
                )

        # where() with a query parameter
        @pxt.query
        def n2_above(x: int) -> pxt.Query:
            return t.where(t.n2 > x).select(t.k).order_by(t.k)

        assert pxt.eval_udf(n2_above, 4) == [3, 4]

        # where() of a join
        # TODO: remove t.n2 from select() [PXT-1733]
        other = pxt.create_table(p('cmp_other'), {'k': pxt.Int}, _is_data_versioned=is_data_versioned)
        validate_update_status(other.insert({'k': i} for i in range(3)), expected_rows=3)
        res = t.join(other, on=t.k == other.k).where(t.n2 > 2).select(t.k, t.n2).order_by(t.k).collect()
        assert res['k'] == [2]
        assert res['n2'] == [4]

        # update() of the input of a stored comparison column
        validate_update_status(t.where(t.k == 0).update({'n': 7}), expected_rows=1)
        validate_update_status(t.update({'n': t.n - 1}), expected_rows=5)
        res = t.select(t.n, t.low).order_by(t.k).collect()
        assert res['n'] == [6, 0, 1, 2, 3]
        assert res['low'] == [n < 3 for n in res['n']]

        if is_data_versioned:
            # insert() into the base of a view with a comparison on a view column
            # TODO: run for operational tables [PXT-1101]
            v = pxt.create_view(p('cmp_view'), t, additional_columns={'n3': t.n * 3})
            v.add_computed_column(big3=v.n3 > 6)
            validate_update_status(t.insert([{'k': 5, 'n': 5, 's': 'f'}]), expected_rows=2)
            res = v.select(v.n3, v.big3).order_by(v.k).collect()
            assert res['n3'] == [18, 0, 3, 6, 9, 15]
            assert res['big3'] == [n3 > 6 for n3 in res['n3']]

    def test_inline_dict(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        query = t.select({'a': t.c1, 'b': {'c': t.c2}, 'd': 1, 'e': {'f': 2}})
        result = query.show()
        print(result)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Dictionary requires string keys; c1 has type'):
            t.select({t.c1: 1})

    def test_constant_literals(self, test_tbl: pxt.Table, reload_tester: ReloadTester) -> None:
        t = test_tbl

        class LiteralCase(NamedTuple):
            input: Any
            expected_output: Any

        # For each entry in this list, if it's a bare object, then we assume the round-trip output is identical to the
        # input; if it's an instance of LiteralCase, then they may differ (as in the case of tuples converted to lists)
        literals = [
            'abc',
            100,
            10.4,
            True,
            datetime.datetime.now(datetime.timezone.utc),
            datetime.date.today(),
            uuid.uuid4(),  # constant uuid
            b'1$\x01\x03',  # binary data
            # various json literals
            LiteralCase(input=(100, 200), expected_output=[100, 200]),
            LiteralCase(
                input={'a': 'str100', 'b': 3.14, 'c': [1, 2, 3], 'd': {'e': (0.99, 100.1)}},
                expected_output={'a': 'str100', 'b': 3.14, 'c': [1, 2, 3], 'd': {'e': [0.99, 100.1]}},
            ),
            [[[1, 2, 3], [4, 5, 6]], [[10, 20, 30], [40, 50, 60]], [[100, 200, 300], [400, 500, 600]]],
            np.array([100.1, 200.1, 300.1], dtype='float16'),  # one-dimensional floating point array
            np.array(['abc', 'bcd', 'efg']),  # one-dimensional string array
            # multidimensional int array
            np.array([[[1, 2, 3], [4, 5, 6]], [[10, 20, 30], [40, 50, 60]], [[100, 200, 300], [400, 500, 600]]]),
            # multidimensional string array
            np.array(
                [
                    [['a1', 'b2', 'c3'], ['a4', 'b5', 'c6']],
                    [['a10', 'b20', 'c30'], ['a40', 'b50', 'c60']],
                    [['a100', 'b200', 'c300'], ['a400', 'b500', 'c600']],
                ]
            ),
            # boolean array
            np.array([[True, False, True], [False, True, False], [True, True, True]]),
        ]

        for i, lit in enumerate(literals):
            input = lit.input if isinstance(lit, LiteralCase) else lit
            t.add_computed_column(**{f'literal_{i}': input})

        results = reload_tester.run_query(t.select(*[t[f'literal_{i}'] for i in range(len(literals))]))

        for i, lit in enumerate(literals):
            col_name = f'literal_{i}'
            expected_output = lit.expected_output if isinstance(lit, LiteralCase) else lit
            assert type(expected_output) is type(results[col_name][0]), f'Column {col_name} has wrong type'
            assert_columns_eq(col_name, results._schema[col_name], [expected_output] * len(results), results[col_name])

        reload_tester.run_reload_test()

    def test_inline_constants(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        result = t.select([1, 2, 3])
        print(result.show(5))
        assert isinstance(result.select_list[0][0], Literal)

        arr1 = np.array([1, 2, 3, 4, 5], dtype=np.int64)
        arr2 = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)

        # r0 = t.select(None)
        # print(r0.show(5))

        r1 = t.select(pxt.array(arr1))
        print(r1.show(5))

        arr3 = pxt.array([1, 2, 3, 4, 5])
        r2 = t.select(arr3)
        print(r2.show(5))

        arr4 = pxt.array(np.array([1, 2, 3, 4, 5], dtype=np.int64))
        r3 = t.select(arr4)
        print(r3.show(5))

        result = t.select(
            1,
            (100, 100),
            [200, 200],
            # This will produce a Json type literal object
            ['a', 'b', 'c'],
            # This is an np.array, dtype='<U1' : col_type = StringType
            pxt.array(['a', 'b', 'c']),
            # This is an np.array, dtype='<U7' : col_type = StringType
            pxt.array(['abc', 'd', 'efghijk']),
            arr1,
            arr2,
            {'b': [4, 5]},
            {'c': {}},
            {'d': {'d': 6, 'e': [7, 8], 'f': {}, 'g': {'h': 9}}},
        )
        print(result.show(5))
        exprs = [expr[0] for expr in result.select_list]
        for e in exprs:
            assert isinstance(e, Literal)

        result = t.select(
            1, (100, 100), {'a': [t.c1, 3]}, {'b': [4, 5]}, {'c': {'d': 6, 'e': [7, 8], 'f': {}, 'g': {'h': t.c2}}}
        )
        print(result.show(5))
        exprs = [expr[0] for expr in result.select_list]
        assert isinstance(exprs[0], Literal)
        assert isinstance(exprs[1], Literal)
        assert not isinstance(exprs[2], Literal)
        assert isinstance(exprs[3], Literal)
        assert not isinstance(exprs[4], Literal)

        result = t.select(
            1,
            (100, 100),
            {'a': [t.c1, 3]},
            {'b': [4, 5]},
            {'c': {'d': 6, 'e': [7, 8], 'f': (t.c1, t.c3), 'g': {'h': 9}}},
            {'d': t.c1},
        )
        print(result.show(5))
        exprs = [expr[0] for expr in result.select_list]
        assert isinstance(exprs[0], Literal)
        assert isinstance(exprs[1], Literal)
        assert not isinstance(exprs[2], Literal)
        assert isinstance(exprs[3], Literal)
        assert not isinstance(exprs[4], Literal)
        assert not isinstance(exprs[5], Literal)

        result = t.select(pxt.array([[1, 2, 3], [4, 5, 6]]))
        print(result.show(5))
        exprs = [expr[0] for expr in result.select_list]
        assert isinstance(exprs[0], Literal)
        col_type = next(iter(result._schema.values()))
        assert col_type.is_array_type()
        assert isinstance(col_type, ts.ArrayType)

    def test_inline_array(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        result = t.select(pxt.array([[t.c2, 1], [t.c2, 2]])).show()
        col_type = next(iter(result._schema.values()))
        assert col_type.is_array_type()
        assert isinstance(col_type, ts.ArrayType)
        assert col_type.shape == (2, 2)
        assert col_type.dtype == np.dtype('int64')

        with pxt_raises(
            pxt.ErrorCode.INVALID_TYPE,
            match=r'element of type `Int` at index 1 is not compatible with type `String` of preceding elements',
        ):
            _ = t.select(pxt.array([t.c1, t.c2])).collect()
        with pxt_raises(
            pxt.ErrorCode.INVALID_TYPE,
            match=r'element of type `Int` at index 1 is not compatible with type `Timestamp` of preceding elements',
        ):
            _ = t.select(pxt.array([datetime.datetime(2025, 12, 5), t.c2])).collect()

    def test_json_path(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'Invalid json list index: c2\. .*an index from a column is not supported',
        ):
            _ = t.c6.f5[t.c2]
        t.add_computed_column(attr=t.c6.f5)
        t.add_computed_column(item=t['c6']['f5'])
        t.add_computed_column(index=t['c6'].f5[2])
        t.add_computed_column(slice_all=t.c6.f5[:])
        t.add_computed_column(slice_to=t.c6.f5[:7])
        t.add_computed_column(slice_from=t.c6.f5[3:])
        t.add_computed_column(slice_range=t.c6.f5[3:7])
        t.add_computed_column(slice_range_step=t.c6.f5[3:7:2])
        t.add_computed_column(slice_range_step_item=t['c6'].f5[3:7:2])
        t.add_computed_column(
            list_of_dicts=[{'a': t.c2, 'b': t.c2}, {'a': t.c2 + 1, 'b': t.c1}, {'a': t.c2 + 2, 'b': t.c3}]
        )
        t.add_computed_column(item_of_list=t.list_of_dicts[:].a)
        t.add_computed_column(item_of_vartype_list=t.list_of_dicts[:].b)
        # field access on a list projects over its elements without an explicit slice/'*'
        t.add_computed_column(bare_item_of_list=t.list_of_dicts.a)
        res = t.order_by(t.c2).collect()
        orig = res['attr']
        assert all(res['item'][i] == orig[i] for i in range(len(res)))
        assert all(res['index'][i] == orig[i][2] for i in range(len(res)))
        assert all(res['slice_all'][i] == orig[i] for i in range(len(orig)))
        assert all(res['slice_to'][i] == orig[i][:7] for i in range(len(orig)))
        assert all(res['slice_from'][i] == orig[i][3:] for i in range(len(orig)))
        assert all(res['slice_range'][i] == orig[i][3:7] for i in range(len(orig)))
        assert all(res['slice_range_step'][i] == orig[i][3:7:2] for i in range(len(orig)))
        assert all(res['slice_range_step_item'][i] == orig[i][3:7:2] for i in range(len(orig)))
        assert all(res['item_of_list'][i] == [i, i + 1, i + 2] for i in range(len(res)))
        assert all(res['bare_item_of_list'][i] == res['item_of_list'][i] for i in range(len(res)))
        assert all(
            res['item_of_vartype_list'][i] == [res['c2'][i], res['c1'][i], res['c3'][i]] for i in range(len(res))
        )

    def test_ambiguous_json_key(self, db_root: DatabaseRoot) -> None:
        """j.mean refers to the Json method mean(), which can't be used as a value; j['mean'] works."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'j': pxt.Json})
        msg = r"j\.mean is the method mean\(\); call it to get a value, or use j\['mean'\] for the JSON field"
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):
            t.add_computed_column(m=t.j.mean)
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):
            t.add_computed_column(m=t.j.mean.astype(pxt.Float))
        t.add_computed_column(m=t.j['mean'].astype(pxt.Float))
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):
            t.alter_computed_column(m=t.j.mean.astype(pxt.Float))
        t.insert([{'j': {'mean': 1.5}}])
        assert t.select(t.m).collect()['m'] == [1.5]

        # in a query, j.mean fails when the query is built, also behind astype() or inside a dict
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):
            t.select(m=t.j.mean.astype(pxt.Float))
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):
            t.select(x={'m': t.j.mean})
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):
            t.where(t.j.mean.astype(pxt.Float) > 1)
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):
            t.order_by(t.j.mean)
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):
            t.group_by(t.j.mean)
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):
            t.sample(n_per_stratum=1, stratify_by=t.j.mean)
        other = pxt.create_table(p('other'), {'x': pxt.Float})
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):
            t.join(other, on=t.j.mean.astype(pxt.Float) == other.x)
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):

            @pxt.query
            def means(x: float) -> pxt.Query:
                return t.where(t.m > x).select(m=t.j.mean.astype(pxt.Float))

        # an update, delete or view fails before it changes anything
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):
            t.update({'j': t.j.mean})
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):
            t.update({'j': {}}, where=t.j.mean.astype(pxt.Float) > 1)
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):
            t.delete(where=t.j.mean.astype(pxt.Float) > 1)
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):
            t.recompute_columns('m', where=t.j.mean.astype(pxt.Float) > 1)
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):
            pxt.create_view(p('chunks'), t, iterator=pxtf.string.string_splitter(t.j.mean, separators='sentence'))
        res = t.select(t.j, t.m).collect()
        assert res['j'] == [{'mean': 1.5}]
        assert res['m'] == [1.5]

        TableModel = pxt.model_base()  # noqa: N806

        class Stats(TableModel, name='stats'):
            j: pxt.Json
            mean = j.mean.astype(pxt.Float)  # noqa: F821

        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):
            TableModel.update_all(p(''))

        TableModel2 = pxt.model_base()  # noqa: N806

        class Stats2(TableModel2, name='stats'):
            j: pxt.Json
            mean = j['mean'].astype(pxt.Float)  # noqa: F821

        TableModel2.update_all(p(''))

        TableModel3 = pxt.model_base()  # noqa: N806

        class Stats3(TableModel3, name='stats'):
            j: pxt.Json
            mean = j.mean.astype(pxt.Float)  # noqa: F821

        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=msg):
            TableModel3.update_all(p(''))

    def test_json_path_projection(self, db_root: DatabaseRoot) -> None:
        # a projection ('*' or a slice) yields one positionally-aligned result per source element: a missing field,
        # a null element, or a non-list element under a further projection becomes null, never dropped. So parallel
        # projections stay the same length and line up by index, and nesting preserves structure at every level.
        t = pxt.create_table(
            db_root.make_catalog_path('proj'),
            {'id': pxt.Int | None, 'dets': pxt.Json | None, 'matrix': pxt.Json | None},
        )
        t.insert(
            [
                # missing field in the middle; a null element; nested lists with a null, an empty, and a non-list
                {
                    'id': 0,
                    'dets': [{'l': 'a', 's': 0.9}, {'l': 'b'}, {'l': 'c', 's': 0.7}],
                    'matrix': [[1, None], 5, []],
                },
                # everything present, no nulls
                {'id': 1, 'dets': [{'l': 'd', 's': 0.1}], 'matrix': [[6, 7]]},
                # the field is missing from every element; empty source lists
                {'id': 2, 'dets': [{'l': 'e'}, {'l': 'f'}], 'matrix': []},
                # a null source resolves to null, not an empty list
                {'id': 3, 'dets': None, 'matrix': None},
            ]
        )
        res = (
            t.order_by(t.id)
            .select(
                labels=t.dets['*'].l,
                scores=t.dets['*'].s,  # wildcard projection over a sometimes-missing field
                sliced=t.dets[:].s,  # a slice opens a projection too
                nested=t.matrix['*']['*'],  # nested projection
            )
            .collect()
        )
        assert list(res['labels']) == [['a', 'b', 'c'], ['d'], ['e', 'f'], None]
        assert list(res['scores']) == [[0.9, None, 0.7], [0.1], [None, None], None]
        assert list(res['sliced']) == [[0.9, None, 0.7], [0.1], [None, None], None]
        # the inner null and empty are kept; the non-list element (5) becomes null at its position
        assert list(res['nested']) == [[[1, None], None, []], [[6, 7]], [], None]
        # parallel projections are the same length in every row, so they align by index
        assert all(row_l is None or len(row_l) == len(row_s) for row_l, row_s in zip(res['labels'], res['scores']))

        # on a typed source, a projection resolves to a nullable element type: a projection may not resolve for
        # every element, which is exactly what the aligned nulls above realize at runtime. (A strict schema won't
        # accept a missing field or null element, so the null values themselves are exercised on the untyped col.)
        tt = pxt.create_table(
            db_root.make_catalog_path('proj_typed'), {'dets': pxt.Json[[{'l': pxt.String, 's': pxt.Float}]] | None}
        )
        tt.insert([{'dets': [{'l': 'a', 's': 0.9}, {'l': 'b', 's': 0.1}]}])
        typed = tt.select(labels=tt.dets['*'].l, scores=tt.dets['*'].s).collect()
        assert typed.schema == {
            'labels': 'Json[(String | None, ...)] | None',
            'scores': 'Json[(Float | None, ...)] | None',
        }
        assert list(typed['scores']) == [[0.9, 0.1]]

    def test_json_path_types(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        spec = {
            'f1': str,
            'img': pxt.Image,
            'f2': {
                'f2a': int,
                'f2b': (int, str, pxt.Video, {'f2b1': str}),
                'f2c': (int, bool, float, ...),
                'f2d': (int, {'f2d1': str}, ...),
            },
            'f3': (
                pxt.Array[(2, 5, 6, 8), np.float32],
                pxt.Array[(2, 4, 7, 8), np.float32],
                pxt.Array[(2, 4, 6, 9), np.float32],
                ...,
            ),
            'f4': ({'f4a': int, 'f4b': str}, ...),
            'f5': ({'f5a': int}, {'f5a': str}, {'f5a': float}, ...),
        }
        t = pxt.create_table(p('test'), {'col': pxt.Json[spec] | None})
        cases: tuple[tuple[Expr, Any], ...] = (
            (t.col.f1, pxt.String | None),
            (t.col.f2.f2a, pxt.Int | None),
            (t.col.f2.f2b[1], pxt.String | None),
            (t.col.f2.f2b[-2], pxt.Video | None),  # negative index on fixed-shape array
            (t.col.f2.f2b[3].f2b1, pxt.String | None),  # chained field/index access
            (t.col.f2.f2c, pxt.Json[(int, bool, float, ...)] | None),
            (t.col.f2.f2c[0], pxt.Int | None),
            (t.col.f2.f2c[93], pxt.Float | None),  # variadic index access
            (t.col.f2.f2d[93].f2d1, pxt.String | None),  # variadic index access with chained field access
            (
                t.col.f3[-9],
                pxt.Array[(2, None, None, None), np.float32] | None,
            ),  # variadic negative index (common supertype)
            (
                t.col.f3[-1],
                pxt.Array[(2, 4, None, None), np.float32] | None,
            ),  # in this case it could not reference index 0
            (t.col.f2.f2b[1:3], pxt.Json[(str, pxt.Video)] | None),  # slice access on fixed-length tuple
            (t.col.f2.f2b[1:], pxt.Json[(str, pxt.Video, {'f2b1': str})] | None),
            (t.col.f2.f2b[:2], pxt.Json[(int, str)] | None),
            (t.col.f2.f2b[1:][2].f2b1, pxt.String | None),  # chained slice access
            (t.col.f2.f2c[1:], pxt.Json[(bool, float, ...)] | None),  # slice access on variadic tuple
            (t.col.f2.f2c[91:], pxt.Json[(float, ...)] | None),
            (t.col.f2.f2c[1:6], pxt.Json[(bool, float, ...)] | None),
            (t.col.f2.f2c[:2], pxt.Json[(int, bool)] | None),
            (t.col.f2.f2c[:91], pxt.Json[(int, bool, float, ...)] | None),
            # negative slice on variadic tuple
            (t.col.f3[-9:], pxt.Json[[pxt.Array[(2, None, None, None), np.float32]]] | None),
            (t.col.f4[7:14].f4a, pxt.Json[[int | None]] | None),  # dict resolution applied to list
            # dict resolution applied to heterogeneous tuple
            (t.col.f5[:].f5a, pxt.Json[(int | None, str | None, float | None, ...)] | None),
            (t.col.f4['*'].f4b, pxt.Json[[str | None]] | None),  # special '*' operator
            # dict schemas are open, so a key that the schema doesn't declare resolves to untyped Json
            (t.col.not_a_field, pxt.Json | None),
            (t.col.f2.not_a_field[3].f1, pxt.Json | None),
            (t.col.f4['*'].not_a_field, pxt.Json[[pxt.Json | None]] | None),
            (
                t.col.f4.f4a,
                pxt.Json[[int | None]] | None,
            ),  # field access on a list projects without an explicit slice/'*'
            # attribute access on a json path that resolves to a non-JSON type dispatches to that type's UDFs
            (t.col.img.width, pxt.Int | None),  # is_property UDF auto-invokes
            (t.col.img.rotate(90), pxt.Image | None),  # is_method UDF
        )
        for expr, expected_type in cases:
            print(expr)
            col_type = ts.ColumnType.from_python_type(expected_type, allow_builtin_types=False)
            assert expr.col_type == col_type, f'{expr!r}: expected `{col_type}`; got `{expr.col_type}`'

        error_cases: tuple[tuple[Expr, str | int | slice, str], ...] = (
            (t.col.f1, 'cannot_be_a_field', "'cannot_be_a_field'"),  # field access on primitive type
            (t.col.f1, 3, '[3]'),  # index access on primitive type
            (t.col.f1, slice(3, 10), '[3:10]'),  # slice access on primitive type
            (t.col, 3, '[3]'),  # index access on dict
            (t.col, slice(3, 10), '[3:10]'),  # slice access on dict
            (t.col.f2.f2b, 'not_an_index', "'not_an_index'"),  # field access on tuple
            (t.col.f2.f2b, 93, '[93]'),  # out-of-range index
            (t.col.f2.f2b, -93, '[-93]'),  # out-of-range negative index
        )
        for expr, el, errstring in error_cases:
            regex = rf'Invalid JsonPath: cannot resolve {re.escape(errstring)}'
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=regex):
                _ = expr[el]
            if isinstance(el, str):
                # an attribute of a String is a method, not a key
                attr_regex = regex if expr.col_type.is_json_type() else f'Unknown method .*: {el}'
                with pytest.raises(AttributeError, match=attr_regex):
                    _ = getattr(expr, el)
                assert not hasattr(expr, el)
        # an index or a slice on an object, or an index past the end of a fixed-length list
        for el in (3, slice(3, 10)):
            with pxt_raises(
                pxt.ErrorCode.UNSUPPORTED_OPERATION, match='selects list elements, but this value is an object'
            ):
                _ = t.col[el]
        for el in (93, -93):
            with pxt_raises(
                pxt.ErrorCode.UNSUPPORTED_OPERATION, match='This list has 4 elements: use an index from -4 to 3.'
            ):
                _ = t.col.f2.f2b[el]

        # an index after a key selected on a list applies to each element of the list
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='index the list before the key', guide='json'):
            _ = t.col.f4.f4a[-1]
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'cannot resolve \[3\] on primitive type `String`$'):
            _ = t.col.f1[3]

        # an unknown method/property on such a json path raises, like any missing attribute
        with pytest.raises(AttributeError):
            _ = t.col.img.not_a_method

        # calling an undeclared key: a method of another type needs a cast of the value first
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION,
            match=re.escape(
                "`upper()` calls the key 'upper' of a Json value, which is not callable. `upper()` is a String method"
            ),
            guide='json',
        ):
            _ = t.col.f2.f2x.upper()
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION,
            match=re.escape('Json value, which is not callable. `pxt functions --on Json` lists the methods'),
            guide='json',
        ):
            _ = t.col.f2.f2x.no_such_method()
        # a key on a typed list applies to each element, so a cast of the list does not help
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION,
            match=re.escape('The value is a list, and `upper` is a String method'),
            guide='json',
        ):
            _ = t.col.f4.upper()

    def test_json_method_call_hints(self, db_root: DatabaseRoot) -> None:
        """Calling a method of another type on untyped Json suggests a cast that works."""
        t = pxt.create_table(db_root.make_catalog_path('test_tbl'), {'j': pxt.Json})
        row = {
            'name': 'abc',
            'at': '2026-01-02T00:00:00',
            'dates': ['2026-01-02T00:00:00'],
            'ratio': 1.5,
            'qty': 3,
            'tags': ['a', 'b'],
            'items': [{'name': 'a'}],
        }
        t.insert([{'j': row}])

        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION,
            match=re.escape(
                'if the value is a string, cast it first, as in `value.astype(pxt.String | None).upper()`.'
            ),
            guide='json',
        ):
            _ = t.j.name.upper()
        for call in (
            lambda: t.j.name.startswith('a'),
            lambda: t.j.name.startswith(substr='a'),
            lambda: t.j.name.startswith(),
        ):
            with pxt_raises(
                pxt.ErrorCode.INVALID_EXPRESSION,
                match=re.escape('as in `value.astype(pxt.String | None).startswith(...)`.'),
                guide='json',
            ):
                _ = call()
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION,
            match=re.escape(
                '`year` is a Timestamp property: if the value is an ISO timestamp string, cast it first and leave out '
                'the parentheses, as in `value.astype(pxt.Timestamp | None).year`.'
            ),
            guide='json',
        ):
            _ = t.j.at.year()
        res = t.select(
            upper=t.j.name.astype(pxt.String | None).upper(),
            starts=t.j.name.astype(pxt.String | None).startswith('a'),
            year=t.j.at.astype(pxt.Timestamp | None).year,
        ).collect()
        assert list(res) == [{'upper': 'ABC', 'starts': True, 'year': 2026}]

        # a Float method works on ints and floats; bitwise_and() is an Int method
        for call, hint in (
            (lambda: t.j.ratio.floor(), 'value.astype(pxt.Float | None).floor()'),
            (lambda: t.j.qty.floor(), 'value.astype(pxt.Float | None).floor()'),
            (lambda: t.j.qty.bitwise_and(2), 'value.astype(pxt.Int | None).bitwise_and(...)'),
        ):
            with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=re.escape(f'as in `{hint}`.'), guide='json'):
                _ = call()
        res = t.select(
            ratio=t.j.ratio.astype(pxt.Float | None).floor(),
            qty=t.j.qty.astype(pxt.Float | None).floor(),
            bits=t.j.qty.astype(pxt.Int | None).bitwise_and(2),
        ).collect()
        assert list(res) == [{'ratio': 1.0, 'qty': 3.0, 'bits': 2}]

        # to_list() is an Array method
        t_arr = pxt.create_table(db_root.make_catalog_path('test_array'), {'j': pxt.Json})
        t_arr.insert([{'j': {'arr': np.array([1.5, 2.5])}}])
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION,
            match=re.escape(
                'if the value is a NumPy array, cast it first, as in `value.astype(pxt.Array | None).to_list()`.'
            ),
            guide='json',
        ):
            _ = t_arr.j.arr.to_list()
        res = t_arr.select(values=t_arr.j.arr.astype(pxt.Array | None).to_list()).collect()
        assert list(res) == [{'values': [1.5, 2.5]}]

        # the error leaves out literal arguments of the expression
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=r'`upper\(\)` calls the key', guide='json') as exc_info:
            _ = pxtf.json.loads('{"password": "hunter2", "name": "abc"}').name.upper()
        assert 'hunter2' not in str(exc_info.value)

        # a slice or '*' returns a list, which has no String methods
        assert t.select(names=t.j['items'][:].name).collect()['names'] == [['a']]
        for path, expected in (
            (t.j.tags[:], ['A', 'B']),
            (t.j.tags[0:1], ['A']),
            (t.j.tags['*'], ['A', 'B']),
            (t.j['items'][:].name, ['A']),
            (t.j['items']['*'].name, ['A']),
        ):
            with pxt_raises(
                pxt.ErrorCode.INVALID_EXPRESSION,
                match=re.escape(
                    '`upper` is a String method: if each element is a string, use `map()`, as in '
                    '`value.map(lambda x: x.astype(pxt.String | None).upper())`.'
                ),
                guide='json',
            ):
                _ = path.upper()
            res = t.select(upper=path.map(lambda x: x.astype(pxt.String | None).upper())).collect()
            assert res['upper'] == [expected]
            with pxt_raises(
                pxt.ErrorCode.INVALID_EXPRESSION,
                match=re.escape('which is not callable. `pxt functions --on Json` lists the methods of Json values.'),
                guide='json',
            ):
                _ = path.no_such_method()
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION,
            match=re.escape('as in `value.map(lambda x: x.astype(pxt.String | None).startswith(...))`.'),
            guide='json',
        ):
            _ = t.j.tags['*'].startswith('a')
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION,
            match=re.escape(
                '`year` is a Timestamp property: if each element is an ISO timestamp string, use `map()`, as in '
                '`value.map(lambda x: x.astype(pxt.Timestamp | None).year)`.'
            ),
            guide='json',
        ):
            _ = t.j.dates['*'].year()
        res = t.select(year=t.j.dates['*'].map(lambda x: x.astype(pxt.Timestamp | None).year)).collect()
        assert res['year'] == [[2026]]

    def test_json_mapper(self, test_tbl: pxt.Table, reload_tester: ReloadTester) -> None:
        t = test_tbl

        # These queries use the method form (t.j.map(...)); the computed columns below use the function form
        # (pxtf.map(...)), and the row-by-row equality checks at the end verify the two forms are interchangeable.

        # top-level is dict
        res1 = reload_tester.run_query(t.select(input=t.c6.f5, output=t.c6.f5.map(lambda x: x + 1)).order_by(t.c2))
        assert res1.schema['output'] == 'Json[(Float | None, ...)] | None'
        for row in res1:
            assert row['output'] == [x + 1 for x in row['input']]

        # top-level is list of dicts; subsequent json path element references the dicts
        res2 = reload_tester.run_query(
            t.select(input=t.c7, output=t.c7['*'].f5.map(lambda x: [x[3], x[2], x[1], x[0]])).order_by(t.c2)
        )
        assert res2.schema['output'] == 'Json[(Json[(Json | None, Json | None, Json | None, Json | None)], ...)] | None'
        for row in res2:
            assert row['output'] == [[d['f5'][3], d['f5'][2], d['f5'][1], d['f5'][0]] for d in row['input']]

        # target expr contains global-scope dependency
        res3 = reload_tester.run_query(
            t.select(input=t.c6, output=t.c6.f5['*'].map(lambda x: x * t.c6.f5[1])).order_by(t.c2)
        )
        assert res3.schema['output'] == 'Json[(Float | None, ...)] | None'
        for row in res3:
            assert row['output'] == [x * row['input']['f5'][1] for x in row['input']['f5']]

        # mapper appears inside the anchor of a JsonPath: the subscript resolves to the mapped element type
        res4 = reload_tester.run_query(t.select(input=t.c6, output=t.c6.f5['*'].map(lambda x: x + 1)[0]).order_by(t.c2))
        assert res4.schema['output'] == 'Float | None'
        for row in res4:
            assert row['output'] == row['input']['f5'][0] + 1

        # test it as a computed column
        validate_update_status(t.add_computed_column(out1=pxtf.map(t.c6.f5, lambda x: x + 1)), 100)
        validate_update_status(
            t.add_computed_column(out2=pxtf.map(t.c7['*'].f5, lambda x: [x[3], x[2], x[1], x[0]])), 100
        )
        validate_update_status(t.add_computed_column(out3=pxtf.map(t.c6.f5, lambda x: x * t.c6.f5[1])), 100)
        validate_update_status(t.add_computed_column(out4=pxtf.map(t.c6.f5, lambda x: x + 1)[0]), 100)
        res_col = reload_tester.run_query(t.select(t.out1, t.out2, t.out3, t.out4).order_by(t.c2))
        assert res_col.schema == {
            'out1': 'Json[(Float | None, ...)] | None',
            'out2': 'Json[(Json[(Json | None, Json | None, Json | None, Json | None)], ...)] | None',
            'out3': 'Json[(Float | None, ...)] | None',
            'out4': 'Float | None',
        }
        # the stored value exprs display in method form with the relative root shown as R (matching creation)
        md = t.get_metadata()['columns']
        assert md['out1']['computed_with'] == 'c6.f5.map(lambda R: R + 1)'
        assert md['out2']['computed_with'] == 'c7[*].f5.map(lambda R: [R[3], R[2], R[1], R[0]])'
        assert md['out3']['computed_with'] == 'c6.f5.map(lambda R: R * c6.f5[1])'
        assert md['out4']['computed_with'] == 'c6.f5.map(lambda R: R + 1)[0]'

        for row1, row2, row3, row4, row_col in zip(res1, res2, res3, res4, res_col):
            assert row1['output'] == row_col['out1']
            assert row2['output'] == row_col['out2']
            assert row3['output'] == row_col['out3']
            assert row4['output'] == row_col['out4']

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'Failed to evaluate map function.', guide='json'):
            t.c6.f5.map(lambda x: x and False)
        # an error in the lambda keeps its guide
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Shift a Timestamp', guide='expressions') as exc:
            t.c6.f5.map(lambda x: x.astype(pxt.Timestamp) + 1)
        assert str(exc.value).count('See: pxt guide') == 1

        reload_tester.run_reload_test()

    def test_json_filter(self, test_tbl: pxt.Table, reload_tester: ReloadTester) -> None:
        t = test_tbl

        # These queries use the method form (t.j.filter(...)); the computed columns below use the function form
        # (pxtf.filter(...)), and the row-by-row equality checks at the end verify the two forms are interchangeable.

        # keep the elements greater than a constant
        res1 = reload_tester.run_query(t.select(input=t.c6.f5, output=t.c6.f5.filter(lambda x: x > 2)).order_by(t.c2))
        assert res1.schema['output'] == 'Json | None'  # c6.f5 is an untyped Json list, so the element type is unknown
        assert all(row['output'] == [x for x in row['input'] if x > 2] for row in res1)

        # predicate contains a global-scope dependency
        res2 = reload_tester.run_query(
            t.select(input=t.c6, output=t.c6.f5.filter(lambda x: x >= t.c6.f2)).order_by(t.c2)
        )
        assert res2.schema['output'] == 'Json | None'
        assert all(row['output'] == [x for x in row['input']['f5'] if x >= row['input']['f2']] for row in res2)

        # source elements are dicts; the retained elements are the dicts themselves
        res3 = reload_tester.run_query(t.select(input=t.c7, output=t.c7.filter(lambda x: x.f2 > 0)).order_by(t.c2))
        assert res3.schema['output'] == 'Json | None'
        assert all(row['output'] == [x for x in row['input'] if x['f2'] > 0] for row in res3)

        # a predicate that retains nothing yields an empty list
        res4 = reload_tester.run_query(
            t.select(input=t.c6.f5, output=t.c6.f5.filter(lambda x: x > 1000)).order_by(t.c2)
        )
        assert res4.schema['output'] == 'Json | None'
        assert all(row['output'] == [] for row in res4)

        # filter appears inside the anchor of a JsonPath
        res5 = reload_tester.run_query(
            t.select(input=t.c6.f5, output=t.c6.f5.filter(lambda x: x > 2)[0]).order_by(t.c2)
        )
        assert res5.schema['output'] == 'Json | None'
        assert all(row['output'] == next(x for x in row['input'] if x > 2) for row in res5)

        # test it as a computed column
        validate_update_status(t.add_computed_column(fout1=pxtf.filter(t.c6.f5, lambda x: x > 2)), 100)
        validate_update_status(t.add_computed_column(fout3=pxtf.filter(t.c7, lambda x: x.f2 > 0)), 100)
        res_col = reload_tester.run_query(t.select(t.fout1, t.fout3).order_by(t.c2))
        assert res_col.schema == {'fout1': 'Json | None', 'fout3': 'Json | None'}
        # the stored value exprs display in method form with the relative root shown as R (matching creation)
        md = t.get_metadata()['columns']
        assert md['fout1']['computed_with'] == 'c6.f5.filter(lambda R: R > 2)'
        assert md['fout3']['computed_with'] == 'c7.filter(lambda R: R.f2 > 0)'
        assert all(r1['output'] == rc['fout1'] for r1, rc in zip(res1, res_col))
        assert all(r3['output'] == rc['fout3'] for r3, rc in zip(res3, res_col))

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'Failed to evaluate filter predicate.', guide='json'
        ):
            t.c6.f5.filter(lambda x: x and False)

        reload_tester.run_reload_test()

    def test_json_sort(self, test_tbl: pxt.Table, reload_tester: ReloadTester) -> None:
        t = test_tbl

        # These queries use the method form (t.j.sort(...)); the computed columns below use the function form
        # (pxtf.sort(...)), and the row-by-row equality checks at the end verify the two forms are interchangeable.

        # keyless sort of a scalar list, ascending and descending
        res1 = reload_tester.run_query(t.select(input=t.c6.f5, output=t.c6.f5.sort()).order_by(t.c2))
        assert res1.schema['output'] == 'Json | None'  # c6.f5 is an untyped Json list, so the element type is unknown
        assert all(row['output'] == sorted(row['input']) for row in res1)

        res2 = reload_tester.run_query(t.select(input=t.c6.f5, output=t.c6.f5.sort(asc=False)).order_by(t.c2))
        assert res2.schema['output'] == 'Json | None'
        assert all(row['output'] == sorted(row['input'], reverse=True) for row in res2)

        # keyed sort: order by a per-element key expr
        res3 = reload_tester.run_query(t.select(input=t.c6.f5, output=t.c6.f5.sort(key=lambda x: -x)).order_by(t.c2))
        assert res3.schema['output'] == 'Json | None'
        assert all(row['output'] == sorted(row['input'], key=lambda x: -x) for row in res3)

        # key may be passed positionally (matching map()/filter() and the sort() repr), equivalent to key=
        res3p = reload_tester.run_query(t.select(input=t.c6.f5, output=t.c6.f5.sort(lambda x: -x)).order_by(t.c2))
        assert all(row['output'] == sorted(row['input'], key=lambda x: -x) for row in res3p)

        # key contains a global-scope dependency
        res4 = reload_tester.run_query(
            t.select(input=t.c6, output=t.c6.f5.sort(key=lambda x: x * t.c6.f2, asc=False)).order_by(t.c2)
        )
        assert res4.schema['output'] == 'Json | None'
        assert all(
            row['output'] == sorted(row['input']['f5'], key=lambda x: x * row['input']['f2'], reverse=True)
            for row in res4
        )

        # source elements are dicts; the reordered elements are the dicts themselves
        res5 = reload_tester.run_query(t.select(input=t.c7, output=t.c7.sort(key=lambda x: x.f2)).order_by(t.c2))
        assert res5.schema['output'] == 'Json | None'
        assert all(row['output'] == sorted(row['input'], key=lambda d: d['f2']) for row in res5)

        # test it as a computed column
        validate_update_status(t.add_computed_column(sout1=pxtf.sort(t.c6.f5)), 100)
        validate_update_status(t.add_computed_column(sout2=pxtf.sort(t.c6.f5, asc=False)), 100)
        validate_update_status(t.add_computed_column(sout3=pxtf.sort(t.c6.f5, key=lambda x: -x)), 100)
        res_col = reload_tester.run_query(t.select(t.sout1, t.sout2, t.sout3).order_by(t.c2))
        assert res_col.schema == {'sout1': 'Json | None', 'sout2': 'Json | None', 'sout3': 'Json | None'}
        # both the keyless and keyed forms display as a method call, with the relative root shown as R
        md = t.get_metadata()['columns']
        assert md['sout1']['computed_with'] == 'c6.f5.sort()'
        assert md['sout2']['computed_with'] == 'c6.f5.sort(asc=False)'
        assert md['sout3']['computed_with'] == 'c6.f5.sort(lambda R: R * -1)'
        assert all(r1['output'] == rc['sout1'] for r1, rc in zip(res1, res_col))
        assert all(r2['output'] == rc['sout2'] for r2, rc in zip(res2, res_col))
        assert all(r3['output'] == rc['sout3'] for r3, rc in zip(res3, res_col))

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'Failed to evaluate sort key.', guide='json'):
            t.c6.f5.sort(key=lambda x: x and False)

        reload_tester.run_reload_test()

    def test_multi_json_mapper(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        p = db_root.make_catalog_path
        # Workflow with multiple JsonMapper instances
        t = pxt.create_table(p('test'), {'id': pxt.Int | None, 'jcol': pxt.Json | None})
        t.add_computed_column(outputx=pxtf.map(t.jcol.x, lambda x: x + 1))
        t.add_computed_column(outputy=pxtf.map(t.jcol.y, lambda x: x + 2))
        t.add_computed_column(outputz=pxtf.map(t.jcol.z, lambda x: x + 3))
        for i in range(8):
            data = {}
            if (i & 1) != 0:
                data['x'] = [1, 2, 3]
            if (i & 2) != 0:
                data['y'] = [4, 5, 6]
            if (i & 4) != 0:
                data['z'] = [7, 8, 9]
            t.insert([{'id': i, 'jcol': data}])
        res = reload_tester.run_query(t.select(t.outputx, t.outputy, t.outputz).order_by(t.id))
        assert res.schema == {
            'outputx': 'Json[(Float | None, ...)] | None',
            'outputy': 'Json[(Float | None, ...)] | None',
            'outputz': 'Json[(Float | None, ...)] | None',
        }
        for i in range(8):
            assert res[i]['outputx'] == (None if (i & 1) == 0 else [2, 3, 4])
            assert res[i]['outputy'] == (None if (i & 2) == 0 else [6, 7, 8])
            assert res[i]['outputz'] == (None if (i & 4) == 0 else [10, 11, 12])

        reload_tester.run_reload_test()

    def test_nested_chained_mappers(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'j': pxt.Json | None, 'jj': pxt.Json | None})
        t.insert([{'j': [1, -2, 3], 'jj': [[1, 2], [3]]}])

        # nested mapper: an inner map inside the outer map's function, applied to each inner list
        res = reload_tester.run_query(t.select(o=t.jj.map(lambda outer: outer.map(lambda inner: inner + 1))))
        assert res[0]['o'] == [[2, 3], [4]]

        # chained mappers: the output of one map is the input of the next
        res = reload_tester.run_query(t.select(o=t.j.map(lambda x: x + 1).map(lambda x: x * 10)))
        assert res[0]['o'] == [20, -10, 40]

        # map composed with filter, in both orders
        res = reload_tester.run_query(t.select(o=t.j.map(lambda x: x + 1).filter(lambda x: x > 2)))
        assert res[0]['o'] == [4]
        res = reload_tester.run_query(t.select(o=t.j.filter(lambda x: x > 0).map(lambda x: x * 10)))
        assert res[0]['o'] == [10, 30]

        # map composed with sort
        res = reload_tester.run_query(t.select(o=t.j.map(lambda x: x * 2).sort()))
        assert res[0]['o'] == [-4, 2, 6]

        # the nested and chained compositions as stored computed columns (function form), exercising reload
        validate_update_status(t.add_computed_column(nested=pxtf.map(t.jj, lambda o: pxtf.map(o, lambda i: i + 1))), 1)
        validate_update_status(
            t.add_computed_column(chained=pxtf.map(pxtf.map(t.j, lambda x: x + 1), lambda x: x * 10)), 1
        )
        res = reload_tester.run_query(t.select(t.nested, t.chained))
        assert res[0]['nested'] == [[2, 3], [4]]
        assert res[0]['chained'] == [20, -10, 40]

        reload_tester.run_reload_test()

    def test_dicts(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        # top-level is dict
        _ = t.select(t.c6.f1)
        _ = _.show()
        print(_)
        # predicate on dict field
        _ = t.select(t.c6.f2 < 2).show()
        # _ = t[t.c6.f2].show()
        # _ = t[t.c6.f5].show()
        _ = t.select(t.c6.f6.f8).show()
        _ = t.select(cast(t.c6.f6.f8, pxt.Array[(4,), pxt.Float])).show()

        # top-level is array
        # _ = t[t.c7['*'].f1].show()
        # _ = t[t.c7['*'].f2].show()
        # _ = t.select(t.c7['*'].f5).show()
        _ = t.select(t.c7['*'].f6.f8).show()
        _ = t.select(t.c7[0].f6.f8).show()
        _ = t.select(t.c7[:2].f6.f8).show()
        _ = t.select(t.c7[::-1].f6.f8).show()
        _ = t.select(cast(t.c7['*'].f6.f8, pxt.Array[(2, 4), pxt.Float])).show()
        print(_)

    def test_arrays(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        t.add_computed_column(array_col=pxt.array([[t.c2, 1], [5, t.c2]]))

        def selection_equals(expr: Expr, expected: list[Any]) -> bool:
            actual = t.select(out=expr).order_by(t.c2).collect()['out']
            return all(np.array_equal(x, y) for x, y in zip(actual, expected))

        assert selection_equals(t.array_col, [np.array([[i, 1], [5, i]]) for i in range(100)])
        assert selection_equals(t.array_col[1], [np.array([5, i]) for i in range(100)])
        assert selection_equals(t.array_col[:, 0], [np.array([i, 5]) for i in range(100)])

        assert selection_equals(t.array_col[0, 1], [1] * 100)

        with pytest.raises(AttributeError, match=r'Invalid array indices\. An Array takes int indices'):
            t.array_col[1, 'string']

        with pytest.raises(AttributeError) as excinfo:
            t.array_col['a':'b']
        assert 'Invalid array indices' in str(excinfo.value)

        # a zero step is rejected here; numpy and slice.indices() would both raise ValueError on it
        with pytest.raises(AttributeError, match=r'Invalid array indices\. A slice step cannot be 0\.'):
            t.array_col[::0]

        with pytest.raises(AttributeError, match=r'Invalid array indices\. An Array takes int indices'):
            t.array_col[:: t.c2]

        with pytest.raises(AttributeError) as excinfo:
            t.array_col[0:2:0, 1]
        assert 'Invalid array indices' in str(excinfo.value)

    def test_array_index_type(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('test'),
            {
                # the middle dimension is a wildcard
                'arr': pxt.Array[(2, None, 3), np.float32],
                'strs': pxt.Array[(2,), np.str_],
                'unshaped': pxt.Array[np.float32],
            },
        )
        arr = np.arange(2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3)
        t.insert(arr=arr, strs=np.array(['a', 'b'], np.str_), unshaped=np.array([1.0, 2.0], np.float32))

        # an int index drops its dimension; a slice retains it; uncovered dimensions are retained. A slice of a
        # wildcard dimension stays a wildcard, because its length depends on the number of elements in that dimension.
        expected_types = [
            (t.arr[1], pxt.Array[(None, 3), np.float32]),
            (t.arr[0:1], pxt.Array[(1, None, 3), np.float32]),
            (t.arr[:, 1], pxt.Array[(2, 3), np.float32]),
            (t.arr[:, 1:], pxt.Array[(2, None, 3), np.float32]),
            (t.arr[1, ::2], pxt.Array[(None, 3), np.float32]),
            (t.arr[0, 1], pxt.Array[(3,), np.float32]),
            (t.arr[1, ::2, 0:2], pxt.Array[(None, 2), np.float32]),
            # an index that drops every dimension yields the array's scalar dtype
            (t.arr[0, 1, 2], pxt.Float),
            (t.arr[-1, -1, -1], pxt.Float),
            (t.strs[0], pxt.String),
        ]
        for expr, expected in expected_types:
            assert expr.col_type == ts.ColumnType.normalize_type(expected), expr

        # the declared shape of each result agrees with the shape of the value, with a wildcard matching any dimension
        row = t.select(*(expr for expr, _ in expected_types)).collect()[0]
        for (expr, _), val in zip(expected_types, row.values()):
            if not isinstance(expr.col_type, ts.ArrayType):
                continue
            declared_shape = expr.col_type.shape
            assert declared_shape is not None
            assert len(val.shape) == len(declared_shape), expr
            assert all(n is None or n == actual for n, actual in zip(declared_shape, val.shape)), expr

        # scalar results are converted to Python scalars, so that they conform to the scalar column type
        row = t.select(x=t.arr[0, 1, 2], y=t.arr[-1, -1, -1], s=t.strs[0], u=t.unshaped[0]).collect()[0]
        assert row == {'x': 5.0, 'y': 23.0, 's': 'a', 'u': 1.0}
        assert type(row['x']) is float
        assert type(row['s']) is str

        # the ndim of an unshaped array is unknown, so the index cannot be resolved to a scalar type
        assert t.unshaped[0].col_type == ts.ColumnType.normalize_type(pxt.Array[np.float32])

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT) as excinfo:
            _ = t.arr[0, 1, 2, 3]
        assert 'Too many indices' in str(excinfo.value)

        for bad_index in (2, -3, (0, 0, 3)):
            with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT) as excinfo:
                _ = t.arr[bad_index]
            assert 'out of bounds' in str(excinfo.value)

        # an int index of a wildcard dimension cannot be bounds-checked, and fails at evaluation time instead
        assert t.arr[0, 100].col_type == ts.ColumnType.normalize_type(pxt.Array[(3,), np.float32])
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as excinfo:
            _ = t.select(t.arr[0, 100]).collect()
        assert 'index 100 is out of bounds' in str(excinfo.value)

    def test_array_index_null(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'id': pxt.Int, 'arr': pxt.Array[(2, 3), np.float32] | None})
        arr = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], np.float32)
        t.insert([{'id': 0, 'arr': arr}, {'id': 1, 'arr': None}])
        t.add_computed_column(sliced=t.arr[0:1])
        t.add_computed_column(element=t.arr[0, 1])

        # indexing a null array yields null, for every index and for stored computed columns
        exprs_to_check = [t.arr[1], t.arr[0:1], t.arr[:, 0], t.arr[0, 1], t.sliced, t.element]
        assert all(e.col_type.nullable for e in exprs_to_check)
        query = t.order_by(t.id).select(*exprs_to_check)
        rows = reload_tester.run_query(query)
        assert list(rows[0].values()) == [
            pytest.approx(np.array([4.0, 5.0, 6.0])),
            pytest.approx(np.array([[1.0, 2.0, 3.0]])),
            pytest.approx(np.array([1.0, 4.0])),
            2.0,
            pytest.approx(np.array([[1.0, 2.0, 3.0]])),
            2.0,
        ]
        assert all(v is None for v in rows[1].values())

        reload_tester.run_reload_test()

    def test_in(self, test_tbl: pxt.Table, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = test_tbl
        user_cols = [t.c1, t.c1n, t.c2, t.c3, t.c4, t.c5, t.c6, t.c7]
        # list of literals
        rows = list(t.where(t.c2.isin([1, 2, 3])).select(*user_cols).collect())
        assert len(rows) == 3

        # list of literals with some incompatible values
        rows = list(t.where(t.c2.isin(['a', datetime.datetime.now(), 1, 2, 3])).select(*user_cols).collect())
        assert len(rows) == 3

        # set of literals
        rows = list(t.where(t.c2.isin({1, 2, 3})).select(*user_cols).collect())
        assert len(rows) == 3

        # dict of literals
        rows = list(t.where(t.c2.isin({1: 'a', 2: 'b', 3: 'c'})).select(*user_cols).collect())
        assert len(rows) == 3

        # json expr
        rows = list(t.where(t.c2.isin(t.c6.f5)).select(*user_cols).collect())
        assert len(rows) == 5

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as excinfo:
            # not a scalar
            _ = t.where(t.c6.isin([{'a': 1}, {'b': 2}])).collect()
        assert 'only supported for scalar types' in str(excinfo.value)

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT) as excinfo:
            # bad json path returns None
            _ = t.where(t.c2.isin(t.c7.badpath)).collect()
        assert 'must be an Iterable' in str(excinfo.value)

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT) as excinfo:
            # json path returns scalar
            _ = t.where(t.c2.isin(t.c6.f2)).collect()
        assert ', not 0' in str(excinfo.value)

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT) as excinfo:
            # not a scalar
            _ = t.where(t.c2.isin(t.c1)).collect()
        assert 'c1 has type String' in str(excinfo.value)

        status = t.add_computed_column(in_test=t.c2.isin([1, 2, 3]))
        assert status.num_excs == 0

        def inc_pk(rows: list[dict], offset: int) -> None:
            for r in rows:
                r['c2'] += offset

        inc_pk(rows, 1000)
        validate_update_status(t.insert(rows), len(rows))

        # still works after catalog reload
        reload_catalog()
        t = pxt.get_table(p('test_tbl'))
        inc_pk(rows, 1000)
        validate_update_status(t.insert(rows), len(rows))

    def test_astype(self, test_tbl: pxt.Table) -> None:
        t = test_tbl

        # Convert int to float
        validate_update_status(t.add_computed_column(c2_as_float=t.c2.astype(pxt.Float | None)))
        assert t.c2_as_float.col_type == ts.FloatType(nullable=False)
        data = t.select(t.c2, t.c2_as_float).collect()
        for row in data:
            assert isinstance(row['c2'], int)
            assert isinstance(row['c2_as_float'], float)
            assert row['c2'] == row['c2_as_float']

        # Compound expression
        validate_update_status(t.add_computed_column(compound_as_float=(t.c2 + 1).astype(pxt.Float | None)))
        assert t.compound_as_float.col_type == ts.FloatType(nullable=False)
        data = t.select(t.c2, t.compound_as_float).collect()
        for row in data:
            assert isinstance(row['compound_as_float'], float)
            assert row['c2'] + 1 == row['compound_as_float']

        # Type conversion error
        status = t.add_computed_column(c2_as_string=t.c2.astype(pxt.String | None), on_error='ignore')
        assert status.num_excs == t.count()
        errormsgs = t.select(out=t.c2_as_string.errormsg).collect()['out']
        assert all('Expected string, got int' in msg for msg in errormsgs), errormsgs

        # Convert a nullable column
        validate_update_status(t.add_column(c2n=pxt.Int | None))
        t.where(t.c2 % 2 == 0).update({'c2n': t.c2})  # set even values; keep odd values as None
        validate_update_status(t.add_computed_column(c2n_as_float=t.c2n.astype(pxt.Float | None)))
        assert t.c2n_as_float.col_type == ts.FloatType(nullable=True)

        # Cast nullable to required
        status = t.add_computed_column(c2n_as_req_float=t.c2n.astype(pxt.Float), on_error='ignore')
        assert t.c2n_as_req_float.col_type == ts.FloatType(nullable=False)
        assert status.num_excs == t.count() // 2  # Just the odd values should error out
        errormsgs = [msg for msg in t.select(out=t.c2n_as_req_float.errormsg).collect()['out'] if msg is not None]
        assert len(errormsgs) == t.count() // 2
        assert all('Expected non-None value' in msg for msg in errormsgs), errormsgs

        # Float to Int requires to_int()
        match = r'Use to_int\(\) to truncate toward zero'
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match=match):
            t.c3.astype(pxt.Int)
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match=match):
            t.c3.astype(pxt.Int | None)
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match=match):
            t.c3.floor().astype(pxt.Int)
        res = t.select(out=t.c3.floor().to_int()).order_by(t.c2).collect()['out']
        assert res == list(range(t.count()))
        assert all(type(val) is int for val in res)

        # Convert a Json field to Int
        res = t.select(out=t.c6.f2.astype(pxt.Int)).order_by(t.c2).collect()['out']
        assert res == list(range(t.count()))

    def test_astype_bool(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        assert t.c4.astype(pxt.Int).col_type == ts.IntType(nullable=False)

        res = (
            t.select(
                col=t.c4.astype(pxt.Int),
                pred=(t.c2 % 2 == 1).astype(pxt.Int),
                udf=_is_odd(t.c2).astype(pxt.Int),
                as_float=t.c4.astype(pxt.Float),
            )
            .order_by(t.c2)
            .collect()
        )
        expected = [i % 2 for i in range(t.count())]
        assert res['col'] == res['pred'] == res['udf'] == expected
        assert all(type(val) is int for val in res['col'] + res['pred'] + res['udf'])
        assert res['as_float'] == [float(val) for val in expected]

        assert t.select(n=pxtf.sum(t.c4.astype(pxt.Int))).collect()['n'] == [50]
        assert t.where(t.c4.astype(pxt.Int) == 1).count() == 50

        validate_update_status(t.add_column(c4n=pxt.Bool | None))
        t.where(t.c2 < 10).update({'c4n': t.c4})
        validate_update_status(t.add_computed_column(c4n_as_int=t.c4n.astype(pxt.Int | None)))
        assert t.c4n_as_int.col_type == ts.IntType(nullable=True)
        res = t.select(t.c4n_as_int).order_by(t.c2).limit(12).collect()
        assert res['c4n_as_int'] == [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, None, None]

        # Cast nullable to required
        status = t.add_computed_column(c4n_as_req_int=t.c4n.astype(pxt.Int), on_error='ignore')
        assert status.num_excs == t.count() - 10
        errormsgs = [msg for msg in t.select(out=t.c4n_as_req_int.errormsg).collect()['out'] if msg is not None]
        assert len(errormsgs) == t.count() - 10
        assert all('Expected non-None value' in msg for msg in errormsgs), errormsgs

    def test_format_expr(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        match = r'An f-string or str\.format\(\) on a Pixeltable expression produces one constant string'
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=match):
            _ = f'Hello {t.c1}'
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=match):
            _ = 'Hello {}'.format(t.c1)
        assert str(t.c2 + 1) == 'c2 + 1'

        # the forms the error message suggests
        res = (
            t.select(plus='Hello ' + t.c1, fmt=pxtf.string.format('Hello {0}', t.c1)).order_by(t.c2).limit(2).collect()
        )
        assert res['plus'] == res['fmt'] == ['Hello test string 0', 'Hello test string 1']

    @pytest.mark.db_roots('local', reason='resolves images from client-local filesystem paths the daemon cannot see')
    def test_astype_str_to_img(self, uses_db: None) -> None:
        img_files = get_image_files()
        img_files = sorted(img_files[:5])
        # store relative paths in the table
        parent_dir = Path(img_files[0]).parent
        assert all(parent_dir == Path(img_file).parent for img_file in img_files)
        t = pxt.create_table('astype_test', {'rel_path': pxt.String | None})
        validate_update_status(t.insert({'rel_path': Path(f).name} for f in img_files), expected_rows=len(img_files))

        # create a computed image column constructed from the relative paths
        import pixeltable.functions as pxtf

        validate_update_status(
            t.add_computed_column(
                img=pxtf.string.format('{0}/{1}', str(parent_dir), t.rel_path).astype(pxt.Image | None), stored=True
            )
        )
        loaded_imgs = t.select(t.img).order_by(t.rel_path).collect()['img']
        orig_imgs = [PIL.Image.open(f) for f in img_files]
        for orig_img, retrieved_img in zip(orig_imgs, loaded_imgs, strict=True):
            assert np.array_equal(np.array(orig_img), np.array(retrieved_img))

        # the same for a select list item
        loaded_imgs = (
            t.select(img=pxtf.string.format('{0}/{1}', str(parent_dir), t.rel_path).astype(pxt.Image | None))
            .order_by(t.rel_path)
            .collect()['img']
        )
        for orig_img, retrieved_img in zip(orig_imgs, loaded_imgs, strict=True):
            assert np.array_equal(np.array(orig_img), np.array(retrieved_img))

    def test_astype_str_to_img_data_url(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('astype_test'), {'url': pxt.String | None})
        t.add_computed_column(img=t.url.astype(pxt.Image | None))
        images = get_image_files(include_bad_image=True)[:5]  # bad image is at idx 0
        url_encoded_images = []
        for img in images:
            with open(img, 'rb') as fp:
                b64_img = base64.b64encode(fp.read()).decode()
                url_encoded_images.append(f'data:image/jpeg;base64,{b64_img}')

        status = t.insert({'url': url} for url in url_encoded_images[1:])
        validate_update_status(status, expected_rows=4)

        loaded_imgs = t.select(t.img).head(4)['img']
        for image_file, retrieved_img in zip(images[1:], loaded_imgs):
            orig_img = PIL.Image.open(image_file)
            orig_img.load()
            assert orig_img.size == retrieved_img.size

        # Try inserting a non-image
        with pxt_raises(
            pxt.ErrorCode.INVALID_DATA_FORMAT,
            match='data URL could not be decoded into a valid image: data:text/plain,Hello there.',
        ):
            t.insert(url='data:text/plain,Hello there.')

        # Try inserting a bad image
        with pxt_raises(
            pxt.ErrorCode.INVALID_DATA_FORMAT,
            match='data URL could not be decoded into a valid image: data:image/jpeg;base64',
        ):
            t.insert(url=url_encoded_images[0])

    def test_apply(self, test_tbl: pxt.Table) -> None:
        t = test_tbl

        # For each column c1, ..., c5, apply str() and check that each row is correctly converted
        # (For c1 this is the no-op string-to-string conversion)
        for col_id in range(1, 6):
            col_name = f'c{col_id}'
            data = t.select(orig=t[col_name], as_str=t[col_name].apply(str)).collect()
            assert all(row['as_str'] == str(row['orig']) for row in data)

        # Test a compound expression with apply
        data = t.select(c2=t.c2, plus_1_str=(t.c2 + 1).apply(str)).collect()
        assert all(row['plus_1_str'] == str(row['c2'] + 1) for row in data)

        # For columns c6, c7, use json.dumps and json.loads to emit and parse JSON <-> str
        for col_id in range(6, 8):
            col_name = f'c{col_id}'
            data = t.select(
                orig=t[col_name],
                as_str=t[col_name].apply(json.dumps),
                back_to_json=t[col_name].apply(json.dumps).apply(json.loads),
            ).collect()
            assert all(row['as_str'] == json.dumps(row['orig']) for row in data)
            assert all(row['back_to_json'] == row['orig'] for row in data)

        # apply() creates a function without a fully-qualified path, which can't be used in a computed column
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r"Computed column 'c1_str' uses `str\(\)`, which has no module path that Pixeltable can import",
            guide='udfs',
        ):
            t.add_computed_column(c1_str=t.c1.apply(str))

        def f1(x):  # type: ignore[no-untyped-def]
            return str(x)

        # Now test that a function without a return type throws an exception ...
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, guide='udfs') as exc_info:
            t.c2.apply(f1)
        assert 'Column type of `f1` cannot be inferred.' in str(exc_info.value)

        # ... but works if the type is specified explicitly.
        data = t.select(c2=t.c2, v=t.c2.apply(f1, col_type=pxt.String)).collect()
        assert all(row['v'] == str(row['c2']) for row in data)

        # Test that the return type of a function can be successfully inferred.
        def f2(x) -> str:  # type: ignore[no-untyped-def]
            return str(x)

        data = t.select(c2=t.c2, v=t.c2.apply(f2)).collect()
        assert all(row['v'] == str(row['c2']) for row in data)

        # Test various validation failures.

        def f3(x, y) -> str:  # type: ignore[no-untyped-def]
            return f'{x}{y}'

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            t.c2.apply(f3)  # Too many required parameters
        assert str(exc_info.value) == 'Function `f3` has multiple required parameters.'

        def f4() -> str:
            return 'pixeltable'

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            t.c2.apply(f4)  # No positional parameters
        assert str(exc_info.value) == 'Function `f4` has no positional parameters.'

        def f5(**kwargs: Any) -> str:
            return ''

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            t.c2.apply(f5)  # No positional parameters
        assert str(exc_info.value) == 'Function `f5` has no positional parameters.'

        # Ensure these varargs signatures are acceptable

        def f6(x, **kwargs: Any) -> str:  # type: ignore[no-untyped-def]
            return x

        t.c2.apply(f6)

        def f7(x, *args: Any) -> str:  # type: ignore[no-untyped-def]
            return x

        t.c2.apply(f7)

        def f8(*args: Any) -> str:
            return ''

        t.c2.apply(f8)

    def test_varargs_none(self, db_root: DatabaseRoot) -> None:
        """A None argument in *args reaches the UDF."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'a': pxt.String, 'b': pxt.String | None})
        t.insert([{'a': 'x', 'b': None}, {'a': 'y', 'b': 'z'}])
        # _join_parts(sep, *parts): *parts receives (t.b, t.a, t.b), which is (None, 'x', None) in the first row
        res = t.order_by(t.a).select(joined=_join_parts('-', t.b, t.a, t.b)).collect()
        assert res['joined'] == ['x', 'z-y-z']

    def test_nonmodule_function_errors(self, db_root: DatabaseRoot) -> None:
        # a function without a fully-qualified path (from apply() or defined in a notebook) can only be stored as a
        # pickled body; every persistence site must reject it with a clear message
        p = db_root.make_catalog_path
        t = pxt.create_table(p('base'), {'c2': pxt.Int | None, 's': pxt.String | None})
        t.insert([{'c2': i, 's': str(i)} for i in range(10)])
        match = r'has no module path that Pixeltable can import'

        # computed column
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=match, guide='udfs'):
            t.add_computed_column(bad=t.c2.apply(lambda x: x + 1, col_type=pxt.Int))

        # view filter
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=match, guide='udfs'):
            pxt.create_view(p('vfilter'), t.where(t.c2.apply(lambda x: x > 1, col_type=pxt.Bool)))

        # stratified sampling in a snapshot view
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=match, guide='udfs'):
            pxt.create_view(
                p('vsample'),
                t.sample(fraction=0.5, stratify_by=[t.c2.apply(lambda x: x % 2, col_type=pxt.Int)]),
                is_snapshot=True,
            )

        # embedding index (_force_stored stands in for a notebook-defined embedding)
        @pxt.udf(_force_stored=True)
        def local_embed(s: str) -> pxt.Array[(4,), pxt.Float]:
            return np.ones(4, dtype=np.float32)

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=match, guide='udfs'):
            t.add_embedding_index('s', string_embed=local_embed)

    def test_select_list(self, img_tbl: pxt.Table) -> None:
        t = img_tbl
        result = t.select(t.img).show(n=100)
        _ = result._repr_html_()
        query = t.select(t.img, t.img.rotate(60))
        _ = query.show(n=100)._repr_html_()

        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION, match=r'img\.rotate is the method rotate\(\); call it to get a value'
        ):
            _ = t.select(t.img.rotate)

    def test_img_members(self, img_tbl: pxt.Table) -> None:
        t = img_tbl
        # make sure the limit is applied in Python, not in the SELECT
        result = t.where(t.img.height > 200).select(t.img).show(n=3)
        assert len(result) == 3
        result = t.select(t.img.crop((10, 10, 60, 60))).show(n=100)
        result = t.select(t.img.crop((10, 10, 60, 60)).resize((100, 100))).show(n=100)
        result = t.select(t.img.crop((10, 10, 60, 60)).resize((100, 100)).convert('L')).show(n=100)
        result = t.select(t.img.getextrema()).show(n=100)
        result = t.select(t.img, t.img.height, t.img.rotate(90)).show(n=100)
        _ = result._repr_html_()

    def test_ext_imgs(self, db_root: DatabaseRoot, sample_file_server: SampleFileServer) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('img_test'), {'name': pxt.String, 'img': pxt.Image})
        images = [
            (name, sample_file_server.url(f'docs/resources/images/{name}', db_root))
            for name in (
                '000000000030.jpg',
                '000000000034.jpg',
                '000000000042.jpg',
                '000000000049.jpg',
                '000000000057.jpg',
                '000000000061.jpg',
                '000000000063.jpg',
                '000000000064.jpg',
                '000000000069.jpg',
                '000000000071.jpg',
            )
        ]
        t.insert({'name': name, 'img': url} for name, url in images)
        res = t.where(t.img.width < 600).order_by(t.name).collect()
        assert res['name'] == ['000000000049.jpg', '000000000064.jpg']

    def test_img_exprs(self, img_tbl: pxt.Table) -> None:
        t = img_tbl
        _ = t.where(t.img.width < 600).collect()
        _ = (t.img.entropy() > 1) & (t.split == 'train')
        _ = (t.img.entropy() > 1) & (t.split == 'train') & (t.split == 'val')
        _ = (t.split == 'train') & (t.img.entropy() > 1) & (t.split == 'val') & (t.img.entropy() < 0)
        result = t.where((t.split == 'train') & (t.category == 'n03445777')).select(t.img).show()
        print(result)
        result = t.where(t.img.width > 1).show()
        print(result)
        result = t.where((t.split == 'val') & (t.img.entropy() > 1) & (t.category == 'n03445777')).show()
        print(result)
        result = (
            t.where((t.split == 'train') & (t.img.entropy() > 1) & (t.split == 'val') & (t.img.entropy() < 0))
            .select(t.img, t.split)
            .show()
        )
        print(result)

    def test_similarity(self, img_tbl: pxt.Table, indexed_img_tbl: pxt.Table, multi_idx_img_tbl: pxt.Table) -> None:
        t = img_tbl
        probe = t.select(t.img).show(1)
        img = probe[0, 0]

        with pytest.raises(AttributeError):
            _ = t.select(t.img.nearest(img)).show(10)
        with pytest.raises(AttributeError):
            _ = t.select(t.img.nearest('musical instrument')).show(10)

        t1 = indexed_img_tbl
        # for a table with a single embedding index, whether we
        # specify the index or not, the similarity expression
        # would use that index. So these exressions should be equivalent.
        sim1 = t1.img.similarity(string='red truck')
        sim2 = t1.img.similarity(string='red truck', idx='img_idx0')
        assert sim1._expr_id == sim2._expr_id
        assert sim1.serialize() == sim2.serialize()

        # Test repr
        assert repr(sim1) == "img.similarity('red truck', 'img_idx0')"
        assert repr(sim2) == "img.similarity('red truck', 'img_idx0')"

        # Deprecated pattern; verify it still gives the same results
        with pytest.warns(
            DeprecationWarning, match=r'Use of similarity\(\) without specifying an explicit modality is deprecated'
        ):
            sim1 = t1.img.similarity('red truck')
            sim2 = t1.img.similarity('red truck', idx='img_idx0')
            assert sim1._expr_id == sim2._expr_id
            assert sim1.serialize() == sim2.serialize()

        t2 = multi_idx_img_tbl
        # for a table with multiple embedding indexes, the index
        # to use must be specified to the similarity expression.
        # So similarity expressions using different indexes should differ.
        sim1 = t2.img.similarity(string='red truck', idx='img_idx1')
        sim2 = t2.img.similarity(string='red truck', idx='img_idx2')
        assert sim1._expr_id != sim2._expr_id
        assert sim1.serialize() != sim2.serialize()

        # Test repr
        assert repr(sim1) == "img.similarity('red truck', 'img_idx1')"
        assert repr(sim2) == "img.similarity('red truck', 'img_idx2')"

    @pytest.mark.db_roots('local', reason='TODO: convert')
    def test_ids(
        self, test_tbl_exprs: list[exprs.Expr], img_tbl_exprs: list[exprs.Expr], multi_img_tbl_exprs: list[exprs.Expr]
    ) -> None:
        skip_test_if_not_installed('transformers')
        d: dict[int, exprs.Expr] = {}
        for e in test_tbl_exprs + img_tbl_exprs + multi_img_tbl_exprs:
            assert e._expr_id is not None
            d[e._expr_id] = e
        assert len(d) == len(test_tbl_exprs) + len(img_tbl_exprs) + len(multi_img_tbl_exprs)

    @pytest.mark.db_roots('local', reason='TODO: convert')
    def test_serialization(
        self, test_tbl_exprs: list[exprs.Expr], img_tbl_exprs: list[exprs.Expr], multi_img_tbl_exprs: list[exprs.Expr]
    ) -> None:
        """Test as_dict()/from_dict() (via serialize()/deserialize()) for all exprs."""
        skip_test_if_not_installed('transformers')

        for e in test_tbl_exprs + img_tbl_exprs + multi_img_tbl_exprs:
            e_serialized = e.serialize()
            e_deserialized = Expr.deserialize(e_serialized)
            assert e.equals(e_deserialized)

    def test_kwarg_order_after_reload(self, db_root: DatabaseRoot) -> None:
        """A FunctionCall's kwargs are stored as a jsonb object, whose key order Postgres does not preserve."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'x': pxt.Int | None})
        expr = _kwarg_order_udf(t.x, gamma_delta=3, b=2, alpha=1)
        t.add_computed_column(y=expr)
        expected = '_kwarg_order_udf(x, gamma_delta=3, b=2, alpha=1)'
        assert t.get_metadata()['columns']['y']['computed_with'] == expected

        reload_catalog()
        t = pxt.get_table(p('test'))
        assert t.get_metadata()['columns']['y']['computed_with'] == expected

    def test_dict_literal_key_order_after_reload(self, db_root: DatabaseRoot) -> None:
        """A Literal's dict value is stored as a jsonb object, whose key order Postgres does not preserve."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'x': pxt.Int | None})
        # the list under 'aaa' has no column references, so it becomes a Literal
        t.add_computed_column(dumped=pxtf.json.dumps({'zzz': t.x, 'aaa': [{'yy': 1, 'b': {'long_key': 2, 'k': 3}}]}))
        expected = "dumps({'zzz': x, 'aaa': [{'yy': 1, 'b': {'long_key': 2, 'k': 3}}]})"
        assert t.get_metadata()['columns']['dumped']['computed_with'] == expected
        t.insert(x=1)

        reload_catalog()
        t = pxt.get_table(p('test'))
        assert t.get_metadata()['columns']['dumped']['computed_with'] == expected
        t.insert(x=2)
        assert t.order_by(t.x).collect()['dumped'] == [
            '{"zzz": 1, "aaa": [{"yy": 1, "b": {"long_key": 2, "k": 3}}]}',
            '{"zzz": 2, "aaa": [{"yy": 1, "b": {"long_key": 2, "k": 3}}]}',
        ]

    def test_dict_literal_key_order_in_tuple(self) -> None:
        """A dict nested in a tuple keeps its key order through as_dict() and from_dict()."""
        lit = Literal({'zzz': (1, {'yy': 1, 'b': 2}), 'aaa': {'long_key': 1, 'k': 2}})
        assert json.dumps(Literal.from_dict(lit.as_dict()).val) == json.dumps(lit.val)

    @pytest.mark.db_roots('local', reason='TODO: convert')
    def test_print(
        self, test_tbl_exprs: list[exprs.Expr], img_tbl_exprs: list[exprs.Expr], multi_img_tbl_exprs: list[exprs.Expr]
    ) -> None:
        skip_test_if_not_installed('transformers')
        _ = pxt.func.FunctionRegistry.get().module_fns
        for e in test_tbl_exprs + img_tbl_exprs + multi_img_tbl_exprs:
            _ = str(e)
            print(_)

    def test_subexprs(self, img_tbl: pxt.Table) -> None:
        t = img_tbl
        e = t.img
        subexprs = list(e.subexprs())
        assert len(subexprs) == 1
        e = t.img.rotate(90).resize((224, 224))
        subexprs = list(e.subexprs())
        assert len(subexprs) == 5
        subexprs = list(e.subexprs(expr_class=ColumnRef))
        assert len(subexprs) == 1
        assert t.img.equals(subexprs[0])

    def test_window_fns(self, test_tbl: pxt.Table, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = test_tbl
        _ = t.select(pxtf.sum(t.c2, group_by=t.c4, order_by=t.c3)).show(100)

        # conflicting ordering requirements
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Compute them in separate queries', guide='queries'):
            _ = t.select(
                pxtf.sum(t.c2, group_by=t.c4, order_by=t.c3), pxtf.sum(t.c2, group_by=t.c3, order_by=t.c4)
            ).show(100)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, guide='queries'):
            _ = t.select(
                pxtf.sum(t.c2, group_by=t.c4, order_by=t.c3), pxtf.sum(t.c2, group_by=t.c3, order_by=t.c4)
            ).show(100)

        for asc, ordering in ((True, 'c2'), (False, 'c2 descending')):
            match = f'sorts the rows by {ordering}, but .* needs them sorted by c4, c3'
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=match, guide='queries'):
                _ = t.select(pxtf.sum(t.c2, group_by=t.c4, order_by=t.c3)).order_by(t.c2, asc=asc).collect()

        # backfill works
        t.add_computed_column(c9=pxtf.sum(t.c2, group_by=t.c4, order_by=t.c3))

        # ordering conflict between frame extraction and window fn
        base_t = pxt.create_table(p('videos'), {'video': pxt.Video | None, 'c2': pxt.Int | None})
        v = pxt.create_view(p('frame_view'), base_t, iterator=legacy_frame_iterator(base_t.video))
        # compatible ordering
        _ = v.select(v.frame, pxtf.sum(v.frame_idx, group_by=base_t, order_by=v.pos)).show(100)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION):
            # incompatible ordering
            _ = v.select(v.frame, pxtf.sum(v.c2, order_by=base_t, group_by=v.pos)).show(100)

        schema: dict[str, Any] = {'c2': pxt.Int | None, 'c3': pxt.Float | None, 'c4': pxt.Bool | None}
        new_t = pxt.create_table(p('insert_test'), schema)
        new_t.add_computed_column(c2_sum=pxtf.sum(new_t.c2, group_by=new_t.c4, order_by=new_t.c3))
        rows = list(t.select(t.c2, t.c4, t.c3).collect())
        new_t.insert(rows)
        _ = new_t.collect()

    def test_window_fns_without_order_by(self, db_root: DatabaseRoot) -> None:
        t = pxt.create_table(
            db_root.make_catalog_path('win'), {'id': pxt.Int, 'key': pxt.String | None, 'v': pxt.Int | None}
        )
        t.insert(
            [
                {'id': 1, 'key': 'a', 'v': 9},
                {'id': 2, 'key': 'a', 'v': None},
                {'id': 3, 'key': 'b', 'v': 7},
                {'id': 4, 'key': 'a', 'v': 5},
                {'id': 5, 'key': None, 'v': 4},
                {'id': 6, 'key': None, 'v': 2},
            ]
        )
        group_min = pxtf.min(t.v, group_by=t.key)
        expected_min = {1: 5, 2: 5, 3: 7, 4: 5, 5: 2, 6: 2}

        res = t.select(
            t.id,
            m=group_min,
            m_plus_one=group_min + 1,
            group_max=pxtf.max(t.v, group_by=t.key),
            group_sum=pxtf.sum(t.v, group_by=t.key),
            group_count=pxtf.count(t.v, group_by=t.key),
            running_sum=pxtf.sum(t.v, group_by=t.key, order_by=t.id),
            running_sum_of_min=pxtf.sum(group_min, group_by=t.key, order_by=t.id),
        ).collect()
        actual = sorted(
            (
                row['id'],
                row['m'],
                row['m_plus_one'],
                row['group_max'],
                row['group_sum'],
                row['group_count'],
                row['running_sum'],
                row['running_sum_of_min'],
            )
            for row in res
        )
        assert actual == [
            (1, 5, 6, 9, 14, 2, 9, 5),
            (2, 5, 6, 9, 14, 2, 9, 10),
            (3, 7, 8, 7, 7, 1, 7, 7),
            (4, 5, 6, 9, 14, 2, 14, 15),
            (5, 2, 3, 4, 6, 2, 4, 2),
            (6, 2, 3, 4, 6, 2, 6, 4),
        ]

        res = t.select(t.id, m=group_min).limit(2, offset=3).collect()
        assert len(res) == 2
        assert all(row['m'] == expected_min[row['id']] for row in res)

        res = t.select(t.id, m=group_min).head(3)
        assert [(row['id'], row['m']) for row in res] == [(i, expected_min[i]) for i in (1, 2, 3)]
        res = t.select(t.id, m=group_min).tail(2)
        assert [(row['id'], row['m']) for row in res] == [(i, expected_min[i]) for i in (5, 6)]
        res = t.select(t.id, m=group_min).order_by(group_min, asc=False).order_by(t.id).collect()
        assert [row['id'] for row in res] == [3, 1, 2, 4, 5, 6]
        res = t.select(t.id).order_by(group_min).order_by(t.id).collect()
        assert [row['id'] for row in res] == [5, 6, 1, 2, 4, 3]

        res = t.select(t.id, m=group_min, m_by_id=pxtf.min(t.v, group_by=t.id)).collect()
        assert sorted((row['id'], row['m'], row['m_by_id']) for row in res) == [
            (1, 5, 9),
            (2, 5, None),
            (3, 7, 7),
            (4, 5, 5),
            (5, 2, 4),
            (6, 2, 2),
        ]

        res = t.where(t.id != 4).select(t.id, m=group_min).collect()
        assert sorted((row['id'], row['m']) for row in res) == [(1, 9), (2, 9), (3, 7), (5, 2), (6, 2)]
        res = t.where(t.id > 100).select(t.id, m=group_min).collect()
        assert len(res) == 0

        t2 = pxt.create_table(db_root.make_catalog_path('win2'), {'id': pxt.Int, 'w': pxt.Int})
        t2.insert([{'id': 1, 'w': 10}, {'id': 1, 'w': 20}, {'id': 3, 'w': 30}])
        res = t.join(t2, on=t.id).select(t.id, t2.w, n=pxtf.count(t2.w, group_by=t.key)).collect()
        assert sorted((row['id'], row['w'], row['n']) for row in res) == [(1, 10, 2), (1, 20, 2), (3, 30, 1)]

        v = pxt.create_view(db_root.make_catalog_path('win_view'), t.where(t.id != 4))
        res = v.select(v.id, m=pxtf.min(v.v, group_by=v.key)).collect()
        assert sorted((row['id'], row['m']) for row in res) == [(1, 9), (2, 9), (3, 7), (5, 2), (6, 2)]
        snap = pxt.create_snapshot(db_root.make_catalog_path('win_snap'), t)
        t.insert([{'id': 7, 'key': 'a', 'v': 1}])
        res = snap.select(snap.id, m=pxtf.min(snap.v, group_by=snap.key)).collect()
        assert sorted((row['id'], row['m']) for row in res) == sorted(expected_min.items())

    def test_window_fns_errors(self, db_root: DatabaseRoot) -> None:
        t = pxt.create_table(
            db_root.make_catalog_path('win'), {'id': pxt.Int, 'key': pxt.String, 'v': pxt.Int, 'flag': pxt.Bool}
        )
        t.insert(
            [
                {'id': 1, 'key': 'a', 'v': 5, 'flag': True},
                {'id': 2, 'key': 'a', 'v': 3, 'flag': False},
                {'id': 3, 'key': 'b', 'v': 7, 'flag': True},
                {'id': 4, 'key': 'a', 'v': 9, 'flag': False},
                {'id': 5, 'key': 'a', 'v': 1, 'flag': True},
            ]
        )
        group_min = pxtf.min(t.v, group_by=t.key)

        where_match = r'where\(\) cannot contain window functions'
        for window_fn in (group_min, pxtf.count(t.id, group_by=t.key, order_by=t.v), pxtf.sum(t.v, order_by=t.id)):
            with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=where_match, guide='queries'):
                _ = t.where(window_fn > 1).select(t.id).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=where_match, guide='queries'):
            _ = t.where((group_min > 1) & (t.v > 0)).select(t.id).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=where_match, guide='queries'):
            t.delete(where=group_min > 1)

        t2 = pxt.create_table(db_root.make_catalog_path('win2'), {'id': pxt.Int})
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION, match=r'join\(\) `on=` cannot contain window functions', guide='queries'
        ):
            _ = t.join(t2, on=t.id == group_min).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match='Grouping expression contains aggregate function'):
            _ = t.group_by(group_min).select(t.key).collect()

        sql_match = 'Window function without order_by needs to be expressible in SQL'
        for window_fn in (
            self.window_agg(t.v, group_by=t.key),
            pxtf.sum(_add_one(t.v), group_by=t.key),
            pxtf.min(t.v, group_by=_is_odd(t.id)),
            pxtf.min(t.v - group_min, group_by=t.key),
            pxtf.min(t.v - pxtf.sum(t.v, group_by=t.key, order_by=t.id), group_by=t.key),
        ):
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=sql_match, guide='queries'):
                _ = t.select(window_fn).collect()
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'min\(\) has no SQL translation for arguments of type `Bool`',
            guide='queries',
        ):
            _ = t.select(pxtf.min(t.flag, group_by=t.key)).collect()

        group_by_match = r'not supported in group_by\(\) or aggregate queries'
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=group_by_match, guide='queries'):
            _ = t.group_by(t.key).select(t.key, m=group_min).collect()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=group_by_match, guide='queries'):
            _ = t.select(s=pxtf.sum(group_min)).collect()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=group_by_match, guide='queries'):
            _ = t.group_by(t.key).select(t.key, m=pxtf.sum(_add_one(t.v), group_by=t.key)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match='Grouping expression contains aggregate function'):
            _ = t.select(t.key, m=group_min).distinct().collect()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'not supported with sample\(\)', guide='queries'):
            _ = t.select(t.id, m=group_min).sample(n=2).collect()
        where_filter_match = r'not supported with this where\(\) condition'
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=f'{where_filter_match}.*Add the condition as a stored computed column',
            guide='queries',
        ):
            _ = t.where(_is_odd(t.id)).select(t.id, m=group_min).collect()
        snap = pxt.create_snapshot(db_root.make_catalog_path('win_snap'), t)
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=f'{where_filter_match}.*filter the collected rows',
            guide='queries',
        ):
            _ = snap.where(_is_odd(snap.id)).select(snap.id, m=pxtf.min(snap.v, group_by=snap.key)).collect()
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match='window functions without order_by are not supported in computed columns',
            guide='queries',
        ):
            t.add_computed_column(m=group_min)
        update_match = r'update\(\) values cannot contain window functions without order_by'
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=update_match, guide='queries'):
            t.update({'v': group_min}, where=t.id > 2)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=update_match, guide='queries'):
            t.where(t.id > 2).update({'v': group_min + 1})
        assert t.order_by(t.id).select(t.v).collect()['v'] == [5, 3, 7, 9, 1]

    def test_make_list(self, test_tbl: pxt.Table) -> None:
        t = test_tbl

        # create a json column with an InlineDict; the type will have a type spec
        t.add_computed_column(json_col={'a': t.c1, 'b': t.c2})
        res = t.select(out=pxtf.json.make_list(t.json_col)).collect()
        assert len(res) == 1
        val = res[0]['out']
        assert len(val) == t.count()
        res2 = t.select(t.json_col).collect()['json_col']
        # need to use frozensets because dicts are not hashable
        assert {frozenset(d.items()) for d in val} == {frozenset(d.items()) for d in res2}

    def test_json_dumps(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        t.add_computed_column(json_col={'a': t.c1, 'b': t.c2})

        # Test normal execution (should use SQL translation via to_sql())
        res = t.select(t.json_col, dumped=pxtf.json.dumps(t.json_col)).collect()
        assert all(json.loads(res['dumped'][i]) == res['json_col'][i] for i in range(len(res)))

        # Test forced Python execution
        res = t.select(
            t.json_col, dumped_py=pxtf.json.dumps(t.json_col.apply(lambda x: x, col_type=pxt.Json))
        ).collect()
        assert all(json.loads(res['dumped_py'][i]) == res['json_col'][i] for i in range(len(res)))

    def test_agg(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = create_scalars_tbl(1000, path=p('scalars_tbl'), is_data_versioned=is_data_versioned)
        df = t.select().collect().to_pandas()

        def series_to_list(series: pd.Series) -> list[int | None]:
            return [int(x) if pd.notna(x) else None for x in series]

        int_sum: Expr = pxtf.sum(t.c_int)
        _ = t.group_by(t.c_int).select(t.c_int, two=2).collect()
        _ = t.group_by(t.c_int).select(t.c_int).collect()
        _ = t.group_by(t.c_int).select(t.c_int, out=int_sum).order_by(int_sum, asc=False).limit(5).collect()

        # selecting a subset of the grouping exprs doesn't change the cardinality of the result
        r1 = t.group_by(t.c_bool, t.c_string).select(t.c_bool, t.c_string).collect()
        r2 = t.group_by(t.c_bool, t.c_string).select(t.c_string).collect()
        assert len(r1) == len(r2)

        r3 = t.group_by(t.c_bool, t.c_string).select(t.c_bool, two='2').collect()
        assert len(r1) == len(r3)

        r4 = t.group_by(t.c_bool, t.c_string).select(two='2').collect()
        assert len(r1) == len(r4)

        # an output derived from a grouping expr is computed from the grouped value
        grouped = t.where(t.c_int != None).group_by(t.c_int)
        for i, res in enumerate(
            (
                grouped.select(t.c_int, succ=t.c_int + 1, out=int_sum).order_by(t.c_int).collect(),
                grouped.select(t.c_int, succ=t.c_int + 1, out=pxtf.sum(_add_one(t.c_int))).order_by(t.c_int).collect(),
                grouped.select(t.c_int, succ=t.c_int + 1).order_by(t.c_int).collect(),
            )
        ):
            assert len(res) > 0, i
            assert res['succ'] == [x + 1 for x in res['c_int']], i

        # we correctly apply a limit to the agg output
        r5 = t.group_by(t.c_bool).select(s=pxtf.sum(t.c_int)).collect()['s']
        r6 = (
            t.group_by(t.c_bool)
            .select(s=pxtf.sum(t.c_int.apply(lambda x: x, col_type=pxt.Int)))
            .limit(3)
            .collect()['s']
        )
        assert set(r5) == set(r6)

        for pxt_fn, pd_fn in [
            (pxtf.sum, 'sum'),
            (pxtf.mean, 'mean'),
            (pxtf.min, 'min'),
            (pxtf.max, 'max'),
            (pxtf.count, 'count'),
        ]:
            pxt_sql_result = t.group_by(t.c_int).select(out=pxt_fn(t.c_int)).order_by(t.c_int).collect()
            pxt_py_result = (
                t.group_by(t.c_int)
                # apply(): force execution in Python
                .select(out=pxt_fn(t.c_int.apply(lambda x: x, col_type=t.c_int.col_type)))
                .order_by(t.c_int)
                .collect()
            )
            pd_result = (
                df.groupby('c_int', dropna=False)
                .agg(out=('c_int', pd_fn))
                .reset_index()
                .sort_values('c_int', na_position='last')
            )
            if pd_fn != 'sum':
                # pandas doesn't return NaN for sum of NaNs
                assert pxt_sql_result['out'] == series_to_list(pd_result['out']), pd_fn
            assert pxt_py_result['out'] == pxt_sql_result['out'], pd_fn

        # agg with order-by is currently not supported on the Python path
        for pxt_fn, pd_fn in [(pxtf.mean, 'mean'), (pxtf.min, 'min'), (pxtf.max, 'max'), (pxtf.count, 'count')]:
            int_agg = pxt_fn(t.c_int)
            pxt_sql_result = (
                t.where(t.c_int != None)
                .group_by(t.c_int)
                .select(out=int_agg)
                .order_by(int_agg, asc=False)
                .limit(5)
                .collect()
            )
            pd_result = (
                df.groupby('c_int')
                .agg(out=('c_int', pd_fn))
                .nlargest(5, 'out')
                .reset_index()
                .sort_values('out', ascending=False)
            )
            assert pxt_sql_result['out'] == series_to_list(pd_result['out']), pd_fn

        # sum()
        pxt_sql_result = (
            t.where(t.c_int != None).group_by(t.c_int).select(out=pxtf.sum(t.c_int)).order_by(t.c_int).collect()
        )
        pd_result = df.groupby('c_int', dropna=True).agg(out=('c_int', 'sum')).reset_index().sort_values('c_int')
        assert pxt_sql_result['out'] == series_to_list(pd_result['out'])

    def test_agg_multiple_batches(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        num_rows, num_groups = 2600, 1300
        t = pxt.create_table(p('src'), {'id': pxt.Int, 'grp': pxt.Int})
        t.insert({'id': i, 'grp': i % num_groups} for i in range(num_rows))

        status = t.insert(t.order_by(t.id).select(t.id, t.grp))
        assert status.num_rows == num_rows
        expected = sorted([(i, i % num_groups) for i in range(num_rows)] * 2)
        assert sorted(tuple(row.values()) for row in t.select(t.id, t.grp).collect()) == expected

        agg = pxt.create_table(p('agg'), {'grp': pxt.Int, 'n': pxt.Int})
        status = agg.insert(t.group_by(t.grp).select(t.grp, n=pxtf.count(t.id)))
        assert status.num_rows == num_groups
        assert sorted(tuple(row.values()) for row in agg.select(agg.grp, agg.n).collect()) == [
            (grp, 4) for grp in range(num_groups)
        ]

    def test_agg_errors(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        from pixeltable.functions import count, sum

        # check that aggregates don't show up in the wrong places
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=r'where\(\) cannot contain aggregate functions'):
            # aggregate in where clause
            _ = t.group_by(t.c2 % 2).where(sum(t.c2) > 0).select(sum(t.c2)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION):
            # aggregate in group_by clause
            _ = t.group_by(sum(t.c2)).select(sum(t.c2)).collect()
        # mixing aggregates and non-aggregates
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION,
            match=r'mixes aggregate with non-aggregate: .*\. Each column outside an aggregate must be in group_by\(\)',
        ):
            _ = t.group_by(t.c2 % 2).select(sum(t.c2) + t.c2).collect()
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION,
            match=r'mixes aggregate with non-aggregate: .*\. Compute the aggregate in its own query',
        ):
            _ = t.select(share=t.c2 / sum(t.c2)).collect()
        total = t.select(s=sum(t.c2)).collect()[0]['s']
        res = t.select(share=t.c2 / total).collect()
        assert res['share'] == pytest.approx([row['c2'] / total for row in t.select(t.c2).collect()])
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION):
            # nested aggregates
            _ = t.group_by(t.c2 % 2).select(sum(count(t.c2))).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=r'c1\.upper is the method upper\(\)'):
            # uncalled method in group_by clause
            _ = t.group_by(t.c1.upper).select(count(t.c2)).collect()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="missing a required argument: 'val'"):
            _ = count()

    def test_agg_row_independent_exprs(self, db_root: DatabaseRoot) -> None:
        """An expression that references no column is valid inside, beside and combined with an aggregate."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_tbl'), {'grp': pxt.String, 'n': pxt.Int, 'due': pxt.Timestamp, 'j': pxt.Json})
        dues = [datetime.datetime(2026, month, 1, tzinfo=datetime.timezone.utc) for month in (1, 2, 3)]
        rows = [
            {'grp': 'a', 'n': 1, 'due': dues[0], 'j': [1, 2]},
            {'grp': 'a', 'n': 2, 'due': dues[1], 'j': [3]},
            {'grp': 'b', 'n': 3, 'due': dues[2], 'j': [4, 5, 6]},
        ]
        validate_update_status(t.insert(rows), expected_rows=3)

        # function call without arguments
        for agg_fn in (pxtf.sum, _py_sum):
            res = t.group_by(t.grp).select(t.grp, out=agg_fn(t.n + _seven())).order_by(t.grp).collect()
            assert res['out'] == [17, 10], agg_fn
            assert t.select(out=agg_fn(t.n + _seven())).collect()['out'] == [27], agg_fn
            assert t.select(out=agg_fn(_seven())).collect()['out'] == [21], agg_fn
            res = (
                t.group_by(t.grp)
                .select(t.grp, seven=_seven(), total=agg_fn(t.n) + _seven(), n=agg_fn(t.n))
                .order_by(t.grp)
                .collect()
            )
            assert res['seven'] == [7, 7], agg_fn
            assert res['total'] == [10, 10], agg_fn
            assert res['n'] == [3, 3], agg_fn

        # now()
        now_ts = pxtf.timestamp.posix_timestamp(pxtf.timestamp.now())
        due_ts = pxtf.timestamp.posix_timestamp(t.due)
        res = (
            t.group_by(t.grp)
            .select(t.grp, now=now_ts, total_age=pxtf.sum(now_ts - due_ts), min_age=now_ts - pxtf.max(due_ts))
            .order_by(t.grp)
            .collect()
        )
        due_sums = [dues[0].timestamp() + dues[1].timestamp(), dues[2].timestamp()]
        max_dues = [dues[1].timestamp(), dues[2].timestamp()]
        for row, due_sum, max_due, num_rows in zip(res, due_sums, max_dues, (2, 1)):
            assert row['total_age'] == pytest.approx(num_rows * row['now'] - due_sum, abs=1.0)
            assert row['min_age'] == pytest.approx(row['now'] - max_due, abs=1.0)
        res = t.group_by(t.grp).select(t.grp, now=pxtf.timestamp.now(), n=pxtf.count(t.n)).order_by(t.grp).collect()
        assert res['now'][0] == res['now'][1]
        assert res['n'] == [2, 1]

        # json mapper
        incremented = pxtf.map(t.j, lambda x: x + 1)
        res = t.group_by(t.grp).select(t.grp, out=pxtf.json.make_list(incremented)).order_by(t.grp).collect()
        assert [sorted(out) for out in res['out']] == [[[2, 3], [4]], [[5, 6, 7]]]
        res = t.group_by(t.j).select(out=incremented, n=pxtf.count(t.n)).collect()
        assert sorted(res['out']) == [[2, 3], [4], [5, 6, 7]]
        assert res['n'] == [1, 1, 1]
        match = re.escape('Invalid non-aggregate expression in aggregate query: j.map(lambda R: R + 1)')
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=match):
            _ = t.group_by(t.grp).select(out=incremented, n=pxtf.count(t.n)).collect()
        # an aggregate in the lambda
        res = t.group_by(t.j).select(out=pxtf.map(t.j, lambda x: x + pxtf.sum(t.n))).collect()
        assert sorted(res['out']) == [[2, 3], [5], [7, 8, 9]]
        for mapper_fn in (pxtf.map, pxtf.filter, pxtf.sort):
            name = mapper_fn.__name__
            match = re.escape(
                f'{name}(): aggregate function applied to the lambda parameter: globals.count(R). An aggregate '
                'combines rows; for a list in each element, use a Json method'
            )
            with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=match):
                _ = mapper_fn(t.j, lambda x: pxtf.count(x) > 0)

    def test_function_call_errors(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION,
            match=r"Argument 2 in call to 'tests.test_exprs.udf1' is not a valid Pixeltable expression: got a `type`\. "
            'Pass a column, an expression, or a constant of a supported type',
        ):
            udf1(t.c2, bool)
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION,
            match=r"Argument 'eggs' in call to 'tests.test_exprs.udf1' is not a valid Pixeltable expression",
        ):
            udf1(eggs=bool)
        # sum() has several signatures, count() one
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION,
            match=r"Argument 2 in call to 'pixeltable.functions.globals.sum' is not a valid Pixeltable expression",
        ):
            pxtf.sum(t.c2, bool)
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION,
            match=r"Argument 1 in call to 'pixeltable.functions.globals.count' is not a valid Pixeltable expression",
        ):
            pxtf.count(bool)

        # a list, dict or array constant with an element of an unsupported type
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION,
            match=r'List element 1 is not a valid Pixeltable expression: got a `Decimal`\.',
        ):
            t.select(out=[t.c2, decimal.Decimal(1)])
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION,
            match=r"Dictionary value 'b' is not a valid Pixeltable expression: got a `Decimal`\.",
        ):
            t.select(out={'a': t.c2, 'b': decimal.Decimal(1)})
        with pytest.raises(TypeError, match=r'Not a valid literal: got a `Decimal`\.'):
            pxt.array([1, decimal.Decimal(2)])

        # an array constant with an unsupported dtype
        for arr in (np.array([1, None]), np.array([1j])):
            for call in (lambda a: udf1(t.c2, a), lambda a: t.select(a), lambda a: t.select([t.c2, a])):
                with pxt_raises(
                    pxt.ErrorCode.INVALID_EXPRESSION,
                    match=rf'got an array with the unsupported dtype {arr.dtype}\. An array takes the NumPy dtypes',
                ):
                    call(arr)

    @pxt.uda(allows_window=True, requires_order_by=False)
    class window_agg(pxt.Aggregator):
        def __init__(self, val: int = 0):
            self.val = val

        def update(self, ignore: int) -> None:
            pass

        def value(self) -> int:
            return self.val

    @pxt.uda(requires_order_by=True, allows_window=True)
    class ordered_agg(pxt.Aggregator):
        def __init__(self, val: int = 0):
            self.val = val

        def update(self, i: int) -> None:
            pass

        def value(self) -> int:
            return self.val

    @pxt.uda(requires_order_by=False, allows_window=False)
    class std_agg(pxt.Aggregator):
        def __init__(self, val: int = 0):
            self.val = val

        def update(self, i: int) -> None:
            pass

        def value(self) -> int:
            return self.val

    def test_udas(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        # init arg is passed along
        assert t.select(out=self.window_agg(t.c2, order_by=t.c2)).collect()[0]['out'] == 0
        assert t.select(out=self.window_agg(t.c2, val=1, order_by=t.c2)).collect()[0]['out'] == 1

        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION) as exc_info:
            _ = t.select(self.window_agg(t.c2, val=t.c2, order_by=t.c2)).collect()
        assert 'must be a constant value' in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            # ordering expression not a pixeltable expr
            _ = t.select(self.ordered_agg(1, t.c2)).collect()
        assert 'but instead is a' in str(exc_info.value).lower()

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            # explicit order_by
            _ = t.select(self.ordered_agg(t.c2, order_by=t.c2)).collect()
        assert 'order_by invalid' in str(exc_info.value).lower()

        # order_by and group_by for non-window functions
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'std_agg\(\) is not a window function and does not allow `order_by`\. To use it as a window',
        ):
            _ = t.select(self.std_agg(t.c2, order_by=t.c2)).collect()
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'make_list\(\) is not a window function and does not allow `order_by`\. To sort the list',
        ):
            _ = t.select(pxtf.json.make_list(t.c2, order_by=t.c5)).collect()
        res = t.select(xs=pxtf.json.make_list({'ts': t.c5, 'x': t.c2}).sort(lambda e: e.ts)).collect()
        assert [e['x'] for e in res[0]['xs']] == [row['c2'] for row in t.order_by(t.c5).select(t.c2).collect()]
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'mean\(\) is not a window function and does not allow `order_by`\.$',
        ):
            _ = t.select(pxtf.mean(t.c2, order_by=t.c5)).collect()
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'std_agg\(\) is not a window function and does not allow `group_by`\.',
        ):
            _ = t.select(self.std_agg(t.c2, group_by=t.c4)).collect()

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            # group_by with non-ancestor table
            _ = t.select(t.c2).group_by(t)
        assert "group_by(): 'test_tbl' is not a base table of 'test_tbl'" in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            # group_by with non-singleton table
            _ = t.select(t.c2).group_by(t, t.c2)  # type: ignore[call-overload]
        assert 'group_by(): only one Table can be specified' in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED) as exc_info:
            # missing update parameter
            @pxt.uda
            class WindowAgg1(pxt.Aggregator):
                def __init__(self, val: int = 0):
                    self.val = val

                def update(self) -> None:
                    pass

                def value(self) -> int:
                    return self.val

        assert 'must have at least one parameter' in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION) as exc_info:
            # duplicate parameter names
            @pxt.uda
            class WindowAgg2(pxt.Aggregator):
                def __init__(self, val: int = 0):
                    self.val = val

                def update(self, val: int) -> None:
                    pass

                def value(self) -> int:
                    return self.val

        assert 'cannot have parameters with the same name: val' in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            # reserved parameter name
            @pxt.uda
            class WindowAgg3(pxt.Aggregator):
                def __init__(self, val: int = 0):
                    self.val = val

                def update(self, order_by: int) -> None:
                    pass

                def value(self) -> int:
                    return self.val

        assert "'order_by' is a reserved parameter name" in str(exc_info.value).lower()

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            # reserved parameter name
            @pxt.uda
            class WindowAgg4(pxt.Aggregator):
                def __init__(self, val: int = 0):
                    self.val = val

                def update(self, group_by: int) -> None:
                    pass

                def value(self) -> int:
                    return self.val

        assert "'group_by' is a reserved parameter name" in str(exc_info.value).lower()

    @pytest.mark.db_roots('local', reason='asserts on Expr repr strings')
    def test_repr(self, uses_db: None) -> None:
        t = create_all_datatypes_tbl()
        instances: list[tuple[exprs.Expr, str]] = [
            # ArithmeticExpr
            (t.c_int + 5, 'c_int + 5'),
            (t.c_int - 5, 'c_int - 5'),
            (t.c_int * 5, 'c_int * 5'),
            (t.c_int / 5, 'c_int / 5'),
            (t.c_int % 5, 'c_int % 5'),
            (t.c_int // (t.c_int - 5), 'c_int // (c_int - 5)'),
            # ArraySlice
            (t.c_array[:5], 'c_array[:5]'),
            (t.c_array[2], 'c_array[2]'),
            # ColumnPropertyRef
            (t.c_image.errormsg, 'c_image.errormsg'),
            # Comparison
            (t.c_int == 5, 'c_int == 5'),
            (t.c_int != 5, 'c_int != 5'),
            (t.c_int < 5, 'c_int < 5'),
            (t.c_int <= 5, 'c_int <= 5'),
            (t.c_int > 5, 'c_int > 5'),
            (t.c_int >= 5, 'c_int >= 5'),
            # CompoundPredicate
            ((t.c_int == 5) & (t.c_float > 5), '(c_int == 5) & (c_float > 5)'),
            ((t.c_int == 5) | (t.c_float > 5), '(c_int == 5) | (c_float > 5)'),
            (~(t.c_int == 5), '~(c_int == 5)'),
            # FunctionCall
            (pxtf.string.lower(t.c_string), 'lower(c_string)'),
            (pxtf.image.quantize(t.c_image, kmeans=5), 'quantize(c_image, kmeans=5)'),
            # InPredicate
            (t.c_int.isin([1, 2, 3]), 'c_int.isin([1, 2, 3])'),
            # InlineDict/List
            (
                pxtf.openai.chat_completions([{'system': t.c_string}], model='test'),
                "chat_completions([{'system': c_string}], model='test')",
            ),
            # InlineArray
            (pxt.array([1, 2, t.c_int]), '[1, 2, c_int]'),
            # IsNull
            (t.c_int == None, 'c_int == None'),
            # JsonPath
            (t.c_json.f2.f5[2:4][3], 'c_json.f2.f5[2:4][3]'),
            # JsonPath with relative root (with and without a succeeding path)
            (t.c_json.f2.f5['*'].map(lambda x: x), 'c_json.f2.f5[*].map(lambda R: R)'),
            (t.c_json.f2.f5['*'].map(lambda x: x.abcd), 'c_json.f2.f5[*].map(lambda R: R.abcd)'),
            # MethodRef
            (t.c_image.resize((100, 100)), 'c_image.resize([100, 100])'),
            # TypeCast
            (t.c_int.astype(pxt.Float | None), 'c_int.astype(Float | None)'),
        ]
        for e, expected_repr in instances:
            assert repr(e) == expected_repr

    def test_string_operations(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        # create table with two columns
        p = db_root.make_catalog_path
        schema: dict[str, Any] = {'s1': pxt.String | None, 's2': pxt.String | None, 'i1': pxt.Int | None}
        t = pxt.create_table(p('test_str_concat'), schema)
        t.add_computed_column(s3=t.s1 + '-' + t.s2)
        t.add_computed_column(s4=t.s1 * 3)
        t.add_computed_column(s4a=3 * t.s1)
        t.add_computed_column(s5=(t.s1 + t.s2) * 2)
        t.add_computed_column(s6=t.s1 + t.s2 * 2)
        t.add_computed_column(s7='a' * t.i1)
        t.add_computed_column(s8=t.s2 * t.i1)
        t.insert([{'s1': 'left', 's2': 'right', 'i1': 2}, {'s1': 'A', 's2': 'B', 'i1': 3}])
        result = t.order_by(t.i1).collect()
        assert result['s3'] == ['left-right', 'A-B']
        assert result['s4'] == ['leftleftleft', 'AAA']
        assert result['s4a'] == ['leftleftleft', 'AAA']
        assert result['s5'] == ['leftrightleftright', 'ABAB']
        assert result['s6'] == ['leftrightright', 'ABB']
        assert result['s7'] == ['aa', 'aaa']
        assert result['s8'] == ['rightright', 'BBB']

        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match=r'\* on strings requires `String` and `Int`'):
            _ = t.add_computed_column(invalid_op=t.s1 * 's1')

        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match=r'\+ on strings requires `String` and `String`'):
            _ = t.add_computed_column(invalid_op=t.s1 + 3)

        with pxt_raises(
            pxt.ErrorCode.TYPE_MISMATCH, match=r'requires numeric types, but left operand has type `String \| None`'
        ):
            _ = t.add_computed_column(invalid_op=t.s1 / t.s2)

        results = reload_tester.run_query(
            t.select(a=t.s1 + t.s2, b=t.s1 * 3, c=t.s2 * t.i1, d=(t.s1 + '/' + t.s2) * 2).order_by(t.i1)
        )
        assert list(results[0].values()) == ['leftright', 'leftleftleft', 'rightright', 'left/rightleft/right']
        assert list(results[1].values()) == ['AB', 'AAA', 'BBB', 'A/BA/B']

        reload_tester.run_reload_test()

    def test_base_table_col_refs(self, test_tbl: pxt.Table, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = test_tbl
        # Filter down to just 5 rows of the table.
        v = pxt.create_view(p('test_view'), t.where(t.c2 < 5))

        assert len(t.select(t.c2).head(n=100)) == 100
        assert len(v.select(v.c2).head(n=100)) == 5
        assert len(t.select(t.c2).tail(n=100)) == 100
        assert len(v.select(v.c2).tail(n=100)) == 5
        assert len(t.select(t.c2).show(n=100)) == 100
        assert len(v.select(v.c2).show(n=100)) == 5

        assert t.select(t.c2).head()._col_names == ['c2']
        assert v.select(v.c2).head()._col_names == ['c2']

        # Test snapshots of the base table and of the view, with and without additional_columns
        snap1 = pxt.create_snapshot(p('test_snapshot_1'), t)
        snap2 = pxt.create_snapshot(p('test_snapshot_2'), v)
        snap3 = pxt.create_snapshot(p('test_snapshot_3'), t, additional_columns={'x1': t.c2})
        snap4 = pxt.create_snapshot(p('test_snapshot_4'), v, additional_columns={'x1': v.c2})
        t.delete()

        assert len(t.select(t.c2).head(n=100)) == 0
        assert len(v.select(v.c2).head(n=100)) == 0
        assert len(snap1.select(snap1.c2).head(n=100)) == 100
        assert len(snap2.select(snap2.c2).head(n=100)) == 5
        assert len(snap3.select(snap3.c2).head(n=100)) == 100
        assert len(snap4.select(snap4.c2).head(n=100)) == 5

    def test_math_builtins(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        res = t.select(t.c3, p=t.c3**2, a=abs(-t.c3), r0=round(t.c3), r1=round(t.c3, 2)).order_by(t.c2).collect()
        assert all(row['p'] == row['c3'] ** 2 for row in res)
        assert all(row['a'] == abs(-row['c3']) for row in res)
        assert all(row['r0'] == round(row['c3'], 0) for row in res)
        assert all(row['r1'] == round(row['c3'], 2) for row in res)

    def test_expr_not_iterable(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='not iterable'):
            iter(t.c1)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='not iterable'):
            list(t.c6)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='not iterable'):
            _, _ = t.c1
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'len\(\) of a Pixeltable expression'):
            len(t.c1)

    def test_json_paths_case_sensitive(self, db_root: DatabaseRoot) -> None:
        """JSON path components are data, not identifiers, so column name folding does not apply."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('t'), {'JsonCol': pxt.Json | None})
        t.insert([{'jsoncol': {'someField': 1, 'somefield': 2, 'id': 'msg_0', 'usage': {'id': 7}}}])

        res = t.select(exact=t.JSONCOL.someField, lowered=t.JSONCOL.somefield, uppered=t.JSONCOL.SOMEFIELD).collect()
        assert res['exact'] == [1]
        assert res['lowered'] == [2]
        assert res['uppered'] == [None]

        # a key named like an expression attribute is still a field
        res = t.select(top=t.JsonCol.id, nested=t.JsonCol.usage.id).collect()
        assert res['top'] == ['msg_0']
        assert res['nested'] == [7]

        t.insert([{'jsoncol': {'café': 1}}])
        res = t.select(t.JsonCol['café']).collect()
        (name,) = res.schema.keys()
        assert catalog.is_valid_identifier(name)
        assert res[name] == [None, 1]

    def test_image_load(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        # an image that the user opened with PIL.Image.open() is not decoded yet. Two UDF calls on pool threads read
        # it at the same time, and both get the decoded image.
        t = pxt.create_table(p('lazy'), {'img': pxt.Image})
        t.add_computed_column(rot=t.img.rotate(90))
        t.add_computed_column(small=t.img.resize((32, 32)))
        rows = [{'img': PIL.Image.open(f)} for f in get_image_files()[:8]]
        validate_update_status(t.insert(rows), expected_rows=len(rows))

    def test_image_save(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        files = get_image_files()[:2]
        t = pxt.create_table(p('imgs'), {'img': pxt.Image})
        t.add_computed_column(rot=t.img.rotate(90))
        t.add_computed_column(rot_copy=t.img.rotate(90))
        validate_update_status(t.insert({'img': f} for f in files), expected_rows=len(files))

        # two columns with the same expr share one slot: the image is saved once and both columns store its url
        res = t.select(rot_url=t.rot.fileurl, copy_url=t.rot_copy.fileurl).collect()
        assert all(url is not None for url in res['rot_url'])
        assert res['rot_url'] == res['copy_url']

        # Eight threads save one image as jpeg and as tiff at the same time, and each save gives the bytes of a lone
        # save. This calls to_bytes() and not a query, because a query rarely runs two saves of one image close enough
        # together for one save to use the encoder settings of the other.
        shared_img = PIL.Image.effect_noise((16, 16), 32).convert('RGB')
        formats = ['jpeg', 'tiff'] * 5000
        lone_save = {image_format: image_utils.to_bytes(shared_img, image_format) for image_format in ('jpeg', 'tiff')}
        with ThreadPoolExecutor(max_workers=8) as pool:
            saved = list(pool.map(lambda image_format: image_utils.to_bytes(shared_img, image_format), formats))
        assert saved == [lone_save[image_format] for image_format in formats]

    @pytest.mark.db_roots('local', reason='patches PIL in the test process and reads stored files by local path')
    def test_image_decode(self, db_root: DatabaseRoot, monkeypatch: pytest.MonkeyPatch) -> None:
        p = db_root.make_catalog_path
        files = get_image_files()[:8]
        open_thread_names: list[str] = []
        pil_open = PIL.Image.open

        def tracking_open(*args: Any, **kwargs: Any) -> PIL.Image.Image:
            open_thread_names.append(threading.current_thread().name)
            return pil_open(*args, **kwargs)

        monkeypatch.setattr(PIL.Image, 'open', tracking_open)
        t = pxt.create_table(p('imgs'), {'img': pxt.Image})
        t.add_computed_column(rot=t.img.rotate(90))
        t.add_computed_column(same_file=image_path_as_image(t.img.localpath))

        # An insert decodes each image file once on the cpu pool. The thread of a decode is not visible through the
        # API, so this test tracks PIL.Image.open().
        validate_update_status(t.insert({'img': f} for f in files), expected_rows=len(files))
        assert sum(name.startswith('pxt-cpu') for name in open_thread_names) == len(files)

        # a query decodes each image once on the cpu pool, although two UDF calls read it
        open_thread_names.clear()
        res = t.select(out1=t.img.rotate(90), out2=t.img.rotate(180)).collect()
        assert len(res) == len(files)
        assert len(open_thread_names) == len(files)
        assert all(name.startswith('pxt-cpu') for name in open_thread_names)

        # a query on a column with on_read validation also decodes each image once on the cpu pool
        t_on_read = pxt.create_table(p('on_read'), {'img': pxt.Image}, media_validation='on_read')
        validate_update_status(t_on_read.insert({'img': f} for f in files), expected_rows=len(files))
        open_thread_names.clear()
        res = t_on_read.select(out=t_on_read.img.rotate(90)).collect()
        assert len(res) == len(files)
        assert sum(name.startswith('pxt-cpu') for name in open_thread_names) == len(files)

        # a UDF that returns the path of an image file stores that file unchanged
        res = t.select(src=t.img.localpath, stored=t.same_file.localpath).collect()
        for src_path, stored_path in zip(res['src'], res['stored'], strict=True):
            assert Path(src_path).read_bytes() == Path(stored_path).read_bytes()

        # The unstored tile column of a view reads the base image outside the dispatch order. A query that reads the
        # tiles and also passes the base image to a UDF gets both.
        v = pxt.create_view(p('tiles'), t, iterator=pxtf.image.tile_iterator(t.img, tile_size=(256, 256)))
        res = v.select(tile_width=v.tile.width, rot=v.img.rotate(90)).collect()
        assert len(res) == v.count()
        assert all(width == 256 for width in res['tile_width'])
        assert all(img is not None for img in res['rot'])

        # a stored image file that fails to decode gives an error for the cell of the UDF call that reads it, for a
        # run_in_thread UDF (rotate) and for an unmarked UDF (convert)
        t = pxt.create_table(p('corrupt'), {'img': pxt.Image})
        validate_update_status(t.insert([{'img': PIL.Image.new('RGB', (8, 8))}]), expected_rows=1)
        stored_path = t.select(path=t.img.localpath).collect()['path'][0]
        Path(stored_path).write_bytes(b'not an image')
        assert t.add_computed_column(rot=t.img.rotate(90), on_error='ignore').num_excs == 1
        assert t.add_computed_column(gray=t.img.convert('L'), on_error='ignore').num_excs == 1
        res = t.select(rot_err=t.rot.errortype, gray_err=t.gray.errortype).collect()
        assert res['rot_err'] == res['gray_err'] == ['UnidentifiedImageError']
        # without on_error='ignore', the failed decode fails the query with the error of the UDF call
        for expr in (t.img.rotate(90), t.img.convert('L')):
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='encountered exception UnidentifiedImageError'):
                t.select(expr).collect()

        # A decode holds up only the readers of its image. Each decode below waits until a UDF on another column of
        # the same query has run. The query finishes only if that UDF does not wait for the decodes.
        t = pxt.create_table(p('gate'), {'id': pxt.Int, 'img': pxt.Image})
        validate_update_status(t.insert({'id': i, 'img': f} for i, f in enumerate(files)), expected_rows=len(files))
        decode_gate.clear()
        image_load = image_utils.load

        def gated_load(path: str) -> PIL.Image.Image:
            assert decode_gate.wait(timeout=30)
            return image_load(path)

        monkeypatch.setattr(image_utils, 'load', gated_load)
        res = t.select(id=open_decode_gate(t.id), rot=t.img.rotate(90)).collect()
        assert sorted(res['id']) == list(range(len(files)))


@pxt.udf
def image_path_as_image(path: str) -> PIL.Image.Image:
    return path  # type: ignore[return-value]


decode_gate = threading.Event()


@pxt.udf
def open_decode_gate(x: int) -> int:
    decode_gate.set()
    return x


@pxt.udf
def udf1(x: int, y: str) -> str:
    return f'{x} {y}'


@pxt.udf
def _kwarg_order_udf(x: int, *, alpha: int, b: int, gamma_delta: int) -> int:
    return x + alpha + b + gamma_delta


@pxt.udf
def _join_parts(sep: str, *parts: str | None) -> str:
    return sep.join(part for part in parts if part is not None)


@pxt.udf
def _add_one(x: int) -> int:
    return x + 1


@pxt.udf
def _add_two(x: int, y: int) -> int:
    return x + y


@pxt.udf
def _is_odd(x: int) -> bool:
    return x % 2 == 1


@pxt.udf
def _seven() -> int:
    return 7


@pxt.uda
class _py_sum(pxt.Aggregator):
    def __init__(self) -> None:
        self.sum = 0

    def update(self, val: int) -> None:
        self.sum += val

    def value(self) -> int:
        return self.sum


@pytest.mark.db_roots('local', reason='exercises expr-eval slot GC internals')
def test_gc_bug_leaked_slot(uses_db: None) -> None:
    """Reproduce the GC bug where has_val doesn't distinguish 'not computed' from 'already GC'd'.

    Graph:
        x (from DB, slot 0)
        S = add_one(x)           -- gc target, depends on x
        T = add_one(S)           -- gc target, depends on S (fast branch)
        V = add_one(T)           -- output (fast branch finishes first)
        U = add_two(S, V)        -- gc target, depends on S AND V
        W = add_one(U)           -- output

    The DAG structure alone determines execution order (all scalar UDFs run
    synchronously on the event loop, so no timing tricks are needed):
    1. S computed -> x GC'd
    2. T computed -> S should be GC-able but has 2 deps (T, U). U not done -> S stays.
    3. V computed (output) -> T's only dep (V) done -> T GC'd. has_val[T]=False
    4. U can now start (needs S and V). S still has val.
       Bug: new_missing_dep[S] counts T (GC'd, has_val=False) as needing S -> S not GC'd!
    5. U computed -> W scheduled
    6. W computed -> row complete. S still has has_val=True -> ASSERTION FIRES
    """
    t = pxt.create_table('test_gc_leak', {'x': pxt.Int | None})
    t.insert({'x': i} for i in range(3))

    s = _add_one(t.x)
    fast = _add_one(s)  # T
    v_out = _add_one(fast)  # V - output
    joined = _add_two(s, v_out)  # U - depends on S and V
    w_out = _add_one(joined)  # W - output

    result = t.select(v_out, w_out).collect()
    assert len(result) == 3
