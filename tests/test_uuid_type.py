"""
Tests for UUID type and UUID primary key functionality.
"""

import uuid

import pytest

import pixeltable as pxt
import pixeltable.functions as pxtf

from .utils import DatabaseRoot, ReloadTester, pxt_raises, reload_catalog, validate_update_status


class TestUUIDType:
    @pytest.mark.parametrize('uuid_fn, uuid_version', [(pxtf.uuid.uuid4, 4), (pxtf.uuid.uuid7, 7)])
    def test_uuid_function(self, uuid_fn: pxt.Function, uuid_version: int, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_uuid_tbl'), {'id': pxt.Int | None})
        validate_update_status(t.insert([{'id': 1}, {'id': 2}, {'id': 3}]), expected_rows=3)

        res = t.select(uuid_col=uuid_fn()).collect()
        assert len(res) == 3
        assert all(isinstance(u, uuid.UUID) for u in res['uuid_col'])
        assert all(u.version == uuid_version for u in res['uuid_col'])
        # Verify all UUIDs are unique
        assert len(set(res['uuid_col'])) == 3

        t.add_computed_column(uuid_col=uuid_fn())
        res = t.select(t.id, t.uuid_col).collect()
        assert len(res) == 3
        assert all(isinstance(u, uuid.UUID) for u in res['uuid_col'])
        assert all(u.version == uuid_version for u in res['uuid_col'])
        # Verify all UUIDs are unique
        assert len(set(res['uuid_col'])) == 3

    def test_uuid_type(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        p = db_root.make_catalog_path
        # Test UUIDs of different versions
        test_uuids: list[uuid.UUID] = [
            uuid.uuid1(),
            uuid.uuid3(uuid.NAMESPACE_DNS, 'pixeltable.com'),  # Version 3 (MD5 hash)
            uuid.uuid4(),
            uuid.uuid5(uuid.NAMESPACE_DNS, 'pixeltable.com'),  # Version 5 (SHA-1 hash)
        ]

        # Test basic UUID column operations: insert and query
        t = pxt.create_table(p('test_uuid_tbl'), {'uuid_col': pxt.UUID | None})
        validate_update_status(t.insert({'uuid_col': u} for u in test_uuids), expected_rows=len(test_uuids))

        # Query all UUIDs
        res = reload_tester.run_query(t.select(t.uuid_col).order_by(t.uuid_col))
        assert len(res) == len(test_uuids)
        assert set(res['uuid_col']) == set(test_uuids)

        # Query with where clause
        first_uuid = test_uuids[0]
        res = reload_tester.run_query(t.where(t.uuid_col == first_uuid).order_by(t.uuid_col))
        assert len(res) == 1
        assert res['uuid_col'][0] == first_uuid

        # Test UUID from string conversion
        test_uuid_str = '550e8400-e29b-41d4-a716-446655440000'
        test_uuid = uuid.UUID(test_uuid_str)
        t2 = pxt.create_table(p('test_uuid_from_string'), {'uuid_col': pxt.UUID | None})
        validate_update_status(t2.insert([{'uuid_col': test_uuid_str}]), expected_rows=1)
        res = t2.select(t2.uuid_col).collect()
        assert res['uuid_col'][0] == test_uuid

        # Test UUID comparison operations
        t3 = pxt.create_table(p('test_uuid_comparison'), {'uuid_col': pxt.UUID | None})
        validate_update_status(t3.insert({'uuid_col': u} for u in test_uuids), expected_rows=len(test_uuids))

        # Test equality
        first_uuid = test_uuids[0]
        res = reload_tester.run_query(t3.where(t3.uuid_col == first_uuid).order_by(t3.uuid_col))
        assert len(res) == 1

        # Test inequality
        res = reload_tester.run_query(t3.where(t3.uuid_col != first_uuid).order_by(t3.uuid_col))
        assert len(res) == len(test_uuids) - 1

        # Test IN
        uuids_to_match = [test_uuids[0], test_uuids[1]]
        res = reload_tester.run_query(t3.where(t3.uuid_col.isin(uuids_to_match)).order_by(t3.uuid_col))
        assert len(res) == 2
        assert set(res['uuid_col']) == set(uuids_to_match)

        # Test nullable UUID columns
        t4 = pxt.create_table(p('test_uuid_nullable'), {'uuid_col': pxt.UUID | None})
        validate_update_status(t4.insert([{'uuid_col': None}]), expected_rows=1)
        validate_update_status(t4.insert([{'uuid_col': uuid.uuid4()}]), expected_rows=1)

        res = reload_tester.run_query(t4.select(t4.uuid_col).order_by(t4.uuid_col, asc=False))
        assert res['uuid_col'][0] is None
        assert isinstance(res['uuid_col'][1], uuid.UUID)

        # Test required UUID columns
        t5 = pxt.create_table(p('test_uuid_required'), {'uuid_col': pxt.UUID})
        validate_update_status(t5.insert([{'uuid_col': uuid.uuid4()}]), expected_rows=1)

        # Should raise error for None
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, guide='tables'):
            t5.insert([{'uuid_col': None}])

        # Verify queries work after reload
        reload_tester.run_reload_test()

    def test_uuid_primary_key(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        p = db_root.make_catalog_path
        # Test creating a table with a UUID primary key using computed column
        t = pxt.create_table(
            p('test_uuid_pk_tbl1'), {'id': pxtf.uuid.uuid4(), 'data': pxt.String | None}, primary_key=['id']
        )

        # Verify UUID column is created as primary key
        metadata = t.get_metadata()
        assert metadata['columns']['id']['is_primary_key'] is True
        assert metadata['columns']['id']['type_'] == 'UUID'
        assert metadata['columns']['id']['computed_with'] is not None

        # Insert rows - UUID column should auto-generate UUIDs
        validate_update_status(t.insert([{'data': 'test1'}, {'data': 'test2'}, {'data': 'test3'}]), expected_rows=3)

        # Query and verify UUIDs are generated
        res = reload_tester.run_query(t.select(t.id, t.data).order_by(t.data))
        assert len(res) == 3
        assert all(isinstance(u, uuid.UUID) for u in res['id'])
        assert len(set(res['id'])) == 3  # All UUIDs should be unique
        assert res['data'] == ['test1', 'test2', 'test3']

        reload_tester.run_reload_test()

    def test_compare_with_str(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_uuid_str_cmp'), {'id': pxt.UUID, 'v': pxt.Int, 'ids': pxt.Json}, primary_key='id')
        u1, u2 = uuid.uuid4(), uuid.uuid4()
        validate_update_status(
            t.insert([{'id': u1, 'v': 1, 'ids': [str(u1)]}, {'id': u2, 'v': 2, 'ids': [str(u1)]}]), expected_rows=2
        )

        # a str that parses as a UUID is converted, in either operand order
        assert t.where(t.id == str(u1)).select(t.v).collect()['v'] == [1]
        assert t.where(str(u1) == t.id).select(t.v).collect()['v'] == [1]  # type: ignore[arg-type]
        assert t.where(t.id != str(u1)).select(t.v).collect()['v'] == [2]
        assert t.where(t.id == str(u1).upper()).select(t.v).collect()['v'] == [1]
        assert sorted(t.where(t.id.isin([str(u1), u2, 'not-a-uuid'])).select(t.v).collect()['v']) == [1, 2]
        # isin() over a Json expr evaluates in Python and converts the same way
        assert t.where(t.id.isin(t.ids)).select(t.v).collect()['v'] == [1]

        # an isin() with UUID values is stored and reloaded as part of a computed column and a view
        t.add_computed_column(is_u2=t.id.isin([str(u2)]))
        pxt.create_view(p('test_uuid_str_cmp_view'), t.where(t.id.isin([str(u1)])))
        reload_catalog()
        t = pxt.get_table(p('test_uuid_str_cmp'))
        assert t.order_by(t.v).select(t.is_u2).collect()['is_u2'] == [False, True]
        v = pxt.get_table(p('test_uuid_str_cmp_view'))
        assert v.select(v.v).collect()['v'] == [1]

        # the filter is SQL-expressible, so update() accepts it
        validate_update_status(t.update({'v': 10}, where=t.id == str(u1)), expected_rows=1)
        assert t.where(t.id == u1).select(t.v).collect()['v'] == [10]

        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match="Cannot compare UUID id with 'not-a-uuid'"):
            _ = t.id == 'not-a-uuid'
