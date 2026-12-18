# View propagation

A write to a table also changes the rows of its mutable views, their views, and so on down the view tree. This
document explains how Pixeltable finds the changed rows of data-versioned and of operational tables, and then how a
view changes its own rows, which works the same way for both kinds of tables apart from a few steps. The
implementation is in `pixeltable/catalog/table_version.py` (`insert()`, `update()`, `batch_update()`,
`recompute_columns()`, `propagate_delete()` and the `_propagate_*()` methods), the view load and update plans in
`pixeltable/plan.py`, and the row filters in `SqlNode.create_from_clause()` in `pixeltable/exec/sql_node.py`.

## 1. The view tree

A view row is derived from one base row, and it reuses the base row's rowid, so a view joins its base on the rowid
columns. A component view (one with an iterator) produces any number of rows per base row and adds a position column
(`pos_0`, `pos_1`, ... for nested component views) to its rowid. A view can also have:

- a filter (`predicate`), which decides which base rows have view rows;
- a sample clause; for a live view, only fractional, unstratified sampling is allowed, which keeps a base row if
  `md5(seed, rowid)` is below a threshold. It depends only on the rowid, so a base row stays in or out of the sample
  for its lifetime;
- stored columns: computed columns, including iterator outputs, and non-computed columns that are set with
  `update()` on the view.

The tables of a write and of its propagation are locked as one mutable tree; see
[catalog-locking.md](catalog-locking.md).

Propagation is a waterfall: the write changes the rows of the target table, then each mutable view finds the base rows
that changed and changes its own rows, and then passes the change on to its own views. A view needs to know:

- which base rows the write inserted or changed (section 2 for data-versioned tables, section 3 for operational ones);
- whether the change can move base rows in or out of the view: the write changed a column that the view's filter
  references, or the base view gained rows (`membership_change`);
- whether the change re-runs the iterator: the write changed an argument of the iterator
  (`needs_iterator_reload`);
- which of the view's stored columns depend on the changed columns (`recomputed_cols`).

`ViewPropagationInfo` carries the write's changed and recomputed columns, and whether it inserted rows, down the tree.
Section 4 describes how a view uses this information.

## 2. Data-versioned tables

Every row has a version range `[v_min, v_max)`, and every write creates a new version of each table it changes. A row
is never modified: an update retires the current row (sets its `v_max` to the new version, a "soft delete") and inserts
a new row with `v_min` set to the new version. So after a write at version `V`, the changed rows of a table are exactly
the rows with `v_min = V`, and the retired rows are the rows with `v_max = V`.

The view load and update plans filter on these columns through the `created_at_current_version` and
`deleted_at_current_version` arguments. The `base_versions` argument of the `_propagate_*()` methods lists, for each
base, the version whose rows to match, or None to read all visible rows. The write target always has its version
there; an intermediate view has one only if it replaced rows.

Inserted rows get rowids from the table's `next_row_id` onwards, so every inserted rowid is at least
`first_inserted_rowid`. This tells inserted rows apart from updated rows of the same version, which
`batch_update(if_not_exists='insert')` produces.

**Delete.** The base soft-deletes its rows, and each view soft-deletes the rows whose base rows were retired at the
base's current version.

Each write records the new version of every table it changed, with its row counts. Time travel, snapshots and revert
read or restore earlier versions.

## 3. Operational tables

An operational table keeps only the current state of its rows: updates and deletes change the store rows in place, and
the table's version changes only with its schema. So there is no `v_min` to find the rows that a write changed.
Instead, while a table has mutable views, its store table has an `xact_id` column:

- An insert sets it through the column default, `pg_current_xact_id()::text::bigint`.
- An in-place update sets it in the same `UPDATE` (`StoreBase._create_update_stmt()`).
- Propagation selects the rows with `xact_id` equal to the current transaction's id
  (`StoreBase.current_xact_id_clause()`). `SqlNode.create_from_clause()` applies this filter where a data-versioned
  table filters on `v_min`.

`pg_current_xact_id()` is the same for every statement of the transaction, so the filter matches all rows that the
transaction has written to the table, including rows written by earlier statements. An operation must therefore not
write and propagate the same table more than once in a transaction. `batch_update()` updates and then inserts before
it propagates, which is fine.

Under REPEATABLE READ, another transaction's uncommitted rows are invisible, and its committed rows carry a different
transaction id. So concurrent writers, which can hold their `ROW EXCLUSIVE` locks at the same time, each propagate
only their own rows.

### 3.1 The xact_id column exists only while the table has views

A table without views doesn't pay for the column, its index, or setting it on every write:

- `TableVersion.tracks_xact_ids` is True for an operational table with mutable views. `StoreBase.create_sa_tbl()`
  uses it to decide whether the store table has the column.
- Creating a mutable view of an operational table adds the column to the base with a pending table op,
  `AddBaseXactIdColOp`, which runs before `LoadViewOp`. It is not transactional: it adds the column and its index in
  a transaction of its own that holds `ACCESS EXCLUSIVE` on the base, so the view's other ops don't have to lock the
  base. The column is added without a default, so existing rows get NULL without a table rewrite, and then the default
  is set.
- Deleting the metadata of a view drops the column of its operational base if the base has no mutable views left. This
  happens in `DeleteTableMdOp` and, when a view creation is rolled back, in `CreateTableMdOp.undo()`. Both run in the
  transaction that deletes the view's metadata and holds `ACCESS EXCLUSIVE` on the base.

No write can run between the view's metadata commit and `AddBaseXactIdColOp`: a write first finalizes the pending ops
of every view in its mutable tree. So whenever a write sees a table's mutable views, the column exists.

A view's own store table gets the column when a view of it is created, because a write to the view (an update of one of
its columns, or `recompute_columns()`) propagates to its views.

The column has a BRIN index. A B-tree index would rule out HOT updates, because every update sets `xact_id`, and then
every update would add an entry to every index of the table, including embedding indexes. Postgres 16 allows HOT
updates of columns that only have BRIN indexes. Transaction ids only grow, so a page range's summary matches the
current transaction only if the range holds rows that it wrote, or if the range is not summarized yet.

### 3.2 Only the write target's rows are matched

Every change to a view row results from a change to a row of the write target, the table the user wrote to. So every
plan of every view in the tree filters on the write target's `xact_id`, and joins it through the intermediate views on
the rowid. Intermediate views don't filter on their own `xact_id`: a view row that depends on a changed base column can
lie under an intermediate row that didn't change.

In `base_versions`, only the write target's entry is not None. The intermediate views pass None to their views.

### 3.3 Delete

`_propagate_delete_in_place()` deletes the rows that match a `WHERE` clause from a table and its views. It deletes
from the views first, recursively, because each view's `DELETE` joins its bases on the rowid
(`StoreBase._rowid_join_predicate()`) and evaluates the same clause on them; if the base rows were deleted first, the
join would find nothing. A user's `delete()` passes its `where` argument. Propagation (section 4) passes the
changed-rows filter, possibly combined with the negated view filter or with a list of rowids.

Views don't use `ON DELETE CASCADE` foreign keys. Explicit deletes report the deleted rows of each view in the update
status, and propagation needs them anyway.

### 3.4 Row counts

The update status reports what happened to the rows of an operational view. Rows that leave a filtered view, and rows
of a component view whose iterator ran again, count as deleted; rows that are loaded count as inserted. A data-versioned
view reports replaced rows as updated instead, so the counts of the two kinds of tables can differ for the same write.

## 4. Insert, update and recompute

`_propagate_from_bases()` handles the views of both kinds of tables. `_create_propagation_plans()` decides which plans
a view needs:

1. If the iterator needs to run again, a load plan loads the changed base rows from scratch.
2. Otherwise, if the change can move rows in or out of the view, or some of the view's stored columns depend on the
   changed columns, an update plan recomputes `recomputed_cols` for the view's rows that stay
   (`create_view_update_plan()`). On a membership change, a load plan also loads the changed base rows that have no
   view rows yet (`exclude_existing_rows`). An operational view needs the update plan only if it has recomputed
   columns; a data-versioned view always needs it, see below.
3. If the write inserted rows, a load plan loads them. On a data-versioned table, the plans of steps 1 and 2 read only
   base rows with `rowid < first_inserted_rowid` (`max_rowid`), and this plan reads the others (`min_rowid`). An
   operational table has no such boundary, so the load plans of steps 1 and 2 also load the inserted rows, and this
   plan is needed only if there is no other load plan. If the write also updated rows, it skips base rows that
   already have rows in the view (`exclude_existing_rows`).

The view then applies the plans. This is where the two kinds of tables differ:

- A data-versioned view replaces its rows (`_replace_rows()`). At its new version, it soft-deletes all its rows of the
  changed base rows, and then inserts the output of the update and load plans. Because all those rows are retired,
  the update plan re-creates the rows that stay: it reads the just-retired rows that still satisfy the filter and
  copies the stored columns that it doesn't recompute. Rows that left the view are not re-created.
- An operational view changes its rows in place. First it deletes the rows that it doesn't keep, along with their
  rows in the views above (see 3.3). After an iterator reload, these are all its rows of the changed base rows.
  Otherwise, if the write changed a column that the view's filter references, these are the rows whose changed base
  rows no longer satisfy the filter (`_delete_rows_leaving_view()`). A filter that evaluates to null excludes the row,
  like it does when rows are loaded. If the filter can run in SQL, this is a single delete with
  `<filter> IS NOT TRUE`. Otherwise a query evaluates the filter for the view's rows of the changed base rows, and the
  rows that fail it are deleted in batches by rowid. Then the view updates the recomputed columns in place
  (`StoreBase.update_rows()`), which leaves its other columns, including non-computed ones, unchanged, and inserts
  the output of the load plans.

Finally the view propagates the change to its own views. If it loaded rows, including after an iterator reload, its
views can gain rows too (`base_membership_change`).

Sample views need nothing extra: the sample clause depends only on the rowid, so the load plan's sampling picks the
same base rows that the view creation picked.

## 5. Summary

| | Data-versioned | Operational |
| --- | --- | --- |
| Changed base rows | `v_min` = the base's current version | write target's `xact_id` = current transaction id |
| Inserted vs. updated rows | rowid compared with `first_inserted_rowid` | load skips rows that are already in the view |
| Update of a view row | soft delete and insert, copying unchanged columns | in-place `UPDATE` of the recomputed columns |
| Row that leaves a filtered view | not re-created by the update plan | deleted, along with its rows in the views above |
| Delete | base first, views match retired base rows | views first, joining their bases |
| Versions created | one per changed table | none |
| Extra storage | `v_min`, `v_max` on every table | `xact_id` on tables with mutable views |
