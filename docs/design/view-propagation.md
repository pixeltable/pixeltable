# View propagation

A write can change which rows appear in a view, the values stored in those rows, or both. Each view applies the
changes and passes them on to its own views. Even if an intermediate view needs no update, a descendant may depend
directly on a column that changed.

`TableVersion` in `pixeltable/catalog/table_version.py` coordinates propagation. The planner in `pixeltable/plan.py`
builds the load and update plans. `SqlNode.create_from_clause()` in `pixeltable/exec/sql_node.py` restricts those
plans to the affected rows.

## 1. The view tree

A view joins each row to its base by rowid. A component view can produce several rows from one base row. It appends
the iterator position to the base rowid. Nested component views add a position at each level (`pos_0`, `pos_1`, ...).

A filter determines which base rows qualify. A live view can also take a fractional, unstratified sample. With a
fixed seed, the same rowids qualify on every load because the sample compares `md5(seed, rowid)` with a threshold.
Without a seed, each execution draws a new one.

Pixeltable locks the mutable view tree for the write as described in [catalog-locking.md](catalog-locking.md).
Each view identifies the affected base rows (sections 2 and 3) and determines how to process them.

- `membership_change` indicates whether a filter or a change in the base view could add or remove rows.
- `needs_iterator_reload` indicates whether an iterator argument changed.
- `recomputed_cols` lists the stored columns to recompute.

`ViewPropagationInfo` tracks changed and recomputed columns and whether the write could have inserted or updated
rows. Section 4 explains how each view uses that information.

## 2. Data-versioned tables

Each row version is visible over the interval `[v_min, v_max)`. An update preserves the previous values by
retiring the old row and inserting a replacement. At version `V`, the update sets `v_max = V` on the old row
(a soft delete) and `v_min = V` on its replacement.

The view load and update plans filter on these columns through the `created_at_current_version` and
`deleted_at_current_version` arguments. For each base in `bases_to_filter_by`, a set of table ids, the plan matches
only rows created or retired by this write, depending on the operation. It joins against the live rows of all other
bases. The set initially contains the write target. When an intermediate view replaces rows, it adds itself to the
set for its child views.

`batch_update(if_not_exists='insert')` can update and insert rows in the same version. Pixeltable saves the
table's `next_row_id` before the insert as `first_inserted_rowid`. Updated rows have smaller rowids.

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

Every statement in a transaction gets the same `pg_current_xact_id()`. A second propagation from the same table
would pick up rows written by earlier statements too. For this reason, `batch_update()` propagates once, after
both the update and the insert.

Concurrent writers can hold `ROW EXCLUSIVE` locks at the same time. Each writer's `xact_id` filter selects only
its own writes. Under `REPEATABLE READ`, a writer cannot see changes that another transaction commits after the
writer takes its snapshot.

### 3.1 Adding and dropping `xact_id`

`StoreBase.create_sa_tbl()` includes `xact_id` only for operational tables with mutable views.

- Before `LoadViewOp` runs, `AddBaseXactIdColOp` adds the column and its index if needed. It runs in a separate
  transaction that holds `ACCESS EXCLUSIVE` on the base. Adding the column without a default leaves existing rows
  at NULL and avoids rewriting the table. A second statement sets the default for future inserts.
- When the last mutable view goes away, `DeleteTableMdOp` drops the column. If view creation fails,
  `CreateTableMdOp.undo()` performs the same cleanup. Both hold `ACCESS EXCLUSIVE` on the base while deleting
  the view's metadata.

Before writing to a table, Pixeltable finalizes pending operations for every view in its mutable tree. This
ensures that `xact_id` exists even if a writer arrives just after the view's metadata commits.

An operational view also gets `xact_id` when its first child view is created. This lets it propagate changes
from `update()` and `recompute_columns()` on its own columns.

Every update sets `xact_id`. A B-tree index on that column would prevent heap-only tuple (HOT) updates, forcing
Postgres to add entries to every index, including embedding indexes. On Postgres 16 and later, a BRIN index
allows HOT updates. It lets Postgres skip page ranges whose minimum and maximum exclude the transaction id.
Postgres checks individual rows in the remaining ranges.

### 3.2 Only the write target's rows are matched

`bases_to_filter_by` contains only the write target. Each plan filters on the target's `xact_id` and joins through
intermediate views on the rowid.

For example, suppose `V` is a view of `T` and `W` is a view of `V`. An update to `T.x` can change a computed column
in `W` without rewriting the corresponding row in `V`. Filtering on `V.xact_id` would skip that row and leave the
computed column in `W` stale.

### 3.3 Delete

`_propagate_delete_in_place()` deletes rows from descendants before their bases. Each filtered `DELETE` joins
the view to its bases by rowid (`StoreBase._rowid_join_predicate()`). Deleting the base rows first would leave
nothing to join against.

A user's `delete()` supplies the same `where` condition to each view. During propagation, the condition selects
changed base rows, rows that no longer satisfy a SQL filter, or specific rowids identified in Python (section 4).

Explicit deletes let Pixeltable report how many rows it deleted from each view.

### 3.4 Row counts

The update status reports what happened to the rows of an operational view. Rows that leave a filtered view, and rows
of a component view whose iterator ran again, count as deleted; rows that are loaded count as inserted. A data-versioned
view reports replaced rows as updated instead, so the counts of the two kinds of tables can differ for the same write.

## 4. Insert, update and recompute

`_propagate_from_bases()` calls `_create_propagation_plans()` to decide how to handle each group of rows.

1. **Existing rows.** The update plan recomputes stored columns that depend on changed values. When membership
   can change, a data-versioned view also needs this plan to preserve values in rows that still qualify.
   If an iterator argument changed, the load plan rebuilds all affected components and the update plan is unnecessary.
2. **Rows entering the view.** A change to a filter input can make a row qualify. An intermediate view can also
   gain rows when its filter or iterator runs again. The load plan skips base rows already represented in the view
   (`exclude_existing_rows`) unless it is rebuilding components.
3. **Newly inserted base rows.** A data-versioned view uses a separate insert plan for rowids at or above
   `first_inserted_rowid`. The load plan reads only rowids below that boundary. The update plan reads retired
   view rows, so it cannot pick up new inserts. An operational view uses one load plan for inserts and updates.
   During an upsert, it skips existing rows unless the iterator runs again.

### 4.1 Applying the plans

A data-versioned view retires the affected rows before inserting their replacements (`_replace_rows()`).
The update plan reads the retired rows that still qualify and copies any stored values it doesn't recompute.
This preserves values assigned with `update()` on the view.

An operational view deletes affected components before rerunning an iterator. Otherwise, if a filter input
changed, `_delete_rows_leaving_view()` removes rows that no longer qualify, including their descendants.
A SQL filter uses `<filter> IS NOT TRUE` so that NULL also excludes a row. For a Python filter, the view
deletes rows in batches by rowid if the predicate returns false or null or raises an exception.

`StoreBase.update_rows()` writes only the recomputed columns of surviving operational rows. The view then
inserts the rows produced by the load plan.

Each view passes `base_membership_change` to its children when its membership could have changed or its
iterator had to run again. The children check for new rows even if their own filter inputs didn't change.

## 5. Summary

| | Data-versioned | Operational |
| --- | --- | --- |
| Changed base rows | `v_min` = the base's current version | write target's `xact_id` = current transaction id |
| Inserted vs. updated rows | rowid compared with `first_inserted_rowid` | load skips rows that are already in the view |
| Update of a view row | soft delete and insert, copying unchanged columns | in-place `UPDATE` of the recomputed columns |
| Row that leaves a filtered view | not re-created by the update plan | deleted, along with the rows derived from it in descendant views |
| Delete | base first, views match retired base rows | views first, joining their bases |
| Versions created | one per changed table | none |
| Extra storage | `v_min`, `v_max` on every table | `xact_id` on tables with mutable views |
