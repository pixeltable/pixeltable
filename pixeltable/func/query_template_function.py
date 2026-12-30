from __future__ import annotations

import inspect
from functools import reduce
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Iterable, Sequence, overload

from pixeltable import catalog, exceptions as excs, exprs, func, type_system as ts
from pixeltable.types import FunctionKind

from .function import Function
from .signature import Signature

if TYPE_CHECKING:
    from pixeltable._query import Query, ResultSet
    from pixeltable._query_base import QueryBase


class QueryTemplateFunction(Function):
    """A parameterized query from which an executable Query is created with a function call."""

    kind: ClassVar[FunctionKind] = 'query'
    template_query: 'QueryBase' | None
    self_name: str | None
    return_scalar: bool
    single_row: bool  # if False, the return type is a list
    _comment: str | None

    @classmethod
    def create(
        cls, template_callable: Callable, param_types: list[ts.ColumnType] | None, path: str, name: str
    ) -> QueryTemplateFunction:
        # we need to construct a template df and a signature
        py_sig = inspect.signature(template_callable, eval_str=True)
        py_params = list(py_sig.parameters.values())
        params = Signature.create_parameters(py_params=py_params, param_types=param_types)
        # invoke template_callable with parameter expressions to construct a Query with parameters
        var_exprs = [exprs.Variable(param.name, param.col_type) for param in params]
        template_query = template_callable(*var_exprs)
        from pixeltable._query_base import QueryBase

        assert isinstance(template_query, QueryBase)
        return QueryTemplateFunction(
            template_query, params, path=path, name=name, comment=inspect.getdoc(template_callable)
        )

    def __init__(
        self,
        template_query: 'QueryBase' | None,
        params: list[func.Parameter],
        return_type: ts.ColumnType | None = None,
        path: str | None = None,
        name: str | None = None,
        comment: str | None = None,
    ):
        # TODO:
        # - re-resolve schema at execution time if this is a SELECT *
        self.template_query = template_query
        if return_type is None:
            select_list = template_query.select_list
            limit = template_query.limit_val
            # select_list[0][1] is None: no explicitly assigned name
            return_scalar = select_list is not None and len(select_list) == 1 and select_list[0][1] is None
            single_row = template_query._is_ungrouped_aggregate or (isinstance(limit, exprs.Literal) and limit.val == 1)
        else:
            shapes = [
                (single_row, return_scalar)
                for single_row in (False, True)
                for return_scalar in (False, True)
                if not return_scalar or len(template_query.schema) == 1
            ]
            # the untyped Json of older functions matches no shape; those returned lists of dicts
            single_row, return_scalar = next(
                (shape for shape in shapes if self._result_type(*shape) == return_type), (False, False)
            )
        sig = Signature(return_type=self._result_type(single_row, return_scalar), parameters=params)
        super().__init__([sig], self_path=path)
        self.self_name = name
        self.return_scalar = return_scalar
        self.single_row = single_row
        self._comment = comment

    def _result_type(self, single_row: bool, return_scalar: bool) -> ts.ColumnType:
        schema = self.template_query.schema
        row_type: ts.ColumnType
        if return_scalar:
            row_type = next(iter(schema.values()))
        else:
            row_type = ts.JsonType(ts.JsonType.TypeSchema(type_spec=dict(schema)))
        if single_row:
            # nullable: the query may return no rows
            return row_type.copy(nullable=True)
        return ts.JsonType(ts.JsonType.TypeSchema(type_spec=[], variadic_type=row_type))

    def _update_as_overload_resolution(self, signature_idx: int) -> None:
        pass  # only one signature supported for QueryTemplateFunction

    @property
    def is_storable(self) -> bool:
        # the query is serialized inline by value, so it is storable only if every function embedded in its
        # clauses is itself storable
        if self.template_query is None:
            return True
        return all(
            fn_call.fn.is_storable
            for query_expr in self.template_query._component_exprs()
            for fn_call in query_expr.subexprs(exprs.FunctionCall)
        )

    @property
    def queries_tables(self) -> bool:
        """Whether this template queries tables, rather than a model that is not bound to one yet."""
        from pixeltable._query import Query

        return isinstance(self.template_query, Query)

    @property
    def is_async(self) -> bool:
        return True

    def exec(self, args: Sequence[Any], kwargs: dict[str, Any]) -> Any:
        # _collect() opens its own transaction; _acollect() requires one
        query, bound_args = self._query_and_args(args, kwargs)
        return self._return_value(query._collect(args=bound_args))

    async def aexec(self, *args: Any, **kwargs: Any) -> Any:
        query, bound_args = self._query_and_args(args, kwargs)
        return self._return_value(await query._acollect(args=bound_args))

    def _query_and_args(self, args: Sequence[Any], kwargs: dict[str, Any]) -> tuple[Query, dict[str, Any]]:
        """Return the query over a table and the argument of each parameter, with defaults applied."""
        from pixeltable._query import Query

        bound_args = self.signature.py_signature.bind(*args, **kwargs).arguments
        # apply defaults, otherwise we might have Parameters left over
        bound_args.update(
            {
                param.name: param.default_value
                for param in self.signature.parameters.values()
                if param.has_default() and param.name not in bound_args
            }
        )
        # a template declared over a model has no table to read until bind_query_templates() replaces it
        if not isinstance(self.template_query, Query):
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'Query UDF {self.name!r} is declared over a model rather than a table, so it cannot be evaluated.',
            )
        return self.template_query, bound_args

    def _return_value(self, result: ResultSet) -> Any:
        rows: list[Any] = list(result)
        if self.return_scalar:
            col_name = next(iter(self.template_query.schema))
            rows = [row[col_name] for row in rows]
        if self.single_row:
            assert len(rows) <= 1
            return rows[0] if len(rows) > 0 else None
        return rows

    @property
    def display_name(self) -> str:
        return self.self_name

    @property
    def name(self) -> str:
        return self.self_name

    def comment(self) -> str | None:
        return self._comment

    def _as_dict(self) -> dict:
        return {'name': self.name, 'signature': self.signature.as_dict(), 'df': self.template_query.as_dict()}

    @classmethod
    def _from_dict(cls, d: dict) -> Function:
        from pixeltable._query_base import QueryBase

        sig = Signature.from_dict(d['signature'])
        try:
            template_query = QueryBase.from_dict(d['df'])
        except excs.NotFoundError as e:
            # template_query references a table or column that no longer exists
            return func.InvalidFunction(d['name'], d, f'the @pxt.query UDF {d["name"]!r} cannot be loaded: {e}')
        return cls(template_query, list(sig.parameters.values()), return_type=sig.return_type, name=d['name'])


def substitute_template_queries(e: exprs.Expr, substitution_fn: Callable[[QueryBase], Query | None]) -> exprs.Expr:
    """Replace the template query of each QueryTemplateFunction call in e with substitution_fn(template query).

    A call stays unchanged where substitution_fn returns None.
    """
    subst = exprs.ExprDict[exprs.Expr]()
    for fn_call in e.subexprs(exprs.FunctionCall):
        fn = fn_call.fn
        if not isinstance(fn, QueryTemplateFunction):
            continue
        assert fn.template_query is not None
        template_query = substitution_fn(fn.template_query)
        if template_query is None:
            continue
        assert fn_call.group_by_start_idx == fn_call.group_by_stop_idx  # a query udf doesn't allow window fns
        new_fn = QueryTemplateFunction(
            template_query,
            list(fn.signature.parameters.values()),
            path=fn.self_path,
            name=fn.self_name,
            comment=fn.comment(),
        )
        # we need to substitute the FunctionCall itself, not just the Function instance; substitute() won't descend
        # into that replacement, so its args get the replacements of their nested calls (subexprs() yields those first)
        args = [arg.substitute(subst) for arg in fn_call.args]
        kwargs = {name: arg.substitute(subst) for name, arg in fn_call.kwargs.items()}
        subst[fn_call] = new_fn(*args, **kwargs)
    return e.substitute(subst)


@overload
def query(py_fn: Callable) -> QueryTemplateFunction: ...


@overload
def query(*, param_types: list[ts.ColumnType] | None = None) -> Callable[[Callable], QueryTemplateFunction]: ...


def query(*args: Any, **kwargs: Any) -> Any:
    """A decorator to create a function that runs a parameterized [`Query`][pixeltable.Query].

    The decorated function takes the parameters and returns the query that uses them. It runs once, when it is
    decorated, with placeholders for the parameters: the parameters can appear in query expressions, but not in
    Python logic such as an `if` statement.

    The resulting function runs the query with the arguments of each call. In a computed column or in `select()`, it
    runs the query once per row, with that row's values as the arguments. It also works as an LLM tool through
    `pxt.tools()` and as an HTTP endpoint through `FastAPIRouter.add_query_route()`.

    The result of a call depends on the shape of the query. A query returns at most one row if it aggregates without
    `group_by()` or has `limit(1)`; otherwise it returns multiple rows.
    Only a literal `limit(1)` counts: `limit(n)` with a parameter returns multiple rows, even when `n` is 1.

    - Multiple rows, selecting a single unnamed expression, as in `select(t.text)`: a list of values.
    - Multiple rows, with any other select list: a list of dicts, one per row, with the selected column names as keys.
    - At most one row, selecting a single unnamed expression: the value, or `None` if there is no row.
    - At most one row, with any other select list: the row as a dict, or `None` if there is no row.

    To get dicts for a single expression, explicitly assign a column name to it, as in `select(text=t.text)`.

    Args:
        param_types: The Pixeltable types of the parameters, for parameters without type annotations.

    Returns:
        The function that runs the query.

    Examples:
        The texts of the five chunks most similar to a question, given a table `chunks` with an embedding index on
        `text`. In a computed column of the table `questions`, each value is a list of five strings:

        >>> @pxt.query
        ... def top_chunks(question: str) -> pxt.Query:
        ...     sim = chunks.text.similarity(string=question)
        ...     return chunks.order_by(sim, asc=False).select(chunks.text).limit(5)
        >>> questions.add_computed_column(context=top_chunks(questions.question))

        A product looked up by its SKU. In a computed column of the table `orders`, each value is a dict of the
        product's columns, or `None` for an unknown SKU:

        >>> @pxt.query
        ... def product_by_sku(sku: str) -> pxt.Query:
        ...     return products.where(products.sku == sku).limit(1)
        >>> orders.add_computed_column(product=product_by_sku(orders.sku))

        The total amount of a customer's orders. In a query over the table `customers`, each customer gets a single
        number, computed when the query runs, or `None` for a customer without orders:

        >>> @pxt.query
        ... def order_total(customer_id: int) -> pxt.Query:
        ...     return orders.where(orders.customer_id == customer_id).select(
        ...         pxtf.sum(orders.amount)
        ...     )
        >>> customers.select(
        ...     customers.name, total=order_total(customers.id)
        ... ).collect()
    """

    def make_query_template(py_fn: Callable, param_types: list[ts.ColumnType] | None) -> QueryTemplateFunction:
        if py_fn.__module__ != '__main__' and py_fn.__name__.isidentifier():
            # this is a named function in a module
            function_path = f'{py_fn.__module__}.{py_fn.__qualname__}'
        else:
            function_path = None
        query_name = py_fn.__name__
        query_fn = QueryTemplateFunction.create(py_fn, param_types=param_types, path=function_path, name=query_name)
        return query_fn

        # TODO: verify that the inferred return type matches that of the template
        # TODO: verify that the signature doesn't contain batched parameters

    if len(args) == 1:
        assert len(kwargs) == 0 and callable(args[0])
        return make_query_template(args[0], None)
    else:
        param_types = kwargs.pop('param_types', None)
        if len(kwargs) > 0:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'@pxt.query(): unknown argument(s): {", ".join(kwargs)}. Its only argument is `param_types`.',
            )
        return lambda py_fn: make_query_template(py_fn, param_types)


def retrieval_udf(
    table: catalog.Table | catalog.model.TableModelMeta,
    name: str | None = None,
    description: str | None = None,
    parameters: Iterable[str | exprs.ColumnRef] | None = None,
    limit: int | None = 10,
) -> func.QueryTemplateFunction:
    """
    Constructs a retrieval UDF for the given table. The retrieval UDF is a UDF whose parameters are
    columns of the table. A call
    >>> f(col1=x, col2=y, ...)
    returns the rows of the table whose columns equal the specified arguments.

    Args:
        table: The table to use as the dataset for the retrieval tool, or a model. Over a model that is not yet
            bound to a table, the UDF can be used wherever a `@pxt.query` over that model can, and is bound with it.
        name: The name of the tool. If not specified, then the name of the table will be used by default.
        description: The description of the tool. If not specified, then a default description will be generated.
        parameters: The columns of the table to use as parameters. If not specified, all data columns
            (non-computed columns) will be used as parameters.

            All of the specified parameters will be required parameters of the tool, regardless of their status
            as columns.
        limit: The maximum number of rows to return. If not specified, then all matching rows will be returned.

    Returns:
        The retrieval UDF. A call returns:

        - With `limit=1`: the matching row, as a dict with the table's column names as keys, or `None` if no row
            matches.
        - Otherwise: a list of such dicts, one per matching row up to `limit`, or an empty list if no row matches.
    """
    from pixeltable.catalog.model import TableModelMeta

    # an unbound model's attributes and select() yield a ModelQuery, which is bound along with the model
    tbl_path = table.table_path() if isinstance(table, TableModelMeta) else table._tbl_path
    col_mds = {col_md.name: col_md for col_md in tbl_path.column_md() if col_md.name is not None}

    # Argument validation
    col_refs: list[exprs.Expr]
    if parameters is None:
        col_refs = [getattr(table, col_name) for col_name, col_md in col_mds.items() if not col_md.is_computed]
    else:
        for param in parameters:
            if isinstance(param, str) and param not in col_mds:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_CONFIGURATION,
                    f'The specified parameter {param!r} is not a column of the table '
                    f'{table.__table_spec__["name"] if isinstance(table, TableModelMeta) else table._path()!r}',
                )
        col_refs = [getattr(table, param) if isinstance(param, str) else param for param in parameters]

    if len(col_refs) == 0:
        raise excs.RequestError(
            excs.ErrorCode.MISSING_REQUIRED,
            'retrieval_udf(): Parameter list cannot be empty. Pass `parameters` with at least one column name, as in '
            "`parameters=['sku']`.",
        )

    # Construct the Query
    predicates = [col_ref == exprs.Variable(col_ref.default_column_name(), col_ref.col_type) for col_ref in col_refs]
    where_clause = reduce(lambda c1, c2: c1 & c2, predicates)
    df = table.select().where(where_clause)
    if limit is not None:
        df = df.limit(limit)

    # Construct the signature
    query_params = [
        func.Parameter(col_ref.default_column_name(), col_ref.col_type, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for col_ref in col_refs
    ]

    # Construct a name and/or description if not provided
    if name is None:
        name = table.__table_spec__['name'] if isinstance(table, TableModelMeta) else table._name()
    if description is None:
        description = (
            f'Retrieves an entry from the dataset {name!r} that matches the given parameters.\n\nParameters:\n'
        )
        description += '\n'.join(
            [
                f'    {col_ref.default_column_name()}: of type `{col_ref.col_type._to_base_str()}`'
                for col_ref in col_refs
            ]
        )

    fn = func.QueryTemplateFunction(df, query_params, name=name, comment=description)
    return fn
