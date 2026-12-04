//! Writing the `labels` struct: `promql_labels(name, value, name, value, …)`.
//!
//! Every operator that changes a series' labels — an aggregation keeping
//! only its grouping labels, a range function dropping `__name__` —
//! has to build a new `labels` struct. DataFusion's `named_struct` would,
//! but it marks every field nullable, so the result would no longer be
//! the canonical shape and the next operator's schema check would reject
//! it. This function is `named_struct` with the canonical field types
//! promised up front.
//!
//! Values arrive as `Utf8View`, read straight out of an existing struct
//! with `get_field` or back out of a group-by's key columns, so usually
//! there is nothing to convert; a plain `Utf8` value is cast. NULLs,
//! should any appear, become `""`, which is how the shape spells
//! "absent".

use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, StringViewArray, StructArray};
use datafusion::arrow::compute::cast;
use datafusion::arrow::compute::kernels::boolean::is_not_null;
use datafusion::arrow::compute::kernels::zip::zip;
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Fields};
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{plan_err, Column, DFSchema, ScalarValue};
use datafusion::error::{DataFusionError, Result};
use datafusion::functions::core::expr_fn::get_field;
use datafusion::functions::core::getfield::GetFieldFunc;
use datafusion::logical_expr::expr_rewriter::NamePreserver;
use datafusion::logical_expr::{
    col, lit, ColumnarValue, Expr, LogicalPlan, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature, TypeSignature, Volatility,
};
use datafusion::optimizer::optimizer::ApplyOrder;
use datafusion::optimizer::{OptimizerConfig, OptimizerRule};

use crate::drop_name::{self, DROP_NAME};
use crate::series::{self, LABELS};

pub const NAME: &str = "promql_labels";

#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Labels {
    signature: Signature,
}

impl Default for Labels {
    fn default() -> Self {
        Self {
            // Zero pairs is the empty label set, which `sum(x)` produces.
            signature: Signature::one_of(
                vec![TypeSignature::Nullary, TypeSignature::VariadicAny],
                Volatility::Immutable,
            ),
        }
    }
}

pub fn udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(Labels::default())
}

/// `promql_labels('a', <a>, 'b', <b>, …)` for `(name, value)` pairs. The
/// names must be sorted and unique; the planner helpers guarantee that.
pub fn call(pairs: Vec<(String, Expr)>) -> Expr {
    let mut args = Vec::with_capacity(pairs.len() * 2);
    for (name, value) in pairs {
        args.push(lit(name));
        args.push(value);
    }
    udf().call(args)
}

/// The names given as literal arguments, validated.
fn names(scalar_arguments: &[Option<&ScalarValue>]) -> Result<Vec<String>> {
    if !scalar_arguments.len().is_multiple_of(2) {
        return plan_err!(
            "{NAME}: expects (name, value) pairs, got {} arguments",
            scalar_arguments.len()
        );
    }
    let mut out = Vec::with_capacity(scalar_arguments.len() / 2);
    for (i, pair) in scalar_arguments.chunks(2).enumerate() {
        match pair[0] {
            Some(ScalarValue::Utf8(Some(n))) if !n.is_empty() => out.push(n.clone()),
            other => {
                return plan_err!(
                    "{NAME}: argument {} must be a non-empty string literal, got {other:?}",
                    2 * i
                )
            }
        }
    }
    if out.windows(2).any(|w| w[0] >= w[1]) {
        return plan_err!("{NAME}: label names must be sorted and unique, got {out:?}");
    }
    Ok(out)
}

fn value_type_ok(t: &DataType) -> bool {
    *t == series::label_type() || matches!(t, DataType::Utf8 | DataType::Null)
}

/// One value column as the canonical leaf, NULLs as `""`.
pub(crate) fn canonical(values: &ArrayRef) -> Result<ArrayRef> {
    let views = if values.data_type() == &series::label_type() {
        Arc::clone(values)
    } else {
        cast(values.as_ref(), &series::label_type())?
    };
    if views.null_count() == 0 {
        return Ok(views);
    }
    let mask = is_not_null(&views)?;
    let empty = StringViewArray::new_scalar("");
    Ok(zip(&mask, &views, &empty)?)
}

impl ScalarUDFImpl for Labels {
    fn name(&self) -> &str {
        NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Err(DataFusionError::Internal(format!(
            "{NAME}: return_field_from_args should be called instead"
        )))
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let names = names(args.scalar_arguments)?;
        for (i, f) in args.arg_fields.iter().enumerate().skip(1).step_by(2) {
            if !value_type_ok(f.data_type()) {
                return plan_err!(
                    "{NAME}: argument {i} must be {} or Utf8, got {}",
                    series::label_type(),
                    f.data_type()
                );
            }
        }
        Ok(Arc::new(Field::new(
            NAME,
            series::labels_type(&names),
            false,
        )))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let n = args.number_rows;
        let mut fields: Vec<FieldRef> = Vec::with_capacity(args.args.len() / 2);
        let mut children: Vec<ArrayRef> = Vec::with_capacity(args.args.len() / 2);
        for pair in args.args.chunks(2) {
            let name = match &pair[0] {
                ColumnarValue::Scalar(ScalarValue::Utf8(Some(name))) => name.clone(),
                other => {
                    return Err(DataFusionError::Execution(format!(
                        "{NAME}: label name must be a string literal, got {:?}",
                        other.data_type()
                    )))
                }
            };
            let values = match &pair[1] {
                ColumnarValue::Array(a) => Arc::clone(a),
                ColumnarValue::Scalar(s) => s.to_array_of_size(n)?,
            };
            fields.push(Arc::new(Field::new(name, series::label_type(), false)));
            children.push(canonical(&values)?);
        }
        let labels = if fields.is_empty() {
            StructArray::new_empty_fields(n, None)
        } else {
            StructArray::try_new(Fields::from(fields), children, None)?
        };
        Ok(ColumnarValue::Array(Arc::new(labels)))
    }
}

/// DataFusion simplifies `get_field` over its own struct constructors, but not over `promql_labels`.
#[derive(Debug)]
pub(crate) struct SimplifyLabelFields;

impl OptimizerRule for SimplifyLabelFields {
    fn name(&self) -> &str {
        "simplify_promql_label_fields"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let schema = match &plan {
            LogicalPlan::Projection(p) => Arc::clone(p.input.schema()),
            LogicalPlan::Aggregate(a) => Arc::clone(a.input.schema()),
            _ => return Ok(Transformed::no(plan)),
        };
        let names = NamePreserver::new(&plan);
        plan.map_expressions(|expr| {
            let name = names.save(&expr);
            let simplified = expr.transform_up(|expr| simplify_label_field(expr, &schema))?;
            Ok(Transformed::new_transformed(
                name.restore(simplified.data),
                simplified.transformed,
            ))
        })
    }
}

fn simplify_label_field(expr: Expr, schema: &DFSchema) -> Result<Transformed<Expr>> {
    Ok(match reconstructed_label(&expr, schema) {
        Some(value) => Transformed::yes(value.clone()),
        None => Transformed::no(expr),
    })
}

fn static_field(expr: &Expr) -> Option<(&Expr, &str)> {
    let Expr::ScalarFunction(f) = expr else {
        return None;
    };
    let [base, Expr::Literal(ScalarValue::Utf8(Some(name)), _)] = f.args.as_slice() else {
        return None;
    };
    f.func.inner().is::<GetFieldFunc>().then_some((base, name))
}

/// Only discard sibling field reads: dropping an arbitrary expression could hide an error.
fn reconstructed_label<'a>(expr: &'a Expr, schema: &DFSchema) -> Option<&'a Expr> {
    let (Expr::ScalarFunction(labels), selected) = static_field(expr)? else {
        return None;
    };
    if !labels.func.inner().is::<Labels>() || !labels.args.len().is_multiple_of(2) {
        return None;
    }
    let (base @ Expr::Column(column), _) = static_field(labels.args.get(1)?)? else {
        return None;
    };
    let (_, parent) = schema.qualified_field_from_column(column).ok()?;
    let DataType::Struct(fields) = parent.data_type() else {
        return None;
    };
    if column.name != LABELS
        || parent.is_nullable()
        || fields.windows(2).any(|w| w[0].name() >= w[1].name())
    {
        return None;
    }
    // One forward scan also rules out repeated or out-of-order constructor names.
    let mut fields = fields.iter();
    let mut value = None;
    for pair in labels.args.chunks_exact(2) {
        let Expr::Literal(ScalarValue::Utf8(Some(name)), _) = &pair[0] else {
            return None;
        };
        let (input, key) = static_field(&pair[1])?;
        if name.is_empty() || input != base || key != name {
            return None;
        }
        let field = fields.find(|field| field.name() == name)?;
        // Bypassing the constructor must not bypass null normalization or leak field metadata.
        if field.data_type() != &series::label_type()
            || field.is_nullable()
            || !field.metadata().is_empty()
        {
            return None;
        }
        if name == selected {
            value = Some(&pair[1]);
        }
    }
    value
}

/// Which labels an aggregation groups by, given the input's label names.
///
/// `by (l…)` keeps the listed labels that exist in the input — including
/// `__name__`, `__type__` or `__unit__` if listed. `without (l…)` keeps
/// everything else except the listed labels and those three. Neither
/// keeps nothing. Sorted, unique. This is `generateGroupingLabels` in
/// upstream's `engine.go`.
pub fn group_keys(input: &[String], grouping: &[String], without: bool) -> Vec<String> {
    let mut keys: Vec<String> = if without {
        input
            .iter()
            .filter(|n| !drop_name::is_metadata(n) && !grouping.contains(n))
            .cloned()
            .collect()
    } else {
        input
            .iter()
            .filter(|n| grouping.contains(n))
            .cloned()
            .collect()
    };
    // The mark is not a label to group on; the aggregation carries it.
    keys.retain(|n| n != DROP_NAME);
    keys.sort();
    keys.dedup();
    keys
}

/// The namespace an aggregation's group-key columns live in.
///
/// Aliased to the bare label name, a group column collides with the
/// planner's own `samples` and `labels` columns as soon as a series
/// carries a label so named.
///
/// The prefix holds for any label name, the quoted UTF-8 ones included:
/// `GROUP_PREFIX + label` can only equal a reserved name if the prefix
/// is itself a prefix of that name, and it is a prefix of neither.
const GROUP_PREFIX: &str = "__group__";

/// The DataFusion column name a group key is aliased to. Shared by
/// [`group_exprs`], [`regroup`] and `explain.rs`'s `Aggregate` shorthand
/// so none of the three can drift apart.
pub(crate) fn group_alias(key: &str) -> String {
    format!("{GROUP_PREFIX}{key}")
}

/// The grouping expressions for `LogicalPlanBuilder::aggregate`:
/// `get_field(labels, k) AS __group__k`. The keys stay `Utf8View`, which
/// DataFusion's vectorized group-by takes as it is; `GROUP_PREFIX` says
/// why the alias is prefixed.
pub fn group_exprs(keys: &[String]) -> Vec<Expr> {
    keys.iter()
        .map(|k| get_field(col(LABELS), k.as_str()).alias(group_alias(k)))
        .collect()
}

/// The `labels` struct of an aggregation's output, from the group columns
/// [`group_exprs`] produced.
///
/// Built through `Column` directly because `col` parses its argument as a
/// SQL identifier: it would read a label named `service.name` as relation
/// `service` column `name`, and fold `Region` to `region`.
pub fn regroup(keys: &[String]) -> Expr {
    let mut pairs: Vec<(String, Expr)> = keys
        .iter()
        .map(|k| {
            let column = Column::new_unqualified(group_alias(k));
            (k.clone(), Expr::Column(column))
        })
        .collect();
    // `call` takes its pairs sorted; the keys already are, and an extra
    // name lands wherever it belongs among them.
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    call(pairs)
}

/// The `labels` struct over `names`, reading the fields `input` has and
/// spelling the rest absent.
///
/// Two operands of a binary operator rarely carry the same label names,
/// and they have to share one schema before a single grouping can find
/// the match groups. A name one side never carried is `""`, which is
/// how the shape spells absent — so a series without it matches one
/// whose value is empty, exactly as two label sets compare upstream.
pub fn widen(input: &[String], names: &[String], marked: bool) -> Expr {
    call(
        names
            .iter()
            .map(|n| match n.as_str() {
                DROP_NAME => (n.clone(), drop_name::value(input, marked)),
                _ => (n.clone(), field(input, n)),
            })
            .collect(),
    )
}

/// Label `name` of the `labels` column, or `""` where `input` does not
/// carry it: `get_field` on a missing field is a plan error, and upstream
/// reads a missing label as empty.
pub fn field(input: &[String], name: &str) -> Expr {
    if input.iter().any(|have| have == name) {
        get_field(col(LABELS), name)
    } else {
        lit("")
    }
}

/// The `labels` struct with only the names passing `keep`, read from the
/// existing struct. Returns the expression and the names it carries.
pub fn keep(input: &[String], mut keep: impl FnMut(&str) -> bool) -> (Expr, Vec<String>) {
    let mut names: Vec<String> = input.iter().filter(|n| keep(n)).cloned().collect();
    names.sort();
    names.dedup();
    let expr = call(
        names
            .iter()
            .map(|n| (n.clone(), get_field(col(LABELS), n.as_str())))
            .collect(),
    );
    (expr, names)
}

#[cfg(test)]
mod tests {
    use datafusion::functions_aggregate::expr_fn::count;
    use datafusion::logical_expr::{LogicalPlanBuilder, LogicalTableSource};

    use super::*;
    use crate::matcher::METRIC_NAME;
    use crate::series::SAMPLES;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn field_rewrite_preserves_validity_type_and_leaf_metadata() {
        use datafusion::arrow::datatypes::Schema;
        let job = Field::new("job", series::label_type(), false);
        let metadata = std::collections::HashMap::from([("source".into(), "test".into())]);
        let read = get_field(col(LABELS), "job");
        let expr = get_field(call(vec![("job".into(), read.clone())]), "job");
        for (field, nullable_parent, safe) in [
            (job.clone(), false, true),
            (job.clone(), true, false),
            (job.clone().with_nullable(true), false, false),
            (Field::new("job", DataType::Utf8, false), false, false),
            (job.with_metadata(metadata.clone()), false, false),
        ] {
            let parent = Field::new(
                LABELS,
                DataType::Struct(vec![field].into()),
                nullable_parent,
            )
            .with_metadata(metadata.clone());
            let schema = DFSchema::try_from(Schema::new(vec![parent])).unwrap();
            assert_eq!(reconstructed_label(&expr, &schema), safe.then_some(&read));
        }
    }

    #[test]
    fn field_rewrite_does_not_elide_a_fallible_sibling() {
        use datafusion::logical_expr::expr_fn::cast;
        let schema =
            DFSchema::try_from(series::schema(&s(&["job", "pod"])).as_ref().clone()).unwrap();
        let pod = cast(get_field(col(LABELS), "pod"), DataType::Int64);
        let labels = call(vec![
            ("job".into(), get_field(col(LABELS), "job")),
            ("pod".into(), cast(pod, series::label_type())),
        ]);
        assert!(reconstructed_label(&get_field(labels, "job"), &schema).is_none());
    }

    /// Plans `sum by (keys) (…)` over a series with these label names and
    /// reports the label names its output carries. `count` stands in for
    /// this crate's aggregate: a mis-read or colliding label name fails
    /// while the plan is built.
    fn planned_group(input: &[String], keys: &[String]) -> Result<Vec<String>> {
        let source = Arc::new(LogicalTableSource::new(series::schema(input)));
        let plan = LogicalPlanBuilder::scan("series", source, None)?
            .aggregate(group_exprs(keys), vec![count(col(SAMPLES)).alias(SAMPLES)])?
            .project(vec![regroup(keys).alias(LABELS), col(SAMPLES)])?
            .build()?;
        match plan
            .schema()
            .field_with_unqualified_name(LABELS)?
            .data_type()
        {
            DataType::Struct(fields) => Ok(fields.iter().map(|f| f.name().clone()).collect()),
            other => plan_err!("`{LABELS}` is {other}, expected a struct"),
        }
    }

    #[test]
    fn a_dotted_label_name_is_not_read_as_a_qualified_column() {
        let names = s(&["service.name"]);
        assert_eq!(planned_group(&names, &names).unwrap(), names);
    }

    #[test]
    fn a_label_name_keeps_its_capitals() {
        let names = s(&["Region"]);
        assert_eq!(planned_group(&names, &names).unwrap(), names);
    }

    #[test]
    fn a_label_named_samples_survives_its_reserved_namesake() {
        let names = s(&["samples"]);
        assert_eq!(planned_group(&names, &names).unwrap(), names);
    }

    #[test]
    fn a_label_named_labels_survives_its_reserved_namesake() {
        let names = s(&["labels"]);
        assert_eq!(planned_group(&names, &names).unwrap(), names);
    }

    #[test]
    fn the_group_prefix_cannot_reach_a_reserved_column_name() {
        for reserved in [LABELS, SAMPLES] {
            assert!(!reserved.starts_with(GROUP_PREFIX));
        }
    }

    #[test]
    fn the_group_column_is_one_unqualified_name_at_both_ends() {
        let keys = s(&["service.name"]);
        let aliased = match &group_exprs(&keys)[0] {
            Expr::Alias(a) => a.name.clone(),
            other => panic!("expected an alias, got {other:?}"),
        };
        assert_eq!(aliased, "__group__service.name");

        let read = match &regroup(&keys) {
            Expr::ScalarFunction(f) => match &f.args[1] {
                Expr::Column(c) => c.clone(),
                other => panic!("expected a column, got {other:?}"),
            },
            other => panic!("expected {NAME}, got {other:?}"),
        };
        assert_eq!(read.relation, None);
        assert_eq!(read.name, aliased);
    }

    #[test]
    fn by_keeps_listed_labels_that_exist() {
        let input = s(&["__name__", "pod", "route"]);
        assert_eq!(
            group_keys(&input, &s(&["route", "job"]), false),
            s(&["route"])
        );
        assert_eq!(
            group_keys(&input, &s(&["__name__"]), false),
            s(&["__name__"])
        );
        assert!(group_keys(&input, &[], false).is_empty());
    }

    #[test]
    fn without_drops_listed_labels_and_the_metric_name() {
        let input = s(&["__name__", "pod", "route"]);
        assert_eq!(group_keys(&input, &s(&["pod"]), true), s(&["route"]));
        assert_eq!(group_keys(&input, &[], true), s(&["pod", "route"]));
    }

    #[test]
    fn without_drops_the_metadata_labels() {
        let input = s(&["__name__", "__type__", "__unit__", "pod", "route"]);
        assert_eq!(group_keys(&input, &s(&["pod"]), true), s(&["route"]));
        // `by` keeps a metadata label it names.
        assert_eq!(
            group_keys(&input, &s(&["__type__"]), false),
            s(&["__type__"])
        );
    }

    #[test]
    fn keep_drops_and_sorts() {
        let (_, names) = keep(&s(&["route", "__name__", "pod"]), |n| n != METRIC_NAME);
        assert_eq!(names, s(&["pod", "route"]));
    }

    #[test]
    fn names_must_be_sorted_unique_literals() {
        let a = ScalarValue::Utf8(Some("a".into()));
        let b = ScalarValue::Utf8(Some("b".into()));
        assert_eq!(
            names(&[Some(&a), None, Some(&b), None]).unwrap(),
            s(&["a", "b"])
        );
        assert!(names(&[Some(&b), None, Some(&a), None]).is_err());
        assert!(names(&[Some(&a), None, Some(&a), None]).is_err());
        assert!(names(&[Some(&a)]).is_err());
        assert!(names(&[None, None]).is_err());
    }

    #[test]
    fn canonical_views_strings_and_fills_nulls() {
        use datafusion::arrow::array::{AsArray, StringArray};
        let arr: ArrayRef = Arc::new(StringArray::from(vec![Some("x"), None, Some("x")]));
        let out = canonical(&arr).unwrap();
        assert_eq!(out.data_type(), &series::label_type());
        assert_eq!(out.null_count(), 0);
        let back = cast(out.as_ref(), &DataType::Utf8).unwrap();
        let back = back.as_string::<i32>();
        assert_eq!(back.value(0), "x");
        assert_eq!(back.value(1), "");
    }
}
