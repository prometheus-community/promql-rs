//! Prototype: a source may carry `__name__` as a top-level `Utf8View` column
//! beside `labels` rather than as a field of it, the way a columnar store
//! keeps a sorted name it can prune row groups on.
//!
//! The engine above the source leaf still sees the canonical shape:
//! [`fold`] puts the column back into `labels` at its sorted place, sharing
//! the array, so a batch costs one struct rebuild regardless of its rows.
//! When nothing above the leaf reads the name, a projection pushed into
//! the fold drops it instead and asks the store not to send the column.

use std::fmt;
use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, AsArray, RecordBatch, StructArray};
use datafusion::arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{internal_err, plan_err};
use datafusion::error::Result;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::utils::reassign_expr_columns;
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::projection::{ProjectionExec, ProjectionExpr};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    ReplaceChildrenOptions,
};
use futures::StreamExt;

use crate::matcher::METRIC_NAME;
use crate::series::{self, LABELS};

/// `plan` with a top-level `__name__` folded into `labels`; `plan` itself
/// when it has none.
pub(crate) fn fold(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    match plan.schema().index_of(METRIC_NAME) {
        Ok(name) => Ok(Arc::new(NameFoldExec::try_new(plan, name)?)),
        Err(_) => Ok(plan),
    }
}

#[derive(Debug)]
struct NameFoldExec {
    input: Arc<dyn ExecutionPlan>,
    /// The top-level name column in `input`.
    name: usize,
    labels: usize,
    /// Where the name goes among the label fields.
    at: usize,
    label_fields: Fields,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
}

impl NameFoldExec {
    fn try_new(input: Arc<dyn ExecutionPlan>, name: usize) -> Result<Self> {
        let source = input.schema();
        let labels = source.index_of(LABELS)?;
        let labels_field = source.field(labels);
        let DataType::Struct(fields) = labels_field.data_type() else {
            return plan_err!("{LABELS} must be a struct");
        };
        if source.field(name).data_type() != &series::label_type() {
            return plan_err!("a top-level {METRIC_NAME} must be {}", series::label_type());
        }
        if fields.iter().any(|f| f.name() == METRIC_NAME) {
            return plan_err!("{METRIC_NAME} is both a column and a label");
        }
        let at = fields
            .iter()
            .take_while(|f| f.name().as_str() < METRIC_NAME)
            .count();
        let mut folded: Vec<_> = fields.iter().cloned().collect();
        folded.insert(
            at,
            Arc::new(Field::new(METRIC_NAME, series::label_type(), false)),
        );
        let label_fields = Fields::from(folded);
        let out: Vec<_> = source
            .fields()
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != name)
            .map(|(i, f)| match i == labels {
                true => Arc::new(
                    f.as_ref()
                        .clone()
                        .with_data_type(DataType::Struct(label_fields.clone())),
                ),
                false => Arc::clone(f),
            })
            .collect();
        let schema = Arc::new(Schema::new_with_metadata(out, source.metadata().clone()));
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&schema)),
            input.properties().partitioning.clone(),
            input.properties().emission_type,
            input.properties().boundedness,
        ));
        Ok(Self {
            input,
            name,
            labels,
            at,
            label_fields,
            schema,
            properties,
        })
    }

    fn fold_batch(&self, batch: RecordBatch) -> Result<RecordBatch> {
        let labels = batch.column(self.labels).as_struct();
        let mut children: Vec<ArrayRef> = labels.columns().to_vec();
        children.insert(self.at, Arc::clone(batch.column(self.name)));
        let labels: ArrayRef = Arc::new(StructArray::try_new(
            self.label_fields.clone(),
            children,
            None,
        )?);
        let columns = batch
            .columns()
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != self.name)
            .map(|(i, c)| match i == self.labels {
                true => Arc::clone(&labels),
                false => Arc::clone(c),
            })
            .collect();
        Ok(RecordBatch::try_new(Arc::clone(&self.schema), columns)?)
    }
}

impl DisplayAs for NameFoldExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NameFoldExec")
    }
}

impl ExecutionPlan for NameFoldExec {
    fn name(&self) -> &str {
        "NameFoldExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input]: [Arc<dyn ExecutionPlan>; 1] = match children.try_into() {
            Ok(c) => c,
            Err(_) => return internal_err!("NameFoldExec takes exactly one child"),
        };
        let name = input.schema().index_of(METRIC_NAME)?;
        Ok(Arc::new(Self::try_new(input, name)?))
    }

    /// Without a reader of `__name__`, the projection runs over the unfolded
    /// input, and the store is asked to stop sending the column.
    fn try_swapping_with_projection(
        &self,
        projection: &ProjectionExec,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let reads_name =
            match crate::series_eval::exec::required_labels(projection.expr(), &self.schema) {
                None => true,
                Some(names) => names.contains(METRIC_NAME),
            };
        if reads_name {
            return Ok(None);
        }
        let source = self.input.schema();
        let kept: Vec<ProjectionExpr> = source
            .fields()
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != self.name)
            .map(|(i, f)| ProjectionExpr {
                expr: Arc::new(Column::new(f.name(), i)) as Arc<dyn PhysicalExpr>,
                alias: f.name().clone(),
            })
            .collect();
        let narrowed = ProjectionExec::try_new(kept, Arc::clone(&self.input))?;
        let input = Arc::clone(&self.input)
            .try_swapping_with_projection(&narrowed)?
            .unwrap_or_else(|| Arc::clone(&self.input));
        let schema = input.schema();
        let expressions = projection
            .expr()
            .iter()
            .map(|e| {
                Ok(ProjectionExpr {
                    expr: reassign_expr_columns(Arc::clone(&e.expr), &schema)?,
                    alias: e.alias.clone(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Arc::new(
            ProjectionExec::try_new_with_schema_metadata(expressions, input, &projection.schema())?,
        )))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let this = Self {
            input: Arc::clone(&self.input),
            name: self.name,
            labels: self.labels,
            at: self.at,
            label_fields: self.label_fields.clone(),
            schema: Arc::clone(&self.schema),
            properties: Arc::clone(&self.properties),
        };
        let stream = self
            .input
            .execute(partition, context)?
            .map(move |batch| this.fold_batch(batch?));
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            stream,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::Array;
    use datafusion::physical_plan::collect;
    use datafusion::prelude::SessionContext;

    use crate::memory::MemorySeriesSource;
    use crate::{SelectHints, Series, SeriesSource};

    /// Folding a column back gives the batch the contract's layout has.
    #[tokio::test]
    async fn folded_name_matches_the_labels_layout() {
        let series = vec![
            Series::new(
                &[("__name__", "up"), ("job", "a")],
                vec![0, 1],
                vec![1.0, 2.0],
            )
            .unwrap(),
            Series::new(&[("__name__", "up"), ("job", "b")], vec![0], vec![3.0]).unwrap(),
        ];
        let source = MemorySeriesSource::try_new(series).unwrap();
        let state = SessionContext::new().state();
        let plan = source
            .select(&state, &[], SelectHints::range(0, 1))
            .await
            .unwrap();
        let ctx = Arc::new(TaskContext::default());
        let expected = collect(Arc::clone(&plan), Arc::clone(&ctx)).await.unwrap();

        // Move the name out of `labels` into a column of its own.
        let unfolded: Vec<RecordBatch> = expected
            .iter()
            .map(|b| {
                let labels = b.column_by_name(LABELS).unwrap().as_struct();
                let (fields, children, _) = labels.clone().into_parts();
                let i = fields.iter().position(|f| f.name() == METRIC_NAME).unwrap();
                let rest: Vec<_> = (0..fields.len()).filter(|&j| j != i).collect();
                let labels = StructArray::new(
                    rest.iter().map(|&j| Arc::clone(&fields[j])).collect(),
                    rest.iter().map(|&j| Arc::clone(&children[j])).collect(),
                    None,
                );
                let mut fs: Vec<_> = b.schema().fields().iter().cloned().collect();
                let mut cs: Vec<ArrayRef> = b.columns().to_vec();
                let li = b.schema().index_of(LABELS).unwrap();
                fs[li] = Arc::new(
                    fs[li]
                        .as_ref()
                        .clone()
                        .with_data_type(labels.data_type().clone()),
                );
                cs[li] = Arc::new(labels);
                fs.push(Arc::new(Field::new(
                    METRIC_NAME,
                    series::label_type(),
                    false,
                )));
                cs.push(Arc::clone(&children[i]));
                let schema = Schema::new_with_metadata(fs, b.schema().metadata().clone());
                RecordBatch::try_new(Arc::new(schema), cs).unwrap()
            })
            .collect();
        let schema = unfolded[0].schema();
        let mem = datafusion::datasource::memory::MemorySourceConfig::try_new_exec(
            &[unfolded],
            schema,
            None,
        )
        .unwrap();
        let folded = collect(fold(mem).unwrap(), ctx).await.unwrap();
        assert_eq!(folded, expected);
    }
}
