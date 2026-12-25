//! DataFusion's physical planner, taught this engine's logical nodes.

use std::sync::Arc;

use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::common::Result;
use datafusion::execution::context::QueryPlanner;
use datafusion::logical_expr::LogicalPlan;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_planner::{DefaultPhysicalPlanner, PhysicalPlanner};

use crate::binary::vector::VectorBinopPlanner;
use crate::series_eval::SeriesEvalPlanner;

/// Every plan this engine builds goes through here: a node with no
/// planner registered is a plan DataFusion cannot execute.
#[derive(Debug)]
pub(crate) struct PromqlQueryPlanner;

#[async_trait]
impl QueryPlanner for PromqlQueryPlanner {
    async fn create_physical_plan(
        &self,
        plan: &LogicalPlan,
        session: &dyn Session,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        DefaultPhysicalPlanner::with_extension_planners(vec![
            Arc::new(SeriesEvalPlanner),
            Arc::new(VectorBinopPlanner),
        ])
        .create_physical_plan(plan, session)
        .await
    }
}
