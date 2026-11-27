export type Severity = "info" | "low" | "medium" | "high" | "critical"
export type PartitionStrategy = "iid" | "non_iid"
export type ClientId = "hospital_a" | "hospital_b" | "hospital_c"
export type DatasetStatus = "registered" | "validated" | "failed"
export type ExperimentStatus = "pending" | "running" | "completed" | "failed" | "cancelled"
export type TrainingStatus = "queued" | "running" | "completed" | "failed" | "cancelled"
export type ModelType = "logistic_regression" | "random_forest" | "mlp"
export type ModelRole = "centralized" | "local" | "federated_global"
export type WorkflowStatus =
  | "not_started"
  | "running"
  | "awaiting_review"
  | "revising"
  | "completed"
  | "failed"
  | "rejected"
export type ReviewDecision = "approved" | "needs_revision" | "rejected"
export type ReportType = "quality" | "risk" | "agent_analysis" | "decision_support"

export interface HealthResponse {
  status: string
  app_name: string
  version: string
  timestamp: string
  database: string
}

export interface Finding {
  title: string
  severity: Severity
  detail: string
  evidence: Record<string, unknown>
  recommendation?: string | null
}

export interface ErrorResponse {
  code: string
  message: string
  details?: Record<string, unknown> | null
}

export interface ColumnProfile {
  name: string
  dtype: string
  missing_count: number
  missing_ratio: number
  unique_count: number
  invalid_count: number
  minimum?: number | null
  maximum?: number | null
  mean?: number | null
  std?: number | null
}

export interface DataQualityReport {
  dataset_id: string
  row_count: number
  column_count: number
  feature_names: string[]
  target_column: string
  class_distribution: Record<string, number>
  duplicates: number
  missing_values_total: number
  invalid_values_total: number
  schema_valid: boolean
  columns: ColumnProfile[]
  findings: Finding[]
  created_at: string
}

export interface DatasetMetadata {
  id: string
  name: string
  source: string
  version: string
  schema_hash: string
  row_count: number
  feature_count: number
  target_column: string
  status: DatasetStatus
  notes: string
  created_at: string
}

export interface HospitalClient {
  client_id: ClientId
  name: string
  samples: number
  class_distribution: Record<string, number>
  feature_summary: Record<string, number>
  partition_strategy: PartitionStrategy
}

export interface PartitionMetadata {
  strategy: PartitionStrategy
  seed: number
  test_size: number
  held_out_samples: number
  clients: HospitalClient[]
  algorithm: string
  created_at: string
}

export interface DatasetCreate {
  name: string
  source: string
  version: string
  path: string
  target_column: string
  notes?: string
}

export interface ConfusionMatrix {
  true_negative: number
  false_positive: number
  false_negative: number
  true_positive: number
}

export interface Metrics {
  accuracy?: number | null
  precision?: number | null
  recall?: number | null
  f1?: number | null
  roc_auc?: number | null
  pr_auc?: number | null
  specificity?: number | null
  brier_score?: number | null
  confusion_matrix?: ConfusionMatrix | null
  support: number
  undefined_reason?: string | null
}

export interface ModelEvaluation {
  id: string
  model_id: string
  model_version: string
  role: ModelRole
  population: string
  metrics: Metrics
  created_at: string
}

export interface ExplanationContribution {
  feature: string
  value: number
  contribution: number
}

export interface ModelExplanation {
  model_id: string
  method: string
  global_importance: ExplanationContribution[]
  local_contributions: ExplanationContribution[]
  causal_claim: boolean
  limitations: string[]
}

export interface TrainingConfiguration {
  num_clients: number
  rounds: number
  local_epochs: number
  batch_size: number
  learning_rate: number
  seed: number
  partition_strategy: PartitionStrategy
  hidden_dims: number[]
  dropout: number
}

export interface ClientMetrics {
  client_id: ClientId
  samples: number
  loss: number
  metrics: Metrics
  round_number?: number | null
}

export interface RoundMetrics {
  round_number: number
  global_loss?: number | null
  global_metrics?: Metrics | null
  client_metrics: ClientMetrics[]
  aggregated_parameters_hash?: string | null
}

export interface TrainingStatusResponse {
  training_id: string
  status: TrainingStatus
  progress: number
  current_round: number
  total_rounds: number
  message: string
  updated_at: string
}

export interface TrainingStartRequest {
  dataset_id: string
  configuration?: TrainingConfiguration
  experiment_name: string
}

export interface ExperimentCreate {
  name: string
  dataset_id: string
  description?: string
  partition_strategy?: PartitionStrategy
  configuration: TrainingConfiguration
}

export interface Experiment {
  id: string
  name: string
  dataset_id: string
  description: string
  status: ExperimentStatus
  partition_strategy: PartitionStrategy
  configuration: TrainingConfiguration
  global_metrics?: Metrics | null
  client_metrics: ClientMetrics[]
  round_history: RoundMetrics[]
  mlflow_run_id?: string | null
  error?: string | null
  created_at: string
  completed_at?: string | null
}

export interface ExperimentMetrics {
  experiment_id: string
  global_metrics?: Metrics | null
  client_metrics: ClientMetrics[]
  round_history: RoundMetrics[]
  comparisons: ModelEvaluation[]
}

export interface PredictionExplanation {
  method: string
  contributions: ExplanationContribution[]
  limitations: string[]
}

export interface PredictionRequest {
  features: Record<string, number>
  model_version?: string | null
  include_agent_report?: boolean
}

export interface PredictionResponse {
  prediction_id: string
  model_version: string
  risk_probability: number
  predicted_class: number
  predicted_label: string
  explanation?: PredictionExplanation | null
  limitations: string[]
  decision_support_report?: Record<string, unknown> | null
  experimental: true
}

export interface PredictionRecord {
  id: string
  model_id: string
  model_version: string
  input_hash: string
  risk_probability: number
  predicted_class: number
  created_at: string
}

export interface EvidenceRef {
  source_id: string
  title: string
  snippet: string
  location?: string | null
}

export interface RiskReport {
  summary: string
  severity: Severity
  metric_summary: Record<string, number>
  findings: Finding[]
  warnings: string[]
  limitations: string[]
}

export interface ResearchSource {
  id: string
  title: string
  path: string
  content_hash: string
  summary: string
  tags: string[]
}

export interface ResearchResult {
  query: string
  sources: ResearchSource[]
  summary: string
  evidence_sufficient: boolean
  limitations: string[]
}

export interface AgentReport {
  agent_name: string
  status: string
  summary: string
  findings: Finding[]
  evidence: EvidenceRef[]
  recommendations: string[]
  created_at: string
}

export interface DecisionSupportReport {
  summary: string
  model_output_interpretation: string
  limitations: string[]
  evidence: EvidenceRef[]
  suggested_next_steps: string[]
  human_review_required: boolean
  experimental: true
}

export interface ReviewerResult {
  decision: ReviewDecision
  rationale: string
  findings: Finding[]
  schema_valid: boolean
}

export interface ReportRecord {
  id: string
  experiment_id: string
  report_type: ReportType
  content: Record<string, unknown>
  created_at: string
}

export interface DriftIndicator {
  feature: string
  psi: number
  threshold: number
  drifted: boolean
  reference_window: string
  current_window: string
}

export interface RetrainingRecommendation {
  reason: string
  priority: string
  suggested_action: string
  automatic: false
}

export interface MonitoringReport {
  generated_at: string
  experiment_ids: string[]
  performance_history: Record<string, unknown>[]
  client_performance: Record<string, unknown>[]
  drift: DriftIndicator[]
  recommendations: RetrainingRecommendation[]
  limitations: string[]
}

export interface ApiErrorShape {
  status?: number
  code: string
  message: string
  details?: unknown
}
