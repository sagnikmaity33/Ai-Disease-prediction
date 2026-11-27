from enum import StrEnum


class PartitionStrategy(StrEnum):
    IID = "iid"
    NON_IID = "non_iid"


class ClientId(StrEnum):
    HOSPITAL_A = "hospital_a"
    HOSPITAL_B = "hospital_b"
    HOSPITAL_C = "hospital_c"


class DatasetStatus(StrEnum):
    REGISTERED = "registered"
    VALIDATED = "validated"
    FAILED = "failed"


class ExperimentStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TrainingStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ModelType(StrEnum):
    LOGISTIC_REGRESSION = "logistic_regression"
    RANDOM_FOREST = "random_forest"
    MLP = "mlp"


class ModelRole(StrEnum):
    CENTRALIZED = "centralized"
    LOCAL = "local"
    FEDERATED_GLOBAL = "federated_global"


class WorkflowStatus(StrEnum):
    NOT_STARTED = "not_started"
    RUNNING = "running"
    AWAITING_REVIEW = "awaiting_review"
    REVISING = "revising"
    COMPLETED = "completed"
    FAILED = "failed"
    REJECTED = "rejected"


class Severity(StrEnum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ReviewDecision(StrEnum):
    APPROVED = "approved"
    NEEDS_REVISION = "needs_revision"
    REJECTED = "rejected"


class ReportType(StrEnum):
    QUALITY = "quality"
    RISK = "risk"
    AGENT_ANALYSIS = "agent_analysis"
    DECISION_SUPPORT = "decision_support"
