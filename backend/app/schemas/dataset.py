from datetime import datetime

from backend.app.schemas.common import Finding, StrictModel
from backend.app.utils.enums import ClientId, DatasetStatus, PartitionStrategy


class FeatureSchema(StrictModel):
    name: str
    dtype: str
    role: str
    missing_allowed: bool = False
    minimum: float | None = None
    maximum: float | None = None
    description: str


class ColumnProfile(StrictModel):
    name: str
    dtype: str
    missing_count: int
    missing_ratio: float
    unique_count: int
    invalid_count: int
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    std: float | None = None


class DataQualityReport(StrictModel):
    dataset_id: str
    row_count: int
    column_count: int
    feature_names: list[str]
    target_column: str
    class_distribution: dict[str, int]
    duplicates: int
    missing_values_total: int
    invalid_values_total: int
    schema_valid: bool
    columns: list[ColumnProfile]
    findings: list[Finding]
    created_at: datetime


class DatasetMetadata(StrictModel):
    id: str
    name: str
    source: str
    version: str
    schema_hash: str
    row_count: int
    feature_count: int
    target_column: str
    status: DatasetStatus
    notes: str
    created_at: datetime


class HospitalClient(StrictModel):
    client_id: ClientId
    name: str
    samples: int
    class_distribution: dict[str, int]
    feature_summary: dict[str, float]
    partition_strategy: PartitionStrategy


class PartitionMetadata(StrictModel):
    strategy: PartitionStrategy
    seed: int
    test_size: float
    held_out_samples: int
    clients: list[HospitalClient]
    algorithm: str
    created_at: datetime


class DatasetCreate(StrictModel):
    name: str
    source: str
    version: str
    path: str
    target_column: str
    notes: str = ""
