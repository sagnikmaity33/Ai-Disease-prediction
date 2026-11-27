import axios, { AxiosError } from "axios"
import type {
  DataQualityReport,
  DatasetCreate,
  DatasetMetadata,
  Experiment,
  ExperimentCreate,
  ExperimentMetrics,
  HealthResponse,
  MonitoringReport,
  PartitionMetadata,
  PredictionRecord,
  PredictionRequest,
  PredictionResponse,
  ReportRecord,
  TrainingStartRequest,
  TrainingStatusResponse,
} from "../types/api"

export class ApiRequestError extends Error {
  status?: number
  code: string
  details?: unknown

  constructor(message: string, options?: { status?: number; code?: string; details?: unknown }) {
    super(message)
    this.name = "ApiRequestError"
    this.status = options?.status
    this.code = options?.code ?? "UNKNOWN_ERROR"
    this.details = options?.details
  }
}

export const apiClient = axios.create({
  baseURL: "/api/v1",
  timeout: 15000,
  headers: { Accept: "application/json" },
})

function asApiError(error: unknown): ApiRequestError {
  if (error instanceof ApiRequestError) return error
  if (axios.isAxiosError(error)) {
    const ae = error as AxiosError<{ detail?: unknown; message?: string; code?: string }>
    const status = ae.response?.status
    const detail = ae.response?.data?.detail
    const detailObj = typeof detail === "object" && detail !== null ? (detail as Record<string, unknown>) : null
    const code =
      (typeof detailObj?.code === "string" && detailObj.code) ||
      (typeof ae.response?.data?.code === "string" && ae.response?.data.code) ||
      (status ? `HTTP_${status}` : "NETWORK_ERROR")
    const message =
      (typeof detailObj?.message === "string" && detailObj.message) ||
      (typeof detail === "string" && detail) ||
      (typeof ae.response?.data?.message === "string" && ae.response?.data.message) ||
      ae.message ||
      "Request failed"
    return new ApiRequestError(message, { status, code, details: detail ?? ae.response?.data })
  }
  if (error instanceof Error) return new ApiRequestError(error.message, { code: "CLIENT_ERROR" })
  return new ApiRequestError("Unknown error", { code: "UNKNOWN_ERROR" })
}

function normalizeList<T>(data: unknown): T[] {
  if (Array.isArray(data)) return data as T[]
  if (data && typeof data === "object") {
    const obj = data as Record<string, unknown>
    for (const key of ["items", "data", "results", "records"]) {
      if (Array.isArray(obj[key])) return obj[key] as T[]
    }
  }
  return []
}

async function get<T>(url: string): Promise<T> {
  try {
    const response = await apiClient.get<T>(url)
    return response.data
  } catch (error) {
    throw asApiError(error)
  }
}

async function getList<T>(url: string): Promise<T[]> {
  try {
    const response = await apiClient.get<unknown>(url)
    return normalizeList<T>(response.data)
  } catch (error) {
    throw asApiError(error)
  }
}

async function post<T>(url: string, body?: unknown): Promise<T> {
  try {
    const response = await apiClient.post<T>(url, body)
    return response.data
  } catch (error) {
    throw asApiError(error)
  }
}

export function isNotFound(error: unknown): boolean {
  return error instanceof ApiRequestError && error.status === 404
}

export function isUnavailable(error: unknown): boolean {
  if (!(error instanceof ApiRequestError)) return false
  if (error.status === undefined) return true
  return error.status === 0 || error.status >= 500
}

export function getErrorMessage(error: unknown): string {
  if (error instanceof ApiRequestError) {
    if (error.status === 404) return "Endpoint not implemented on backend (404)."
    if (isUnavailable(error)) return `API unavailable: ${error.message}`
    return error.message
  }
  return error instanceof Error ? error.message : "Unexpected error"
}

export async function getHealth(): Promise<HealthResponse> {
  return get<HealthResponse>("/health")
}

// Datasets
export async function listDatasets(): Promise<DatasetMetadata[]> {
  return getList<DatasetMetadata>("/datasets")
}

export async function createDataset(payload: DatasetCreate): Promise<DatasetMetadata> {
  return post<DatasetMetadata>("/datasets", payload)
}

export async function getDataset(datasetId: string): Promise<DatasetMetadata> {
  return get<DatasetMetadata>(`/datasets/${encodeURIComponent(datasetId)}`)
}

export async function getDatasetQuality(datasetId: string): Promise<DataQualityReport> {
  return get<DataQualityReport>(`/datasets/${encodeURIComponent(datasetId)}/quality`)
}

export async function getDatasetPartitions(datasetId: string): Promise<PartitionMetadata> {
  return get<PartitionMetadata>(`/datasets/${encodeURIComponent(datasetId)}/partitions`)
}

// Experiments
export async function listExperiments(): Promise<Experiment[]> {
  return getList<Experiment>("/experiments")
}

export async function createExperiment(payload: ExperimentCreate): Promise<Experiment> {
  return post<Experiment>("/experiments", payload)
}

export async function getExperiment(experimentId: string): Promise<Experiment> {
  return get<Experiment>(`/experiments/${encodeURIComponent(experimentId)}`)
}

export async function getExperimentMetrics(experimentId: string): Promise<ExperimentMetrics> {
  return get<ExperimentMetrics>(`/experiments/${encodeURIComponent(experimentId)}/metrics`)
}

// Training
export async function startTraining(payload: TrainingStartRequest): Promise<TrainingStatusResponse> {
  return post<TrainingStatusResponse>("/training/start", payload)
}

export async function getTrainingStatus(trainingId: string): Promise<TrainingStatusResponse> {
  return get<TrainingStatusResponse>(`/training/${encodeURIComponent(trainingId)}/status`)
}

export async function listTrainingRuns(): Promise<TrainingStatusResponse[]> {
  return getList<TrainingStatusResponse>("/training")
}

// Predictions
export async function createPrediction(payload: PredictionRequest): Promise<PredictionResponse> {
  return post<PredictionResponse>("/predictions", payload)
}

export async function listPredictions(): Promise<PredictionRecord[]> {
  return getList<PredictionRecord>("/predictions")
}

export async function getPrediction(predictionId: string): Promise<PredictionRecord | PredictionResponse> {
  return get<PredictionRecord | PredictionResponse>(`/predictions/${encodeURIComponent(predictionId)}`)
}

// Reports
export async function listReports(): Promise<ReportRecord[]> {
  return getList<ReportRecord>("/reports")
}

export async function getReport(reportId: string): Promise<ReportRecord> {
  return get<ReportRecord>(`/reports/${encodeURIComponent(reportId)}`)
}

export async function getExperimentReports(experimentId: string): Promise<ReportRecord[]> {
  return getList<ReportRecord>(`/reports/experiment/${encodeURIComponent(experimentId)}`)
}

// Monitoring
export async function getMonitoringReport(): Promise<MonitoringReport> {
  return get<MonitoringReport>("/monitoring")
}

export async function getMonitoringDrift(): Promise<MonitoringReport["drift"]> {
  const data = await get<unknown>("/monitoring/drift")
  return normalizeList<MonitoringReport["drift"][number]>(data)
}

export async function getMonitoringRecommendations(): Promise<MonitoringReport["recommendations"]> {
  const data = await get<unknown>("/monitoring/recommendations")
  return normalizeList<MonitoringReport["recommendations"][number]>(data)
}
