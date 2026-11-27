import axios from "axios"
import type { HealthResponse } from "../types/api"

export const apiClient = axios.create({
  baseURL: "/api/v1",
  timeout: 10000,
})

export async function getHealth(): Promise<HealthResponse> {
  const response = await apiClient.get<HealthResponse>("/health")
  return response.data
}
