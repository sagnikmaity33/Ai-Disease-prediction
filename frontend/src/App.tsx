import { useState } from "react"
import "./styles.css"
import { DatasetsView } from "./views/DatasetsView"
import { ExperimentsView } from "./views/ExperimentsView"
import { MonitoringView } from "./views/MonitoringView"
import { OverviewView } from "./views/OverviewView"
import { PredictionsView } from "./views/PredictionsView"
import { ReportsView } from "./views/ReportsView"
import { TrainingView } from "./views/TrainingView"

type Tab = "overview" | "datasets" | "experiments" | "training" | "predictions" | "reports" | "monitoring"

const TABS: { id: Tab; label: string }[] = [
  { id: "overview", label: "Overview" },
  { id: "datasets", label: "Datasets" },
  { id: "experiments", label: "Experiments" },
  { id: "training", label: "Training" },
  { id: "predictions", label: "Predictions" },
  { id: "reports", label: "Reports" },
  { id: "monitoring", label: "Monitoring" },
]

export default function App() {
  const [tab, setTab] = useState<Tab>("overview")

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>FedMed-AI</h1>
          <p className="subtitle">Federated disease prediction with agentic AI — experimental prototype, not diagnostic.</p>
        </div>
        <div className="header-meta">/api/v1</div>
      </header>

      <nav className="tabs" aria-label="Dashboard sections">
        {TABS.map((t) => (
          <button key={t.id} className={`tab ${tab === t.id ? "active" : ""}`} onClick={() => setTab(t.id)}>
            {t.label}
          </button>
        ))}
      </nav>

      <main className="main">
        {tab === "overview" && <OverviewView />}
        {tab === "datasets" && <DatasetsView />}
        {tab === "experiments" && <ExperimentsView />}
        {tab === "training" && <TrainingView />}
        {tab === "predictions" && <PredictionsView />}
        {tab === "reports" && <ReportsView />}
        {tab === "monitoring" && <MonitoringView />}
      </main>
    </div>
  )
}
