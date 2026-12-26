
import { useEffect, useState } from 'react'
import {
  ArrowDownRight,
  ArrowUpRight,
  BrainCircuit,
  Clock3,
  Database,
  Layers3,
  Sparkles,
} from 'lucide-react'

import Sidebar from './components/Sidebar'
import Header from './components/Header'
import SystemMonitor from './pages/SystemMonitor'
import DepthEstimator from './pages/DepthEstimator'
import ModelPerformance from './pages/ModelPerformance'
import ModelInsights from './pages/ModelInsights'
import Evaluation from './pages/Evaluation'
import Methodology from './pages/Methodology'
import { api } from './services/api'

import './App.css'

const pageDescriptions = {
  Overview: 'A unified view of your earthquake depth estimation system.',
  'Depth Estimator': 'Estimate earthquake depth using the tuned neural network.',
  'Model Performance': 'Explore training and validation performance.',
  'Model Insights': 'Understand the architecture and behaviour of the model.',
  Evaluation: 'Review the chronological dataset split and evaluation protocol.',
  Methodology: 'Explore the data preparation and model development workflow.',
  'System Monitor': 'Monitor API availability, readiness and cache activity.',
}

const metrics = [
  {
    label: 'Tuned validation MAE',
    value: '31.79',
    unit: 'km',
    detail: 'Optuna-tuned model',
    icon: BrainCircuit,
    tone: 'violet',
  },
  {
    label: 'Improvement over baseline',
    value: '2.63',
    unit: '%',
    detail: 'Validation MAE reduction',
    icon: ArrowDownRight,
    tone: 'blue',
  },
  {
    label: 'Optuna trials',
    value: '10',
    unit: 'trials',
    detail: 'Completed tuning runs',
    icon: Sparkles,
    tone: 'lavender',
  },
  {
    label: 'Best training epoch',
    value: '49',
    unit: 'epoch',
    detail: 'Best validation checkpoint',
    icon: Clock3,
    tone: 'silver',
  },
]

function MetricCard({ metric }) {
  const Icon = metric.icon

  return (
    <article className="metric-card">
      <div className="metric-card-top">
        <span className="metric-label">{metric.label}</span>
        <span className={`metric-icon metric-icon-${metric.tone}`}>
          <Icon size={18} />
        </span>
      </div>

      <div className="metric-value">
        {metric.value}
        <span>{metric.unit}</span>
      </div>

      <div className="metric-detail">{metric.detail}</div>
    </article>
  )
}

function Overview() {
  return (
    <>
      <section className="welcome-section">
        <div>
          <div className="eyebrow">
            <span className="eyebrow-line" />
            MODEL WORKSPACE
          </div>

          <h1>
            Earthquake depth,
            <br />
            <span>understood spatially.</span>
          </h1>

          <p className="welcome-description">
            Explore predictions, model behaviour and validation results
            from your PyTorch-based earthquake depth estimation system.
          </p>
        </div>

        <div className="model-chip">
          <span className="model-chip-icon">
            <BrainCircuit size={17} />
          </span>
          <div>
            <strong>Optuna-tuned model</strong>
            <span>PyTorch neural network</span>
          </div>
          <span className="model-chip-indicator" />
        </div>
      </section>

      <section className="section-heading">
        <div>
          <h2>Model at a glance</h2>
          <p>Key results from the completed validation and tuning process.</p>
        </div>
        <span className="data-period">
          <span className="status-dot status-dot-violet" />
          VALIDATION RESULTS
        </span>
      </section>

      <section className="metrics-grid" aria-label="Model metrics">
        {metrics.map((metric) => (
          <MetricCard key={metric.label} metric={metric} />
        ))}
      </section>

      <section className="overview-grid">
        <article className="panel performance-panel">
          <div className="panel-heading">
            <div>
              <span className="panel-kicker">MODEL COMPARISON</span>
              <h3>Validation improvement</h3>
            </div>
            <span className="panel-icon">
              <ArrowUpRight size={18} />
            </span>
          </div>

          <div className="comparison-row">
            <div>
              <span className="comparison-label">Baseline MAE</span>
              <strong>32.65 <small>km</small></strong>
            </div>
            <div className="comparison-divider" />
            <div>
              <span className="comparison-label">Tuned MAE</span>
              <strong className="highlight-value">31.79 <small>km</small></strong>
            </div>
          </div>

          <div className="improvement-track">
            <div className="improvement-fill" />
          </div>

          <div className="panel-footnote">
            The tuned model reduced validation MAE by approximately 0.86 km.
          </div>
        </article>

        <article className="panel dataset-panel">
          <div className="panel-heading">
            <div>
              <span className="panel-kicker">DATASET OVERVIEW</span>
              <h3>Chronological split</h3>
            </div>
            <span className="panel-icon">
              <Database size={18} />
            </span>
          </div>

          <div className="dataset-stat">
            <div className="dataset-stat-icon">
              <Layers3 size={17} />
            </div>
            <div>
              <strong>100,086</strong>
              <span>Training records · 2000–2014</span>
            </div>
          </div>

          <div className="dataset-stat">
            <div className="dataset-stat-icon">
              <Database size={17} />
            </div>
            <div>
              <strong>20,962</strong>
              <span>Validation records · 2015–2017</span>
            </div>
          </div>

          <div className="dataset-stat dataset-stat-protected">
            <div className="dataset-stat-icon">
              <Database size={17} />
            </div>
            <div>
              <strong>66,932</strong>
              <span>Final test records · 2018–2026</span>
            </div>
            <span className="protected-tag">UNTOUCHED</span>
          </div>
        </article>
      </section>

      <div className="dashboard-note">
        <div className="note-icon">
          <Sparkles size={17} />
        </div>
        <p>
          <strong>Evaluation integrity:</strong> Final-test records remain
          untouched. The displayed performance figures are validation
          results, not final-test results.
        </p>
      </div>
    </>
  )
}

function ComingSoon({ title }) {
  return (
    <section className="coming-soon panel">
      <div className="coming-soon-icon">
        <BrainCircuit size={27} />
      </div>
      <span className="panel-kicker">WORKSPACE SECTION</span>
      <h2>{title}</h2>
      <p>
        {pageDescriptions[title]} This section will be connected to verified
        project data and backend responses in the next development stages.
      </p>
      <span className="coming-soon-label">UNDER DEVELOPMENT</span>
    </section>
  )
}

function App() {
  const [activePage, setActivePage] = useState('Overview')
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [apiStatus, setApiStatus] = useState('checking')

  const [theme, setTheme] = useState(() => {
    const savedTheme = window.localStorage.getItem('tremorlens-theme')
    return savedTheme === 'light' ? 'light' : 'dark'
  })

  useEffect(() => {
    window.localStorage.setItem('tremorlens-theme', theme)
  }, [theme])

  useEffect(() => {
    let mounted = true

    api.health()
      .then((result) => {
        if (mounted) {
          setApiStatus(
            result?.status === 'healthy' ? 'connected' : 'disconnected',
          )
        }
      })
      .catch(() => {
        if (mounted) {
          setApiStatus('disconnected')
        }
      })

    return () => {
      mounted = false
    }
  }, [])

  const toggleTheme = () => {
    setTheme((currentTheme) =>
      currentTheme === 'dark' ? 'light' : 'dark',
    )
  }

  const renderPage = () => {
    switch (activePage) {
      case 'Overview':
        return <Overview />
      case 'Depth Estimator':
        return <DepthEstimator />
      case 'Model Performance':
        return <ModelPerformance />
      case 'Model Insights':
        return <ModelInsights />
      case 'Evaluation':
        return <Evaluation />
      case 'Methodology':
        return <Methodology />
      case 'System Monitor':
        return <SystemMonitor />
      default:
        return <ComingSoon title={activePage} />
    }
  }

  return (
    <div className="app-shell" data-theme={theme}>
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <main className="main-area">
        <Header
          title={activePage}
          onMenuClick={() => setSidebarOpen(true)}
          theme={theme}
          onToggleTheme={toggleTheme}
          apiStatus={apiStatus}
        />

        <div className="page-content">
          {renderPage()}

          <footer className="dashboard-footer">
            <span>TREMORLENS PYTORCH</span>
            <span>Spatially aware depth estimation</span>
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App
