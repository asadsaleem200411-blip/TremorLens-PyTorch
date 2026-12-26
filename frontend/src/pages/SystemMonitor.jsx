import { useCallback, useEffect, useState } from 'react'
import {
  Activity,
  Database,
  RefreshCw,
  Server,
  ShieldCheck,
  AlertCircle,
} from 'lucide-react'
import { api } from '../services/api'

function StatusCard({ title, value, description, icon: Icon, status }) {
  return (
    <article className="panel">
      <div className="panel-heading">
        <div>
          <span className="panel-kicker">{title}</span>
          <h3>{value}</h3>
        </div>
        <span className="panel-icon">
          <Icon size={19} />
        </span>
      </div>
      <p className="monitor-description">{description}</p>
      <span className={`monitor-status monitor-status-${status}`}>
        <span />
        {status === 'success'
          ? 'OPERATIONAL'
          : status === 'error'
            ? 'UNAVAILABLE'
            : 'CHECKING'}
      </span>
    </article>
  )
}

function SystemMonitor() {
  const [health, setHealth] = useState(null)
  const [readiness, setReadiness] = useState(null)
  const [cache, setCache] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [lastChecked, setLastChecked] = useState(null)

  const refreshStatus = useCallback(async () => {
    setLoading(true)
    setError('')

    const results = await Promise.allSettled([
      api.health(),
      api.readiness(),
      api.cacheStats(),
    ])

    setHealth(
      results[0].status === 'fulfilled' ? results[0].value : null,
    )
    setReadiness(
      results[1].status === 'fulfilled' ? results[1].value : null,
    )
    setCache(
      results[2].status === 'fulfilled' ? results[2].value : null,
    )

    const failures = results.filter((result) => result.status === 'rejected')

    if (failures.length > 0) {
      setError(
        failures.map((result) => result.reason.message).join(' · '),
      )
    }

    setLastChecked(new Date())
    setLoading(false)
  }, [])

  useEffect(() => {
    const timer = window.setTimeout(() => {
      refreshStatus()
    }, 0)

    return () => window.clearTimeout(timer)
  }, [refreshStatus])

  const apiHealthy = health?.status === 'healthy'
  const modelReady =
    readiness?.status === 'ready' && readiness?.model_loaded === true

  return (
    <div className="monitor-page">
      <section className="section-heading">
        <div>
          <h2>System Monitor</h2>
          <p>Live status from your TremorLens FastAPI backend.</p>
        </div>

        <button
          className="refresh-button"
          onClick={refreshStatus}
          disabled={loading}
        >
          <RefreshCw size={15} className={loading ? 'refresh-spinning' : ''} />
          {loading ? 'Checking...' : 'Refresh status'}
        </button>
      </section>

      {error && (
        <div className="monitor-error">
          <AlertCircle size={17} />
          <span>{error}</span>
        </div>
      )}

      <section className="monitor-grid">
        <StatusCard
          title="API HEALTH"
          value={apiHealthy ? 'Healthy' : loading ? 'Checking...' : 'Unavailable'}
          description={health?.service || 'FastAPI service'}
          icon={Server}
          status={apiHealthy ? 'success' : loading ? 'pending' : 'error'}
        />

        <StatusCard
          title="MODEL READINESS"
          value={modelReady ? 'Ready' : loading ? 'Checking...' : 'Not ready'}
          description={
            readiness?.model ||
            'Optuna-tuned PyTorch neural network'
          }
          icon={ShieldCheck}
          status={modelReady ? 'success' : loading ? 'pending' : 'error'}
        />

        <StatusCard
          title="PREDICTION CACHE"
          value={cache ? 'Available' : loading ? 'Checking...' : 'Unavailable'}
          description="Backend prediction cache statistics"
          icon={Database}
          status={cache ? 'success' : loading ? 'pending' : 'error'}
        />
      </section>

      <section className="panel monitor-details">
        <div className="panel-heading">
          <div>
            <span className="panel-kicker">BACKEND INFORMATION</span>
            <h3>Service details</h3>
          </div>
          <span className="panel-icon">
            <Activity size={19} />
          </span>
        </div>

        <div className="monitor-detail-row">
          <span>API status</span>
          <strong>{health?.status || 'Unknown'}</strong>
        </div>

        <div className="monitor-detail-row">
          <span>Model loaded</span>
          <strong>{readiness?.model_loaded === true ? 'Yes' : 'Unknown'}</strong>
        </div>

        <div className="monitor-detail-row">
          <span>Model name</span>
          <strong>{readiness?.model || 'Unknown'}</strong>
        </div>

        <div className="monitor-detail-row">
          <span>Last checked</span>
          <strong>
            {lastChecked ? lastChecked.toLocaleTimeString() : 'Not checked'}
          </strong>
        </div>
      </section>

      <section className="panel monitor-cache">
        <span className="panel-kicker">CACHE RESPONSE</span>
        <h3>Cache statistics</h3>
        {cache ? (
          <pre>{JSON.stringify(cache, null, 2)}</pre>
        ) : (
          <p className="monitor-description">
            {loading ? 'Loading cache statistics...' : 'Cache statistics are unavailable.'}
          </p>
        )}
      </section>
    </div>
  )
}

export default SystemMonitor

