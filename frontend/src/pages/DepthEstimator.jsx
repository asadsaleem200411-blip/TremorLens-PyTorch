import { useState } from 'react'
import {
  Activity,
  MapPin,
  Ruler,
  Waves,
  AlertCircle,
  LoaderCircle,
} from 'lucide-react'
import { api } from '../services/api'

const MAGNITUDE_TYPES = [
  'Mb', 'Md', 'Ml', 'm', 'mb', 'mb_lg', 'mblg', 'mc', 'md', 'mh',
  'ml', 'mlg', 'ms', 'ms_20', 'mw', 'mwb', 'mwc', 'mwr', 'mww',
]

function DepthEstimator() {
  const [form, setForm] = useState({
    latitude: '',
    longitude: '',
    magnitude: '',
    mag_type: 'mw',
  })

  const [result, setResult] = useState(null)
  const [history, setHistory] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  function updateField(event) {
    const { name, value } = event.target
    setForm((previous) => ({ ...previous, [name]: value }))
  }

  async function handleSubmit(event) {
    event.preventDefault()
    setError('')
    setResult(null)

    const latitude = Number(form.latitude)
    const longitude = Number(form.longitude)
    const magnitude = Number(form.magnitude)

    if (
      !Number.isFinite(latitude) ||
      latitude < -90 ||
      latitude > 90
    ) {
      setError('Latitude must be between -90 and 90.')
      return
    }

    if (
      !Number.isFinite(longitude) ||
      longitude < -180 ||
      longitude > 180
    ) {
      setError('Longitude must be between -180 and 180.')
      return
    }

    if (!Number.isFinite(magnitude)) {
      setError('Please enter a valid magnitude.')
      return
    }

    setLoading(true)

    try {
      const prediction = await api.predict({
        latitude,
        longitude,
        magnitude,
        mag_type: form.mag_type,
      })

      setResult(prediction)
      setHistory((previous) => [
        {
          id: Date.now(),
          latitude,
          longitude,
          magnitude,
          mag_type: form.mag_type,
          depth: prediction.estimated_depth_km,
        },
        ...previous,
      ].slice(0, 10))
    } catch (requestError) {
      setError(requestError.message || 'Prediction request failed.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="estimator-page">
      <section className="section-heading">
        <div>
          <h2>Earthquake Depth Estimator</h2>
          <p>Estimate earthquake depth using the trained PyTorch model.</p>
        </div>
      </section>

      <div className="estimator-layout">
        <section className="panel estimator-form-panel">
          <div className="panel-heading">
            <div>
              <span className="panel-kicker">PREDICTION INPUT</span>
              <h3>Earthquake parameters</h3>
            </div>
            <span className="panel-icon">
              <Activity size={19} />
            </span>
          </div>

          <form onSubmit={handleSubmit} className="estimator-form">
            <label>
              <span><MapPin size={14} /> Latitude</span>
              <input
                name="latitude"
                type="number"
                step="any"
                min="-90"
                max="90"
                value={form.latitude}
                onChange={updateField}
                placeholder="e.g. 34.05"
                required
              />
              <small>Range: -90° to 90°</small>
            </label>

            <label>
              <span><MapPin size={14} /> Longitude</span>
              <input
                name="longitude"
                type="number"
                step="any"
                min="-180"
                max="180"
                value={form.longitude}
                onChange={updateField}
                placeholder="e.g. -118.25"
                required
              />
              <small>Range: -180° to 180°</small>
            </label>

            <label>
              <span><Ruler size={14} /> Magnitude</span>
              <input
                name="magnitude"
                type="number"
                step="any"
                value={form.magnitude}
                onChange={updateField}
                placeholder="e.g. 4.5"
                required
              />
              <small>Enter the reported earthquake magnitude.</small>
            </label>

            <label>
              <span><Waves size={14} /> Magnitude type</span>
              <select
                name="mag_type"
                value={form.mag_type}
                onChange={updateField}
                required
              >
                {MAGNITUDE_TYPES.map((type) => (
                  <option key={type} value={type}>{type}</option>
                ))}
              </select>
              <small>Choose a category supported by the trained preprocessor.</small>
            </label>

            {error && (
              <div className="estimator-error">
                <AlertCircle size={16} />
                <span>{error}</span>
              </div>
            )}

            <button
              type="submit"
              className="estimator-submit"
              disabled={loading}
            >
              {loading ? (
                <>
                  <LoaderCircle size={16} className="estimator-spinner" />
                  Estimating depth...
                </>
              ) : (
                <>
                  <Activity size={16} />
                  Predict earthquake depth
                </>
              )}
            </button>
          </form>
        </section>

        <section className="panel estimator-result-panel">
          <span className="panel-kicker">MODEL OUTPUT</span>
          <h3>Estimated depth</h3>

          {result ? (
            <div className="estimator-result">
              <strong>{Number(result.estimated_depth_km).toFixed(2)}</strong>
              <span>{result.unit || 'km'}</span>
              <p>Prediction generated successfully.</p>
              <div className="estimator-result-meta">
                <span>Model</span>
                <strong>{result.model || 'PyTorch model'}</strong>
              </div>
              <div className="estimator-result-meta">
                <span>Cache</span>
                <strong>{result.cache ? 'Response available' : 'Not specified'}</strong>
              </div>
            </div>
          ) : (
            <div className="estimator-empty">
              <Activity size={30} />
              <p>Your estimated earthquake depth will appear here.</p>
              <small>Enter the earthquake parameters and run a prediction.</small>
            </div>
          )}
        </section>
      </div>

      <section className="panel estimator-history">
        <div className="panel-heading">
          <div>
            <span className="panel-kicker">RECENT ACTIVITY</span>
            <h3>Prediction history</h3>
          </div>
          <span className="panel-icon"><Ruler size={19} /></span>
        </div>

        {history.length > 0 ? (
          <div className="estimator-history-list">
            {history.map((item) => (
              <div className="estimator-history-row" key={item.id}>
                <div>
                  <strong>{item.depth.toFixed(2)} km</strong>
                  <small>
                    {item.latitude}, {item.longitude} · M{item.magnitude} · {item.mag_type}
                  </small>
                </div>
                <span>Predicted</span>
              </div>
            ))}
          </div>
        ) : (
          <p className="monitor-description">
            No predictions in this session yet.
          </p>
        )}
      </section>
    </div>
  )
}

export default DepthEstimator
