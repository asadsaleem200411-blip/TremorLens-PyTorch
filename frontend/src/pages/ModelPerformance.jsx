
import {
  Activity,
  ArrowDownRight,
  BrainCircuit,
  CheckCircle2,
  FlaskConical,
  Target,
} from 'lucide-react'

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

const baselineMAE = 32.647713226817714
const tunedMAE = 31.788641601721192
const improvement = baselineMAE - tunedMAE
const improvementPercent = (improvement / baselineMAE) * 100

const comparisonData = [
  { name: 'Baseline', mae: baselineMAE },
  { name: 'Optuna tuned', mae: tunedMAE },
]

const summaryCards = [
  {
    label: 'Baseline validation MAE',
    value: baselineMAE.toFixed(2),
    unit: 'km',
    icon: Target,
    description: 'Original neural network',
  },
  {
    label: 'Tuned validation MAE',
    value: tunedMAE.toFixed(2),
    unit: 'km',
    icon: BrainCircuit,
    description: 'Optuna-tuned neural network',
  },
  {
    label: 'MAE improvement',
    value: improvementPercent.toFixed(2),
    unit: '%',
    icon: ArrowDownRight,
    description: `${improvement.toFixed(2)} km reduction`,
  },
  {
    label: 'Optuna trials',
    value: '10',
    unit: 'trials',
    icon: FlaskConical,
    description: 'Completed optimization trials',
  },
]

function PerformanceCard({ item }) {
  const Icon = item.icon

  return (
    <article className="metric-card">
      <div className="metric-card-top">
        <span className="metric-label">{item.label}</span>
        <span className="metric-icon metric-icon-violet">
          <Icon size={18} />
        </span>
      </div>

      <div className="metric-value">
        {item.value}
        <span>{item.unit}</span>
      </div>

      <div className="metric-detail">{item.description}</div>
    </article>
  )
}

function ModelPerformance() {
  return (
    <div className="performance-page">
      <section className="section-heading">
        <div>
          <h2>Validation performance</h2>
          <p>
            Comparison of the baseline and Optuna-tuned PyTorch models.
          </p>
        </div>

        <span className="data-period">
          <span className="status-dot status-dot-violet" />
          VALIDATION ONLY
        </span>
      </section>

      <section className="metrics-grid" aria-label="Performance metrics">
        {summaryCards.map((item) => (
          <PerformanceCard key={item.label} item={item} />
        ))}
      </section>

      <section className="panel performance-chart-panel">
        <div className="panel-heading">
          <div>
            <span className="panel-kicker">MODEL COMPARISON</span>
            <h3>Mean Absolute Error</h3>
          </div>

          <span className="panel-icon">
            <Activity size={18} />
          </span>
        </div>

        <p className="performance-description">
          Lower MAE indicates more accurate depth predictions on the
          validation dataset.
        </p>

        <div className="performance-chart">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={comparisonData}
              margin={{ top: 20, right: 20, left: 10, bottom: 10 }}
            >
              <CartesianGrid
                strokeDasharray="3 3"
                stroke="rgba(180, 170, 220, 0.12)"
                vertical={false}
              />

              <XAxis
                dataKey="name"
                stroke="#a9a5bb"
                tick={{ fill: '#a9a5bb', fontSize: 12 }}
                axisLine={false}
                tickLine={false}
              />

              <YAxis
                domain={[0, 40]}
                stroke="#a9a5bb"
                tick={{ fill: '#a9a5bb', fontSize: 12 }}
                axisLine={false}
                tickLine={false}
                label={{
                  value: 'MAE (km)',
                  angle: -90,
                  position: 'insideLeft',
                  fill: '#a9a5bb',
                }}
              />

              <Tooltip
                cursor={{ fill: 'transparent' }}
                formatter={(value) => [
                  `${Number(value).toFixed(3)} km`,
                  'MAE',
                ]}
                contentStyle={{
                  background: '#211d32',
                  border: '1px solid rgba(170, 150, 230, 0.25)',
                  borderRadius: '10px',
                  color: '#ffffff',
                  padding: '10px 14px',
                }}
                labelStyle={{
                  color: '#ffffff',
                  fontWeight: 600,
                  marginBottom: '5px',
                }}
                itemStyle={{
                  color: '#c8baff',
                  fontWeight: 500,
                }}
              />

              <Bar
                dataKey="mae"
                radius={[7, 7, 0, 0]}
                barSize={72}
                activeBar={false}
              >
                {comparisonData.map((entry) => (
                  <Cell
                    key={entry.name}
                    fill={
                      entry.name === 'Baseline'
                        ? '#85809e'
                        : '#8d76e8'
                    }
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="performance-chart-caption">
          Baseline: {baselineMAE.toFixed(3)} km
          <span>·</span>
          Tuned: {tunedMAE.toFixed(3)} km
        </div>
      </section>

      <section className="overview-grid">
        <article className="panel">
          <div className="panel-heading">
            <div>
              <span className="panel-kicker">OPTIMIZATION</span>
              <h3>Best configuration</h3>
            </div>

            <span className="panel-icon">
              <FlaskConical size={18} />
            </span>
          </div>

          <div className="performance-detail-row">
            <span>Architecture</span>
            <strong>[64, 32]</strong>
          </div>

          <div className="performance-detail-row">
            <span>Learning rate</span>
            <strong>0.00683047</strong>
          </div>

          <div className="performance-detail-row">
            <span>Batch size</span>
            <strong>512</strong>
          </div>

          <div className="performance-detail-row">
            <span>Best epoch</span>
            <strong>49</strong>
          </div>

          <div className="performance-detail-row">
            <span>Optimization trials</span>
            <strong>10</strong>
          </div>
        </article>

        <article className="panel performance-result-panel">
          <div className="panel-heading">
            <div>
              <span className="panel-kicker">RESULT</span>
              <h3>Validation outcome</h3>
            </div>

            <span className="panel-icon">
              <CheckCircle2 size={18} />
            </span>
          </div>

          <div className="performance-result-value">
            {improvement.toFixed(3)}
            <span>km</span>
          </div>

          <p>
            The tuned model achieved a lower validation MAE than the
            baseline model.
          </p>

          <div className="performance-result-tag">
            <CheckCircle2 size={15} />
            Improvement observed on validation data
          </div>
        </article>
      </section>

      <div className="dashboard-note">
        <div className="note-icon">
          <CheckCircle2 size={17} />
        </div>

        <p>
          <strong>Evaluation integrity:</strong> These figures represent
          validation performance only. The final test dataset containing
          66,932 records from 2018–2026 remains untouched. No final-test
          performance is claimed here.
        </p>
      </div>
    </div>
  )
}

export default ModelPerformance
