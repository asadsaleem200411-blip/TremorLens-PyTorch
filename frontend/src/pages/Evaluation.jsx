
import {
    CalendarDays,
    CheckCircle2,
    Clock3,
    Database,
    ShieldCheck,
    Target,
} from 'lucide-react'

const splits = [
    {
        name: 'Training',
        period: '2000–2014',
        records: '100,086',
        percentage: 53.24,
        description: 'Used to fit the model and preprocessing pipeline.',
        className: 'evaluation-training',
    },
    {
        name: 'Validation',
        period: '2015–2017',
        records: '20,962',
        percentage: 11.15,
        description: 'Used for model selection and hyperparameter tuning.',
        className: 'evaluation-validation',
    },
    {
        name: 'Final test',
        period: '2018–2026',
        records: '66,932',
        percentage: 35.61,
        description: 'Reserved for final evaluation and kept untouched.',
        className: 'evaluation-test',
    },
]

const checks = [
    {
        title: 'Chronological separation',
        description: 'Earlier events are used for training, with later periods reserved for validation and testing.',
    },
    {
        title: 'Preprocessing fitted on training data',
        description: 'The feature preprocessor is fitted on training records and then applied to validation data.',
    },
    {
        title: 'Validation-based tuning',
        description: 'Optuna optimization uses validation performance to select model settings.',
    },
    {
        title: 'Final test protection',
        description: 'The 2018–2026 final test partition remains untouched during development.',
    },
]

function Evaluation() {
    return (
        <div className="evaluation-page">
            <section className="section-heading">
                <div>
                    <h2>Model evaluation protocol</h2>
                    <p>
                        Understand how the dataset was divided and how model
                        performance was assessed.
                    </p>
                </div>

                <span className="data-period">
                    <span className="status-dot status-dot-violet" />
                    CHRONOLOGICAL SPLIT
                </span>
            </section>

            <section className="metrics-grid" aria-label="Dataset summary">
                <article className="metric-card">
                    <div className="metric-card-top">
                        <span className="metric-label">Total dataset</span>
                        <span className="metric-icon metric-icon-violet">
                            <Database size={18} />
                        </span>
                    </div>
                    <div className="metric-value">
                        187,980
                        <span>events</span>
                    </div>
                    <div className="metric-detail">USGS earthquake records</div>
                </article>

                <article className="metric-card">
                    <div className="metric-card-top">
                        <span className="metric-label">Development data</span>
                        <span className="metric-icon metric-icon-violet">
                            <Target size={18} />
                        </span>
                    </div>
                    <div className="metric-value">
                        121,048
                        <span>events</span>
                    </div>
                    <div className="metric-detail">Training and validation combined</div>
                </article>

                <article className="metric-card">
                    <div className="metric-card-top">
                        <span className="metric-label">Final test data</span>
                        <span className="metric-icon metric-icon-violet">
                            <ShieldCheck size={18} />
                        </span>
                    </div>
                    <div className="metric-value">
                        66,932
                        <span>events</span>
                    </div>
                    <div className="metric-detail">Reserved for final evaluation</div>
                </article>

                <article className="metric-card">
                    <div className="metric-card-top">
                        <span className="metric-label">Time coverage</span>
                        <span className="metric-icon metric-icon-violet">
                            <CalendarDays size={18} />
                        </span>
                    </div>
                    <div className="metric-value">
                        27
                        <span>years</span>
                    </div>
                    <div className="metric-detail">2000–2026 inclusive</div>
                </article>
            </section>

            <section className="panel evaluation-split-panel">
                <div className="panel-heading">
                    <div>
                        <span className="panel-kicker">DATA PARTITION</span>
                        <h3>Chronological dataset split</h3>
                    </div>
                    <span className="panel-icon">
                        <Clock3 size={18} />
                    </span>
                </div>

                <p className="evaluation-description">
                    Records are separated by event year to preserve the time
                    order of the earthquake data.
                </p>

                <div
                    className="evaluation-timeline"
                    role="img"
                    aria-label="Training 53.24 percent, validation 11.15 percent, final test 35.61 percent"
                >
                    {splits.map((split) => (
                        <div
                            key={split.name}
                            className={`evaluation-timeline-segment ${split.className}`}
                            style={{ width: `${split.percentage}%` }}
                            title={`${split.name}: ${split.records} records`}
                        />
                    ))}
                </div>

                <div className="evaluation-split-list">
                    {splits.map((split) => (
                        <article className="evaluation-split-row" key={split.name}>
                            <div className="evaluation-split-main">
                                <span className={`evaluation-swatch ${split.className}`} />
                                <div>
                                    <strong>{split.name}</strong>
                                    <span>{split.period}</span>
                                </div>
                            </div>

                            <div className="evaluation-split-count">
                                <strong>{split.records}</strong>
                                <span>{split.percentage.toFixed(2)}%</span>
                            </div>

                            <p>{split.description}</p>
                        </article>
                    ))}
                </div>
            </section>

            <section className="overview-grid">
                <article className="panel">
                    <div className="panel-heading">
                        <div>
                            <span className="panel-kicker">VALIDATION RESULTS</span>
                            <h3>Model comparison</h3>
                        </div>
                        <span className="panel-icon">
                            <Target size={18} />
                        </span>
                    </div>

                    <div className="performance-detail-row">
                        <span>Baseline validation MAE</span>
                        <strong>32.648 km</strong>
                    </div>

                    <div className="performance-detail-row">
                        <span>Tuned validation MAE</span>
                        <strong>31.789 km</strong>
                    </div>

                    <div className="performance-detail-row">
                        <span>Improvement</span>
                        <strong>2.63%</strong>
                    </div>

                    <p className="evaluation-small-note">
                        MAE measures the average absolute difference between
                        predicted and actual earthquake depth.
                    </p>
                </article>

                <article className="panel evaluation-protection-panel">
                    <div className="panel-heading">
                        <div>
                            <span className="panel-kicker">TEST INTEGRITY</span>
                            <h3>Final test protection</h3>
                        </div>
                        <span className="panel-icon">
                            <ShieldCheck size={18} />
                        </span>
                    </div>

                    <div className="evaluation-protection-icon">
                        <ShieldCheck size={27} />
                    </div>

                    <h4>Final test remains untouched</h4>

                    <p>
                        The 66,932 records from 2018–2026 have not been used
                        for model training or hyperparameter selection.
                    </p>

                    <span className="evaluation-protection-label">
                        <CheckCircle2 size={15} />
                        No final-test performance claimed
                    </span>
                </article>
            </section>

            <section className="panel evaluation-checks-panel">
                <div className="panel-heading">
                    <div>
                        <span className="panel-kicker">EVALUATION SAFEGUARDS</span>
                        <h3>Validation protocol checks</h3>
                    </div>
                    <span className="panel-icon">
                        <CheckCircle2 size={18} />
                    </span>
                </div>

                <div className="evaluation-check-list">
                    {checks.map((check) => (
                        <div className="evaluation-check-row" key={check.title}>
                            <span className="evaluation-check-icon">
                                <CheckCircle2 size={17} />
                            </span>

                            <div>
                                <strong>{check.title}</strong>
                                <p>{check.description}</p>
                            </div>
                        </div>
                    ))}
                </div>
            </section>

            <div className="dashboard-note">
                <div className="note-icon">
                    <ShieldCheck size={17} />
                </div>
                <p>
                    <strong>Research integrity:</strong> All reported model
                    comparison metrics on this page are validation results.
                    Final-test evaluation must be performed separately after
                    development decisions are complete.
                </p>
            </div>
        </div>
    )
}

export default Evaluation
