
import {
    BrainCircuit,
    Database,
    GitBranch,
    Layers3,
    MapPin,
    SlidersHorizontal,
    Target,
    Workflow,
} from 'lucide-react'

const features = [
    {
        name: 'geo_x',
        description: 'Geographic position on the X axis.',
    },
    {
        name: 'geo_y',
        description: 'Geographic position on the Y axis.',
    },
    {
        name: 'geo_z',
        description: 'Geographic position on the Z axis.',
    },
    {
        name: 'magnitude',
        description: 'Reported earthquake magnitude.',
    },
    {
        name: 'mag_type',
        description: 'Categorical magnitude measurement type.',
    },
]

const stages = [
    {
        number: '01',
        title: 'Earthquake input',
        description: 'Latitude, longitude, magnitude and magnitude type.',
        icon: MapPin,
    },
    {
        number: '02',
        title: 'Feature engineering',
        description: 'Convert coordinates into three-dimensional unit-sphere features.',
        icon: GitBranch,
    },
    {
        number: '03',
        title: 'Preprocessing',
        description: 'Scale numerical features and encode magnitude type.',
        icon: SlidersHorizontal,
    },
    {
        number: '04',
        title: 'Neural network',
        description: 'Process the prepared features through hidden layers.',
        icon: BrainCircuit,
    },
    {
        number: '05',
        title: 'Depth estimate',
        description: 'Convert the model output back into kilometres.',
        icon: Target,
    },
]

function ModelInsights() {
    return (
        <div className="insights-page">
            <section className="section-heading">
                <div>
                    <h2>Inside the neural network</h2>
                    <p>
                        Explore how TremorLens transforms earthquake information
                        into an estimated depth.
                    </p>
                </div>

                <span className="data-period">
                    <span className="status-dot status-dot-violet" />
                    PYTORCH MODEL
                </span>
            </section>

            <section className="insights-hero panel">
                <div className="insights-hero-icon">
                    <BrainCircuit size={30} />
                </div>

                <div>
                    <span className="panel-kicker">MODEL ARCHITECTURE</span>
                    <h3>Optuna-tuned neural network</h3>
                    <p>
                        A feed-forward neural network trained to estimate earthquake
                        depth from geographic and magnitude information.
                    </p>
                </div>
            </section>

            <section className="insights-section">
                <div className="panel-heading">
                    <div>
                        <span className="panel-kicker">NETWORK STRUCTURE</span>
                        <h3>How the layers connect</h3>
                    </div>

                    <span className="panel-icon">
                        <Layers3 size={18} />
                    </span>
                </div>

                <div className="architecture-flow">
                    <div className="architecture-node">
                        <span className="architecture-node-label">INPUT</span>
                        <strong>Prepared features</strong>
                        <span>Numerical + categorical</span>
                    </div>

                    <div className="architecture-connector">
                        <span />
                    </div>

                    <div className="architecture-node architecture-node-hidden">
                        <span className="architecture-node-label">HIDDEN LAYER 1</span>
                        <strong>64 neurons</strong>
                        <span>Learn feature patterns</span>
                    </div>

                    <div className="architecture-connector">
                        <span />
                    </div>

                    <div className="architecture-node architecture-node-hidden">
                        <span className="architecture-node-label">HIDDEN LAYER 2</span>
                        <strong>32 neurons</strong>
                        <span>Learn deeper patterns</span>
                    </div>

                    <div className="architecture-connector">
                        <span />
                    </div>

                    <div className="architecture-node architecture-node-output">
                        <span className="architecture-node-label">OUTPUT</span>
                        <strong>1 value</strong>
                        <span>Estimated depth (km)</span>
                    </div>
                </div>

                <p className="insights-caption">
                    Simplified representation of the selected [64, 32] architecture.
                </p>
            </section>

            <section className="overview-grid">
                <article className="panel">
                    <div className="panel-heading">
                        <div>
                            <span className="panel-kicker">MODEL INPUTS</span>
                            <h3>Five input features</h3>
                        </div>

                        <span className="panel-icon">
                            <Database size={18} />
                        </span>
                    </div>

                    <div className="insights-feature-list">
                        {features.map((feature) => (
                            <div className="insights-feature-row" key={feature.name}>
                                <code>{feature.name}</code>
                                <span>{feature.description}</span>
                            </div>
                        ))}
                    </div>
                </article>

                <article className="panel">
                    <div className="panel-heading">
                        <div>
                            <span className="panel-kicker">MODEL CONFIGURATION</span>
                            <h3>Selected settings</h3>
                        </div>

                        <span className="panel-icon">
                            <SlidersHorizontal size={18} />
                        </span>
                    </div>

                    <div className="performance-detail-row">
                        <span>Framework</span>
                        <strong>PyTorch</strong>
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
                        <span>Optuna trials</span>
                        <strong>10</strong>
                    </div>
                </article>
            </section>

            <section className="panel insights-workflow">
                <div className="panel-heading">
                    <div>
                        <span className="panel-kicker">PREDICTION PIPELINE</span>
                        <h3>From earthquake data to depth estimate</h3>
                    </div>

                    <span className="panel-icon">
                        <Workflow size={18} />
                    </span>
                </div>

                <div className="insights-stages">
                    {stages.map((stage) => {
                        const Icon = stage.icon

                        return (
                            <div className="insights-stage" key={stage.number}>
                                <div className="insights-stage-number">
                                    {stage.number}
                                </div>

                                <div className="insights-stage-icon">
                                    <Icon size={19} />
                                </div>

                                <div className="insights-stage-content">
                                    <strong>{stage.title}</strong>
                                    <p>{stage.description}</p>
                                </div>
                            </div>
                        )
                    })}
                </div>
            </section>

            <div className="dashboard-note">
                <div className="note-icon">
                    <BrainCircuit size={17} />
                </div>

                <p>
                    <strong>Important:</strong> The model produces an estimated
                    earthquake depth. This estimate is distinct from the official
                    depth reported by the earthquake data provider. The architecture
                    shown represents the selected tuned configuration.
                </p>
            </div>
        </div>
    )
}

export default ModelInsights
