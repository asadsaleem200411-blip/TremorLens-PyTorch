
import {
  Database,
  Globe2,
  SlidersHorizontal,
  BrainCircuit,
  Search,
  ChartNoAxesCombined,
  ShieldCheck,
  ArrowDown,
  CheckCircle2,
} from 'lucide-react'

const stages = [
  {
    number: '01',
    title: 'Dataset Preparation',
    icon: Database,
    description:
      'The project uses 187,980 USGS earthquake records collected between 2000 and 2026.',
    details: [
      'Target variable: depth_km',
      'Selected input features: geo_x, geo_y, geo_z, magnitude and mag_type',
      'Development data: 121,048 records',
      'Final test data: 66,932 records',
    ],
  },
  {
    number: '02',
    title: 'Geographic Feature Engineering',
    icon: Globe2,
    description:
      'Latitude and longitude are converted into three-dimensional unit-sphere coordinates.',
    details: [
      'geo_x = cos(latitude) × cos(longitude)',
      'geo_y = cos(latitude) × sin(longitude)',
      'geo_z = sin(latitude)',
      'This represents geographic position without treating longitude as a simple linear value.',
    ],
  },
  {
    number: '03',
    title: 'Data Preprocessing',
    icon: SlidersHorizontal,
    description:
      'A preprocessing pipeline prepares numerical and categorical inputs for the neural network.',
    details: [
      'StandardScaler scales numerical features.',
      'OneHotEncoder converts mag_type into numerical features.',
      'ColumnTransformer combines both transformations.',
      'Preprocessing is fitted using training data only.',
    ],
  },
  {
    number: '04',
    title: 'Neural Network Training',
    icon: BrainCircuit,
    description:
      'A feed-forward neural network learns relationships between earthquake characteristics and reported depth.',
    details: [
      'Framework: PyTorch',
      'Architecture: 64 neurons followed by 32 neurons',
      'Output: estimated earthquake depth',
      'Target scaling is used during model training.',
    ],
  },
  {
    number: '05',
    title: 'Hyperparameter Optimization',
    icon: Search,
    description:
      'Optuna is used to search for a better neural network configuration.',
    details: [
      'Optimization trials: 10',
      'Best learning rate: 0.00683047',
      'Best batch size: 512',
      'Best epoch: 49',
    ],
  },
  {
    number: '06',
    title: 'Model Evaluation',
    icon: ChartNoAxesCombined,
    description:
      'The baseline and tuned models are compared using validation Mean Absolute Error.',
    details: [
      'Baseline validation MAE: 32.648 km',
      'Tuned validation MAE: 31.789 km',
      'Validation improvement: approximately 2.63%',
      'Lower MAE indicates more accurate predictions on the validation data.',
    ],
  },
]

function MethodologyStage({ stage, isLast }) {
  const Icon = stage.icon

  return (
    <div className="methodology-stage">
      <div className="methodology-stage-marker">
        <div className="methodology-stage-icon">
          <Icon size={20} />
        </div>
        {!isLast && <div className="methodology-stage-line" />}
      </div>

      <div className="methodology-stage-card">
        <div className="methodology-stage-heading">
          <span className="methodology-stage-number">{stage.number}</span>
          <h3>{stage.title}</h3>
        </div>

        <p className="methodology-stage-description">
          {stage.description}
        </p>

        <div className="methodology-stage-details">
          {stage.details.map((detail) => (
            <div className="methodology-detail" key={detail}>
              <CheckCircle2 size={15} />
              <span>{detail}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

export default function Methodology() {
  return (
    <div className="page-container methodology-page">
      <section className="page-heading">
        <div>
          <span className="section-eyebrow">MODEL DEVELOPMENT</span>
          <h2>Project Methodology</h2>
          <p>
            From earthquake data preparation to neural network evaluation,
            explore the complete TremorLens-PyTorch workflow.
          </p>
        </div>
      </section>

      <section className="methodology-overview">
        <div className="methodology-overview-card">
          <span className="methodology-overview-label">DATASET</span>
          <strong>187,980</strong>
          <span>USGS earthquake records</span>
        </div>

        <div className="methodology-overview-card">
          <span className="methodology-overview-label">INPUT FEATURES</span>
          <strong>05</strong>
          <span>Selected model features</span>
        </div>

        <div className="methodology-overview-card">
          <span className="methodology-overview-label">FRAMEWORK</span>
          <strong>PyTorch</strong>
          <span>Deep learning model</span>
        </div>

        <div className="methodology-overview-card">
          <span className="methodology-overview-label">OPTIMIZATION</span>
          <strong>Optuna</strong>
          <span>10 optimization trials</span>
        </div>
      </section>

      <section className="methodology-workflow-panel">
        <div className="panel-heading">
          <div>
            <span className="section-eyebrow">END-TO-END PROCESS</span>
            <h3>Machine Learning Workflow</h3>
          </div>
          <span className="methodology-stage-count">06 STAGES</span>
        </div>

        <div className="methodology-timeline">
          {stages.map((stage, index) => (
            <MethodologyStage
              key={stage.number}
              stage={stage}
              isLast={index === stages.length - 1}
            />
          ))}
        </div>
      </section>

      <section className="methodology-protection">
        <div className="methodology-protection-icon">
          <ShieldCheck size={23} />
        </div>

        <div>
          <span className="section-eyebrow">VALIDATION INTEGRITY</span>
          <h3>Final Test Data Protection</h3>
          <p>
            The 66,932 records from 2018–2026 are reserved for final
            evaluation. They have not been used for model training,
            preprocessing fitting or hyperparameter selection.
          </p>
          <div className="methodology-protection-status">
            <CheckCircle2 size={15} />
            Final test data remains untouched.
          </div>
        </div>
      </section>

      <div className="methodology-footer-note">
        <ArrowDown size={15} />
        <span>
          All reported model comparison results on this page are validation
          results, not final test results.
        </span>
      </div>
    </div>
  )
}
