
import {
  Activity,
  BrainCircuit,
  ChartLine,
  ClipboardCheck,
  BookOpen,
  Gauge,
  X,
  Zap,
} from 'lucide-react'

const navigation = [
  { label: 'Overview', icon: Activity, section: 'MAIN' },
  { label: 'Depth Estimator', icon: Zap },
  { label: 'Model Performance', icon: ChartLine, section: 'ANALYTICS' },
  { label: 'Model Insights', icon: BrainCircuit },
  { label: 'Evaluation', icon: ClipboardCheck },
  { label: 'Methodology', icon: BookOpen, section: 'PROJECT' },
  { label: 'System Monitor', icon: Gauge },
]

function Sidebar({ activePage, onNavigate, isOpen, onClose }) {
  return (
    <>
      {isOpen && (
        <button
          className="sidebar-backdrop"
          aria-label="Close navigation"
          onClick={onClose}
        />
      )}

      <aside className={`sidebar ${isOpen ? 'sidebar-open' : ''}`}>
        <div className="sidebar-brand">
          <div className="brand-mark">
            <Activity size={21} strokeWidth={2.4} />
          </div>

          <div className="brand-copy">
            <span className="brand-name">TremorLens</span>
            <span className="brand-edition">PYTORCH EDITION</span>
          </div>

          <button
            className="mobile-close"
            onClick={onClose}
            aria-label="Close sidebar"
          >
            <X size={19} />
          </button>
        </div>

        <div className="workspace-label">WORKSPACE</div>

        <nav className="sidebar-navigation" aria-label="Main navigation">
          {navigation.map((item) => {
            const Icon = item.icon
            const isActive = activePage === item.label

            return (
              <div key={item.label}>
                {item.section && (
                  <div className="navigation-section">{item.section}</div>
                )}

                <button
                  className={`nav-item ${isActive ? 'nav-item-active' : ''}`}
                  onClick={() => {
                    onNavigate(item.label)
                    onClose()
                  }}
                  aria-current={isActive ? 'page' : undefined}
                >
                  <Icon size={18} strokeWidth={1.9} />
                  <span>{item.label}</span>
                  {isActive && <span className="nav-active-indicator" />}
                </button>
              </div>
            )
          })}
        </nav>
      </aside>
    </>
  )
}

export default Sidebar
