
import { ChevronRight, Menu, Moon, Sun } from 'lucide-react'

function Header({ title, onMenuClick, theme, onToggleTheme, apiStatus }) {
  const isLight = theme === 'light'

  const statusLabel = {
    checking: 'Checking API',
    connected: 'API Connected',
    disconnected: 'API Disconnected',
  }

  return (
    <header className="topbar">
      <div className="topbar-left">
        <button
          className="icon-button mobile-menu"
          onClick={onMenuClick}
          aria-label="Open navigation"
        >
          <Menu size={20} />
        </button>

        <div className="breadcrumb">
          <span className="breadcrumb-root">Workspace</span>
          <ChevronRight size={14} />
          <span className="breadcrumb-current">{title}</span>
        </div>
      </div>

      <div className="topbar-actions">
        <div
          className={`header-api-status header-api-${apiStatus}`}
          role="status"
          aria-live="polite"
        >
          <span className={`status-dot status-dot-${apiStatus}`} />
          <span>{statusLabel[apiStatus] || 'Checking API'}</span>
        </div>

        <button
          className="icon-button theme-toggle"
          onClick={onToggleTheme}
          aria-label={isLight ? 'Switch to dark mode' : 'Switch to light mode'}
          title={isLight ? 'Dark mode' : 'Light mode'}
        >
          {isLight ? <Moon size={19} /> : <Sun size={19} />}
        </button>

        <div className="user-avatar" aria-label="Project workspace">
          TM
        </div>
      </div>
    </header>
  )
}

export default Header
