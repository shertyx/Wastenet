import { BrowserRouter, NavLink, Route, Routes, Navigate } from 'react-router-dom'
import Analyze from './pages/Analyze'
import Stats from './pages/Stats'
import History from './pages/History'

export default function App() {
  return (
    <BrowserRouter>
      <div className="min-h-screen bg-gray-950 text-gray-100">
        <nav className="bg-gray-900 border-b border-gray-800 px-6 py-3 flex gap-6 items-center">
          <span className="text-green-400 font-bold text-lg mr-4">♻ SortedWaste</span>
          {[
            { label: 'Analyze', path: '/analyze' },
            { label: 'Stats', path: '/stats' },
            { label: 'History', path: '/history' },
          ].map(({ label, path }) => (
            <NavLink
              key={path}
              to={path}
              className={({ isActive }) =>
                `text-sm font-medium transition-colors ${isActive ? 'text-green-400' : 'text-gray-400 hover:text-white'}`
              }
            >
              {label}
            </NavLink>
          ))}
        </nav>
        <main className="max-w-5xl mx-auto px-6 py-8">
          <Routes>
            <Route path="/" element={<Navigate to="/analyze" replace />} />
            <Route path="/analyze" element={<Analyze />} />
            <Route path="/stats" element={<Stats />} />
            <Route path="/history" element={<History />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  )
}
