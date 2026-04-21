import { useEffect, useState } from 'react'
import { BrowserRouter, NavLink, Route, Routes, Navigate } from 'react-router-dom'
import axios from 'axios'
import Analyze from './pages/Analyze'
import Stats from './pages/Stats'
import History from './pages/History'
import Setup from './pages/Setup'

export default function App() {
  const [modelTrained, setModelTrained] = useState<boolean | null>(null)

  useEffect(() => {
    function check() {
      axios.get('/api/model/status')
        .then(r => setModelTrained(r.data.trained))
        .catch(() => setModelTrained(false))
    }
    check()
    const id = window.setInterval(check, 5000)
    return () => clearInterval(id)
  }, [])

  return (
    <BrowserRouter>
      <div className="min-h-screen bg-gray-950 text-gray-100">
        <nav className="bg-gray-900 border-b border-gray-800 px-6 py-3 flex items-center gap-1">
          <span className="text-green-400 font-bold text-lg mr-5">♻ SortedWaste</span>

          {[
            { label: 'Analyze', path: '/analyze' },
            { label: 'Stats',   path: '/stats'   },
            { label: 'History', path: '/history' },
          ].map(({ label, path }) => (
            <NavLink
              key={path}
              to={path}
              className={({ isActive }) =>
                `px-3 py-1.5 rounded-md text-sm font-medium transition-colors ${isActive ? 'bg-gray-800 text-white' : 'text-gray-400 hover:text-white'}`
              }
            >
              {label}
            </NavLink>
          ))}

          <div className="ml-auto flex items-center gap-3">
            {/* Model status dot */}
            <div className="flex items-center gap-1.5 text-xs text-gray-500">
              <span
                className={`w-2 h-2 rounded-full ${
                  modelTrained === null ? 'bg-gray-600' :
                  modelTrained ? 'bg-green-500' : 'bg-red-500 animate-pulse'
                }`}
              />
              {modelTrained === null ? '' : modelTrained ? 'Modèle prêt' : 'Modèle manquant'}
            </div>

            <NavLink
              to="/setup"
              className={({ isActive }) =>
                `px-3 py-1.5 rounded-md text-sm font-medium transition-colors ${isActive ? 'bg-gray-800 text-white' : 'text-gray-400 hover:text-white'}`
              }
            >
              ⚙ Setup
            </NavLink>
          </div>
        </nav>

        <main className="max-w-5xl mx-auto px-6 py-8">
          <Routes>
            <Route path="/"        element={<Navigate to="/analyze" replace />} />
            <Route path="/analyze" element={<Analyze />} />
            <Route path="/stats"   element={<Stats />} />
            <Route path="/history" element={<History />} />
            <Route path="/setup"   element={<Setup />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  )
}
