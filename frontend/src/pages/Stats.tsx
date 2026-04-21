import { useEffect, useState } from 'react'
import axios from 'axios'
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer, Legend } from 'recharts'

const COLORS = ['#22c55e', '#3b82f6', '#a3a3a3', '#eab308', '#ef4444', '#6b7280']

interface StatsData {
  report: string
  accuracy: number | null
}

interface ReportRow {
  class: string
  precision: string
  recall: string
  f1: string
  support: string
}

function parseReportRows(report: string): ReportRow[] {
  return report
    .split('\n')
    .filter(l => {
      const t = l.trim()
      return t && !t.startsWith('precision') && !t.includes('accuracy') && !t.includes('macro avg') && !t.includes('weighted avg')
    })
    .map(l => {
      const parts = l.trim().split(/\s+/)
      if (parts.length < 5) return null
      return { class: parts[0], precision: parts[1], recall: parts[2], f1: parts[3], support: parts[4] }
    })
    .filter((r): r is ReportRow => r !== null)
}

export default function Stats() {
  const [stats, setStats] = useState<StatsData | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [refreshing, setRefreshing] = useState(false)

  async function load() {
    setRefreshing(true)
    setError(null)
    try {
      const r = await axios.get<StatsData>('/api/stats')
      setStats(r.data)
    } catch (e: any) {
      setError(e.response?.data?.error ?? 'Erreur')
      setStats(null)
    } finally { setRefreshing(false) }
  }

  useEffect(() => { load() }, [])

  const header = (
    <div className="flex items-center justify-between">
      <h1 className="text-2xl font-bold">Statistiques</h1>
      <button onClick={load} disabled={refreshing}
        className="flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-medium bg-gray-800 hover:bg-gray-700 transition-colors disabled:opacity-50">
        <span className={refreshing ? 'animate-spin' : ''}>↻</span>
        Actualiser
      </button>
    </div>
  )

  if (error) {
    return (
      <div className="space-y-4">
        {header}
        <div className="bg-yellow-950 border border-yellow-800 rounded-xl p-6 text-yellow-300 text-sm">
          <p className="font-semibold mb-1">Évaluation non disponible</p>
          <p>{error}</p>
          <p className="mt-3 text-yellow-500">Lance l'entraînement depuis <a href="/setup" className="underline">Setup</a> — le rapport sera généré automatiquement.</p>
        </div>
      </div>
    )
  }

  if (!stats) {
    return (
      <div className="space-y-4">
        {header}
        <p className="text-gray-400 animate-pulse">Chargement…</p>
      </div>
    )
  }

  const rows = parseReportRows(stats.report)
  const pieData = rows.map(r => ({ name: r.class, value: parseFloat(r.f1) }))

  return (
    <div className="space-y-8">
      {header}

      {stats.accuracy !== null && (
        <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 text-center">
          <p className="text-gray-400 text-sm uppercase tracking-wide">Accuracy globale</p>
          <p className="text-5xl font-bold text-green-400 mt-2">{(stats.accuracy * 100).toFixed(1)}%</p>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
          <h2 className="text-lg font-semibold mb-4">F1-Score par classe</h2>
          <ResponsiveContainer width="100%" height={260}>
            <PieChart>
              <Pie
                data={pieData}
                cx="50%"
                cy="50%"
                outerRadius={90}
                dataKey="value"
                label={({ name, value }) => `${name} ${(value * 100).toFixed(0)}%`}
                labelLine={false}
              >
                {pieData.map((_, i) => (
                  <Cell key={i} fill={COLORS[i % COLORS.length]} />
                ))}
              </Pie>
              <Tooltip formatter={(v) => typeof v === 'number' ? `${(v * 100).toFixed(1)}%` : v} />
              <Legend />
            </PieChart>
          </ResponsiveContainer>
        </div>

        <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
          <h2 className="text-lg font-semibold mb-4">Rapport de classification</h2>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-gray-500 text-xs uppercase border-b border-gray-800">
                  <th className="text-left pb-3">Classe</th>
                  <th className="text-right pb-3">Precision</th>
                  <th className="text-right pb-3">Recall</th>
                  <th className="text-right pb-3">F1</th>
                  <th className="text-right pb-3">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800">
                {rows.map(r => (
                  <tr key={r.class} className="hover:bg-gray-800/50 transition-colors">
                    <td className="py-2.5 capitalize font-medium">{r.class}</td>
                    <td className="text-right text-gray-300">{r.precision}</td>
                    <td className="text-right text-gray-300">{r.recall}</td>
                    <td className="text-right text-green-400 font-semibold">{r.f1}</td>
                    <td className="text-right text-gray-500">{r.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {stats.accuracy !== null && (
            <p className="text-right text-gray-400 text-sm mt-3 pt-3 border-t border-gray-800">
              Accuracy : <span className="text-white font-semibold">{(stats.accuracy * 100).toFixed(1)}%</span>
            </p>
          )}
        </div>
      </div>
    </div>
  )
}
