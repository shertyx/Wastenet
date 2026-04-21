import { useEffect, useState } from 'react'
import axios from 'axios'

interface HistoryRecord {
  id: string
  filename: string
  class: string
  confidence: number
  recyclable: boolean
  final_label: string
  timestamp: string
}

const EMOJI: Record<string, string> = {
  cardboard: '📦', glass: '🍾', metal: '🥫', paper: '📄', plastic: '🧴', trash: '🗑️',
}
const CLASS_COLOR: Record<string, string> = {
  cardboard: '#d97706', glass: '#3b82f6', metal: '#9ca3af',
  paper: '#eab308', plastic: '#f87171', trash: '#6b7280',
}

export default function History() {
  const [records, setRecords]       = useState<HistoryRecord[]>([])
  const [loading, setLoading]       = useState(true)
  const [minConf, setMinConf]       = useState(0)
  const [showClear, setShowClear]   = useState(false)

  async function load() {
    setLoading(true)
    const { data } = await axios.get<HistoryRecord[]>('/api/history')
    setRecords(data)
    setLoading(false)
  }

  async function clearHistory() {
    await axios.delete('/api/history')
    setRecords([])
    setShowClear(false)
  }

  useEffect(() => { load() }, [])

  const filtered = records.filter(r => r.confidence >= minConf / 100)

  const recyclableCount = filtered.filter(r => r.recyclable).length
  const avgConf = filtered.length
    ? (filtered.reduce((s, r) => s + r.confidence, 0) / filtered.length * 100).toFixed(1)
    : null

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">Historique</h1>
          <p className="text-gray-500 text-sm mt-1">Toutes les analyses effectuées</p>
        </div>
        {records.length > 0 && (
          <button onClick={() => setShowClear(true)}
            className="px-4 py-2 bg-red-600/70 hover:bg-red-600 text-white rounded-xl text-sm font-medium transition-colors">
            🗑 Vider
          </button>
        )}
      </div>

      {/* Confirm dialog */}
      {showClear && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center">
          <div className="bg-gray-900 border border-gray-700 rounded-2xl p-6 w-80 space-y-4 shadow-2xl">
            <p className="font-semibold text-lg">Vider l'historique ?</p>
            <p className="text-gray-400 text-sm">Cette action est irréversible — {records.length} analyse{records.length > 1 ? 's' : ''} supprimée{records.length > 1 ? 's' : ''}.</p>
            <div className="flex gap-3">
              <button onClick={() => setShowClear(false)}
                className="flex-1 py-2 rounded-xl bg-gray-800 hover:bg-gray-700 text-sm font-medium transition-colors">
                Annuler
              </button>
              <button onClick={clearHistory}
                className="flex-1 py-2 rounded-xl bg-red-600 hover:bg-red-500 text-white text-sm font-medium transition-colors">
                Confirmer
              </button>
            </div>
          </div>
        </div>
      )}

      {loading && (
        <div className="grid grid-cols-3 gap-4">
          {[...Array(3)].map((_, i) => <div key={i} className="skeleton h-20 rounded-2xl" />)}
        </div>
      )}

      {!loading && records.length === 0 && (
        <div className="text-center py-16 text-gray-600 border-2 border-dashed border-gray-800 rounded-2xl">
          <p className="text-4xl mb-3">📭</p>
          <p className="font-medium">Aucune analyse enregistrée</p>
          <p className="text-sm mt-1 text-gray-700">Lance une analyse dans l'onglet Analyze</p>
        </div>
      )}

      {!loading && records.length > 0 && (
        <>
          {/* KPIs */}
          <div className="grid grid-cols-3 gap-4">
            {[
              { label: 'Total',       value: filtered.length.toString(),       color: '#e5e7eb' },
              { label: '♻ Recyclables', value: recyclableCount.toString(),     color: '#22c55e' },
              { label: 'Conf. moyenne', value: avgConf ? `${avgConf}%` : '—', color: '#f59e0b' },
            ].map(({ label, value, color }) => (
              <div key={label} className="rounded-2xl border border-gray-800 bg-gray-900/60 p-4 text-center">
                <p className="text-gray-500 text-xs uppercase tracking-wider mb-1">{label}</p>
                <p className="text-2xl font-bold" style={{ color }}>{value}</p>
              </div>
            ))}
          </div>

          {/* Confidence filter */}
          <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-4 flex items-center gap-4">
            <span className="text-gray-400 text-sm whitespace-nowrap">Confiance min.</span>
            <input type="range" min={0} max={99} value={minConf} onChange={e => setMinConf(+e.target.value)}
              className="flex-1 accent-green-500" />
            <span className="text-green-400 font-mono text-sm w-12 text-right">≥ {minConf}%</span>
          </div>

          {/* Table */}
          <div className="rounded-2xl border border-gray-800 bg-gray-900/60 overflow-hidden">
            <table className="w-full text-sm">
              <thead className="bg-gray-800/50 text-gray-400 text-xs uppercase">
                <tr>
                  <th className="text-left px-4 py-3">Fichier</th>
                  <th className="text-left px-4 py-3">Classe</th>
                  <th className="text-right px-4 py-3">Confiance</th>
                  <th className="text-center px-4 py-3">Résultat</th>
                  <th className="text-right px-4 py-3">Date</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800">
                {filtered.map(r => (
                  <tr key={r.id} className="hover:bg-gray-800/30 transition-colors">
                    <td className="px-4 py-3 text-gray-300 max-w-36 truncate" title={r.filename}>
                      {r.filename}
                    </td>
                    <td className="px-4 py-3">
                      <span className="flex items-center gap-1.5 font-medium capitalize"
                        style={{ color: CLASS_COLOR[r.class] ?? '#e5e7eb' }}>
                        {EMOJI[r.class] ?? '▪'} {r.class}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right">
                      <span className={`font-mono text-sm ${
                        r.confidence > 0.8 ? 'text-green-400' :
                        r.confidence > 0.55 ? 'text-yellow-400' : 'text-red-400'}`}>
                        {(r.confidence * 100).toFixed(1)}%
                      </span>
                    </td>
                    <td className="px-4 py-3 text-center">
                      <span className={`px-2.5 py-1 rounded-full text-xs font-semibold ${
                        r.recyclable ? 'bg-green-900/60 text-green-300' : 'bg-red-900/60 text-red-300'}`}>
                        {r.recyclable ? '♻ Recyclable' : '🗑 Trash'}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right text-gray-500 text-xs">
                      {new Date(r.timestamp).toLocaleString('fr-FR', { dateStyle: 'short', timeStyle: 'short' })}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {filtered.length === 0 && (
              <p className="text-center text-gray-600 text-sm py-8">
                Aucune analyse avec confiance ≥ {minConf}%
              </p>
            )}
          </div>
        </>
      )}
    </div>
  )
}
