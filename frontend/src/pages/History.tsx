import { useEffect, useState } from 'react'
import axios from 'axios'

interface HistoryRecord {
  id: string
  filename: string
  class: string
  confidence: number
  recyclable: boolean
  final_label: string
  weight: number
  volume: number
  timestamp: string
}

export default function History() {
  const [records, setRecords] = useState<HistoryRecord[]>([])
  const [loading, setLoading] = useState(true)

  async function load() {
    setLoading(true)
    const { data } = await axios.get<HistoryRecord[]>('/api/history')
    setRecords(data)
    setLoading(false)
  }

  async function clearHistory() {
    await axios.delete('/api/history')
    setRecords([])
  }

  useEffect(() => { load() }, [])

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-2xl font-bold">Historique</h1>
        <div className="flex items-center gap-3">
          {records.length > 0 && (
            <span className="text-gray-500 text-sm">{records.length} analyse{records.length > 1 ? 's' : ''}</span>
          )}
          {records.length > 0 && (
            <button
              onClick={clearHistory}
              className="px-4 py-2 bg-red-600 hover:bg-red-700 text-white rounded-lg text-sm font-medium transition-colors"
            >
              🗑 Vider
            </button>
          )}
        </div>
      </div>

      {loading && <p className="text-gray-400 animate-pulse text-sm">Chargement…</p>}

      {!loading && records.length === 0 && (
        <div className="text-center py-16 text-gray-600 border-2 border-dashed border-gray-800 rounded-xl">
          <p className="text-4xl mb-3">📭</p>
          <p>Aucune analyse enregistrée</p>
          <p className="text-sm mt-1 text-gray-700">Lance une analyse dans l'onglet Analyze</p>
        </div>
      )}

      {records.length > 0 && (
        <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
          <table className="w-full text-sm">
            <thead className="bg-gray-800/50 text-gray-400 text-xs uppercase">
              <tr>
                <th className="text-left px-4 py-3">Fichier</th>
                <th className="text-left px-4 py-3">Classe</th>
                <th className="text-right px-4 py-3">Confiance</th>
                <th className="text-center px-4 py-3">Résultat</th>
                <th className="text-right px-4 py-3">Poids</th>
                <th className="text-right px-4 py-3">Volume</th>
                <th className="text-right px-4 py-3">Date</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-800">
              {records.map(r => (
                <tr key={r.id} className="hover:bg-gray-800/30 transition-colors">
                  <td className="px-4 py-3 text-gray-300 max-w-36 truncate" title={r.filename}>{r.filename}</td>
                  <td className="px-4 py-3 capitalize font-medium">{r.class}</td>
                  <td className="px-4 py-3 text-right text-gray-400">{(r.confidence * 100).toFixed(1)}%</td>
                  <td className="px-4 py-3 text-center">
                    <span className={`px-2 py-1 rounded-full text-xs font-semibold ${r.recyclable ? 'bg-green-900 text-green-300' : 'bg-red-900 text-red-300'}`}>
                      {r.recyclable ? '♻ Recyclable' : '🗑 Trash'}
                    </span>
                  </td>
                  <td className="px-4 py-3 text-right text-gray-400">{r.weight.toFixed(1)} g</td>
                  <td className="px-4 py-3 text-right text-gray-400">{r.volume.toFixed(1)} cm³</td>
                  <td className="px-4 py-3 text-right text-gray-500 text-xs">
                    {new Date(r.timestamp).toLocaleString('fr-FR', { dateStyle: 'short', timeStyle: 'short' })}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
