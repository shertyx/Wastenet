import { useEffect, useRef, useState } from 'react'
import axios from 'axios'
import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis, ResponsiveContainer,
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, Cell,
} from 'recharts'
import TT from '../components/Tooltip'

const TIPS = {
  accuracy:   "Pourcentage d'images correctement classées sur l'ensemble de validation. Ex : 85% = 85 images sur 100 bien identifiées.",
  macroF1:    "Moyenne du F1-Score de chaque classe sans tenir compte du nombre d'images. Idéal pour détecter si le modèle est mauvais sur une classe spécifique.",
  weightedF1: "Moyenne du F1-Score pondérée par le nombre d'images de chaque classe. Reflète mieux les performances globales sur des datasets déséquilibrés.",
  precision:  "Sur toutes les fois où le modèle a dit 'c'est du plastique', combien de fois avait-il raison ? Précision élevée = peu de fausses alarmes.",
  recall:     "Sur toutes les images qui SONT du plastique, combien le modèle en a-t-il trouvé ? Rappel élevé = peu d'oublis.",
  f1:         "Équilibre entre Précision et Rappel. C'est la métrique principale : un F1 de 1.0 est parfait, 0.0 est catastrophique.",
  confusion:  "Chaque cellule montre combien d'images d'une classe ont été prédites comme une autre. La diagonale = bonnes prédictions. Plus c'est vert sur la diagonale, mieux c'est.",
  radar:      "Vue d'ensemble des 3 métriques pour chaque classe. Une forme pleine et régulière = le modèle est bon partout.",
}

const CLASS_COLOR: Record<string, string> = {
  cardboard: '#d97706', glass: '#3b82f6', metal: '#9ca3af',
  paper: '#eab308', plastic: '#f87171', trash: '#6b7280',
}
const METRIC_COLOR = { precision: '#3b82f6', recall: '#f59e0b', f1: '#22c55e' }

const EMOJI: Record<string, string> = {
  cardboard: '📦', glass: '🍾', metal: '🥫', paper: '📄', plastic: '🧴', trash: '🗑️',
}

interface StatsData { report: string; accuracy: number | null }
interface Row { cls: string; precision: number; recall: number; f1: number; support: number }

function parseRows(report: string): Row[] {
  return report.split('\n')
    .filter(l => {
      const t = l.trim()
      return t && !t.startsWith('precision') && !t.includes('accuracy')
        && !t.includes('macro avg') && !t.includes('weighted avg')
    })
    .map(l => {
      const p = l.trim().split(/\s+/)
      if (p.length < 5) return null
      return { cls: p[0], precision: +p[1], recall: +p[2], f1: +p[3], support: +p[4] }
    })
    .filter((r): r is Row => r !== null)
}

function parseSummary(report: string) {
  let macroF1 = 0, weightedF1 = 0
  for (const line of report.split('\n')) {
    if (line.includes('macro avg'))    { const p = line.trim().split(/\s+/); macroF1    = +p[p.length - 2] }
    if (line.includes('weighted avg')) { const p = line.trim().split(/\s+/); weightedF1 = +p[p.length - 2] }
  }
  return { macroF1, weightedF1 }
}

function MiniBar({ value, color }: { value: number; color: string }) {
  return (
    <div className="flex items-center gap-2">
      <div className="flex-1 h-1.5 bg-gray-800 rounded-full overflow-hidden">
        <div className="h-full rounded-full transition-all duration-700"
          style={{ width: `${value * 100}%`, backgroundColor: color }} />
      </div>
      <span className="text-xs w-10 text-right font-mono" style={{ color }}>
        {(value * 100).toFixed(1)}%
      </span>
    </div>
  )
}

function ClassCard({ row }: { row: Row }) {
  const color = CLASS_COLOR[row.cls] ?? '#22c55e'
  const best = Math.max(row.precision, row.recall, row.f1)
  return (
    <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-4 space-y-3 hover:border-gray-700 transition-colors">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="text-xl">{EMOJI[row.cls] ?? '▪'}</span>
          <span className="font-semibold capitalize text-sm">{row.cls}</span>
        </div>
        <span className="text-xs text-gray-600">{row.support} imgs</span>
      </div>
      <div className="w-full h-0.5 rounded-full" style={{ backgroundColor: color + '40' }} />
      <div className="space-y-2">
        {(['precision', 'recall', 'f1'] as const).map(k => (
          <div key={k} className="flex items-center gap-1.5">
            <span className="text-gray-500 text-xs capitalize shrink-0">{k === 'f1' ? 'F1-Score' : k}</span>
            <TT text={TIPS[k]} />
            <div className="flex-1 h-1.5 bg-gray-800 rounded-full overflow-hidden">
              <div className="h-full rounded-full transition-all duration-700"
                style={{
                  width: `${row[k] * 100}%`,
                  backgroundColor: row[k] === best ? color : METRIC_COLOR[k] + '80',
                }} />
            </div>
            <span className="text-xs w-10 text-right font-mono font-semibold"
              style={{ color: row[k] === best ? color : '#6b7280' }}>
              {(row[k] * 100).toFixed(1)}%
            </span>
          </div>
        ))}
      </div>
    </div>
  )
}

export default function Stats() {
  const [stats, setStats]     = useState<StatsData | null>(null)
  const [error, setError]     = useState<string | null>(null)
  const [refreshing, setRefreshing] = useState(false)
  const [exporting, setExporting]   = useState(false)
  const contentRef = useRef<HTMLDivElement>(null)

  async function exportPDF() {
    if (!contentRef.current) return
    setExporting(true)
    try {
      const { default: jsPDF }       = await import('jspdf')
      const { default: html2canvas } = await import('html2canvas')
      const canvas = await html2canvas(contentRef.current, {
        backgroundColor: '#030712', scale: 2, useCORS: true, logging: false,
      })
      const pdf = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' })
      const w   = pdf.internal.pageSize.getWidth()
      const h   = (canvas.height * w) / canvas.width
      const pageH = pdf.internal.pageSize.getHeight()
      let y = 0
      while (y < h) {
        if (y > 0) pdf.addPage()
        const srcY = (y / h) * canvas.height
        const sliceH = Math.min((pageH / h) * canvas.height, canvas.height - srcY)
        const sliceCanvas = document.createElement('canvas')
        sliceCanvas.width = canvas.width; sliceCanvas.height = sliceH
        sliceCanvas.getContext('2d')!.drawImage(canvas, 0, srcY, canvas.width, sliceH, 0, 0, canvas.width, sliceH)
        pdf.addImage(sliceCanvas.toDataURL('image/png'), 'PNG', 0, 0, w, (sliceH * w) / canvas.width)
        y += pageH
      }
      pdf.save(`wastenet-rapport-${new Date().toISOString().slice(0, 10)}.pdf`)
    } finally { setExporting(false) }
  }

  async function load() {
    setRefreshing(true); setError(null)
    try {
      const r = await axios.get<StatsData>('/api/stats')
      setStats(r.data)
    } catch (e: any) {
      setError(e.response?.data?.error ?? 'Erreur'); setStats(null)
    } finally { setRefreshing(false) }
  }

  useEffect(() => { load() }, [])

  const header = (
    <div className="flex items-center justify-between">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Statistiques</h1>
        <p className="text-gray-500 text-sm mt-1">Performance du modèle WasteNet</p>
      </div>
      <div className="flex gap-2">
        {stats && (
          <button onClick={exportPDF} disabled={exporting}
            className="flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-medium bg-gray-800 hover:bg-gray-700 transition-colors disabled:opacity-50">
            {exporting ? <span className="w-3 h-3 border border-gray-400/30 border-t-gray-300 rounded-full animate-spin" /> : '📥'}
            {exporting ? 'Export…' : 'PDF'}
          </button>
        )}
        <button onClick={load} disabled={refreshing}
          className="flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-medium bg-gray-800 hover:bg-gray-700 transition-colors disabled:opacity-50">
          <span className={refreshing ? 'animate-spin inline-block' : ''}>↻</span>
          Actualiser
        </button>
      </div>
    </div>
  )

  if (error) return (
    <div className="space-y-4">
      {header}
      <div className="bg-yellow-950 border border-yellow-800 rounded-xl p-6 text-yellow-300 text-sm">
        <p className="font-semibold mb-1">Évaluation non disponible</p>
        <p>{error}</p>
        <p className="mt-3 text-yellow-500">Lance l'entraînement depuis <a href="/setup" className="underline">Setup</a> — le rapport sera généré automatiquement.</p>
      </div>
    </div>
  )

  if (!stats) return (
    <div className="space-y-4">
      {header}
      <div className="grid grid-cols-3 gap-4">
        {[...Array(3)].map((_, i) => <div key={i} className="skeleton h-24 rounded-2xl" />)}
      </div>
    </div>
  )

  const rows = parseRows(stats.report)
  const { macroF1, weightedF1 } = parseSummary(stats.report)

  const barData = rows.map(r => ({
    name: r.cls,
    Precision: +(r.precision * 100).toFixed(1),
    Recall:    +(r.recall    * 100).toFixed(1),
    'F1-Score':+(r.f1        * 100).toFixed(1),
  }))

  const radarData = rows.map(r => ({
    cls: r.cls,
    precision: +(r.precision * 100).toFixed(1),
    recall:    +(r.recall    * 100).toFixed(1),
    f1:        +(r.f1        * 100).toFixed(1),
  }))

  return (
    <div className="space-y-8">
      {header}
      <div ref={contentRef} className="space-y-8">

      {/* ── KPI row ── */}
      <div className="grid grid-cols-3 gap-4">
        {[
          { label: 'Accuracy', value: stats.accuracy, color: '#22c55e', tip: TIPS.accuracy },
          { label: 'Macro F1', value: macroF1,        color: '#3b82f6', tip: TIPS.macroF1 },
          { label: 'Weighted F1', value: weightedF1,  color: '#f59e0b', tip: TIPS.weightedF1 },
        ].map(({ label, value, color, tip }) => (
          <div key={label} className="rounded-2xl border border-gray-800 bg-gray-900/60 p-5 text-center">
            <p className="text-gray-500 text-xs uppercase tracking-wider mb-2 flex items-center justify-center gap-1">{label}<TT text={tip} /></p>
            <p className="text-4xl font-bold" style={{ color }}>
              {value !== null ? `${(value * 100).toFixed(1)}%` : '—'}
            </p>
          </div>
        ))}
      </div>

      {/* ── Class cards ── */}
      <div>
        <p className="text-gray-500 text-xs uppercase tracking-wider mb-3">Par classe</p>
        <div className="grid grid-cols-2 lg:grid-cols-3 gap-3">
          {rows.map(r => <ClassCard key={r.cls} row={r} />)}
        </div>
      </div>

      {/* ── Grouped bar chart ── */}
      <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-5">
        <p className="text-gray-500 text-xs uppercase tracking-wider mb-4 flex items-center gap-1">Précision / Rappel / F1 par classe<TT text="Comparaison des 3 métriques pour chaque classe de déchet. La Précision mesure les fausses alarmes, le Rappel mesure les oublis, le F1 équilibre les deux." /></p>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={barData} margin={{ top: 4, right: 8, left: -16, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
            <XAxis dataKey="name" tick={{ fill: '#6b7280', fontSize: 11 }} />
            <YAxis domain={[0, 100]} tick={{ fill: '#6b7280', fontSize: 11 }} unit="%" />
            <Tooltip
              contentStyle={{ background: '#111827', border: '1px solid #1f2937', borderRadius: 12 }}
              labelStyle={{ color: '#e5e7eb', fontWeight: 600 }}
              formatter={(v: any) => `${v}%`}
            />
            <Legend wrapperStyle={{ fontSize: 12, color: '#9ca3af' }} />
            <Bar dataKey="Precision" fill={METRIC_COLOR.precision} radius={[4,4,0,0]} maxBarSize={18} />
            <Bar dataKey="Recall"    fill={METRIC_COLOR.recall}    radius={[4,4,0,0]} maxBarSize={18} />
            <Bar dataKey="F1-Score"  fill={METRIC_COLOR.f1}        radius={[4,4,0,0]} maxBarSize={18} />
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* ── Radar chart ── */}
      <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-5">
        <p className="text-gray-500 text-xs uppercase tracking-wider mb-4 flex items-center gap-1">Radar F1 par classe<TT text={TIPS.radar} /></p>
        <ResponsiveContainer width="100%" height={300}>
          <RadarChart data={radarData}>
            <PolarGrid stroke="#1f2937" />
            <PolarAngleAxis dataKey="cls" tick={{ fill: '#6b7280', fontSize: 11 }} />
            <Radar name="F1-Score"  dataKey="f1"        stroke="#22c55e" fill="#22c55e" fillOpacity={0.15} />
            <Radar name="Precision" dataKey="precision" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.10} />
            <Radar name="Recall"    dataKey="recall"    stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.10} />
            <Legend wrapperStyle={{ fontSize: 12, color: '#9ca3af' }} />
            <Tooltip
              contentStyle={{ background: '#111827', border: '1px solid #1f2937', borderRadius: 12 }}
              formatter={(v: any) => `${v}%`}
            />
          </RadarChart>
        </ResponsiveContainer>
      </div>

      {/* ── Confusion matrix ── */}
      <ConfusionMatrix />
      </div>
    </div>
  )
}

function ConfusionMatrix() {
  const [ok, setOk] = useState<boolean | null>(null)
  useEffect(() => {
    fetch('/api/confusion-matrix').then(r => setOk(r.ok)).catch(() => setOk(false))
  }, [])
  if (ok === false) return null
  return (
    <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-5">
      <p className="text-gray-500 text-xs uppercase tracking-wider mb-4 flex items-center gap-1">Matrice de confusion<TT text={TIPS.confusion} /></p>
      {ok === null ? (
        <div className="skeleton h-64 rounded-xl" />
      ) : (
        <img src="/api/confusion-matrix" alt="Matrice de confusion"
          className="w-full max-w-lg mx-auto rounded-xl" />
      )}
    </div>
  )
}
