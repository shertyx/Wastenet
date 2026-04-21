import { useEffect, useRef, useState, useCallback } from 'react'
import axios from 'axios'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts'

interface TrainRun { run: number; best_accuracy: number; epochs_run: number; trained_at: string }
interface AugPreview { label: string; image: string }

interface TrainState {
  status: 'idle' | 'training' | 'done' | 'error'
  epoch: number; total_epochs: number
  train_loss: number | null; val_loss: number | null
  accuracy: number | null; best_accuracy: number | null
  message: string; log: string[]
}

interface UploadResult {
  success: boolean; classes: Record<string, number>; total: number
}
interface ModelMeta {
  trained_at: string; epochs_run: number; best_accuracy: number
}

function MetricBox({ label, value, color = '#22c55e' }: { label: string; value: string | null; color?: string }) {
  return (
    <div className="bg-gray-800/60 rounded-xl p-3 text-center">
      <p className="text-gray-500 text-xs uppercase tracking-wide">{label}</p>
      <p className="font-bold text-lg mt-1" style={{ color: value ? color : '#374151' }}>{value ?? '—'}</p>
    </div>
  )
}

// Mini loss chart using SVG
function LossChart({ log }: { log: string[] }) {
  const losses = log
    .map(l => { const m = l.match(/val=(\d+\.\d+)/); return m ? parseFloat(m[1]) : null })
    .filter((v): v is number => v !== null)

  if (losses.length < 2) return null

  const W = 300, H = 60, pad = 8
  const max = Math.max(...losses)
  const min = Math.min(...losses)
  const range = max - min || 1
  const pts = losses.map((v, i) => {
    const x = pad + (i / (losses.length - 1)) * (W - pad * 2)
    const y = H - pad - ((v - min) / range) * (H - pad * 2)
    return `${x},${y}`
  }).join(' ')

  return (
    <div>
      <p className="text-gray-600 text-xs uppercase tracking-wider mb-2">Val Loss</p>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-12">
        <polyline points={pts} fill="none" stroke="#22c55e" strokeWidth="1.5" strokeLinejoin="round" strokeLinecap="round" opacity="0.7" />
        <polyline points={pts} fill="url(#g)" stroke="none" />
        <defs>
          <linearGradient id="g" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#22c55e" stopOpacity="0.2" />
            <stop offset="100%" stopColor="#22c55e" stopOpacity="0" />
          </linearGradient>
        </defs>
      </svg>
    </div>
  )
}

export default function Setup() {
  const [ts, setTs]           = useState<TrainState | null>(null)
  const [trained, setTrained] = useState<boolean | null>(null)
  const [meta, setMeta]       = useState<ModelMeta | null>(null)
  const [runHistory, setRunHistory]   = useState<TrainRun[]>([])
  const [augPreviews, setAugPreviews] = useState<AugPreview[]>([])
  const [augLoading, setAugLoading]   = useState(false)
  const [showAug, setShowAug]         = useState(false)
  const [zipDrag, setZipDrag] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [uploadResult, setUploadResult] = useState<UploadResult | null>(null)
  const [uploadError, setUploadError]   = useState<string | null>(null)
  const [shutdownConfirm, setShutdownConfirm] = useState(false)
  const logRef  = useRef<HTMLDivElement>(null)
  const zipRef  = useRef<HTMLInputElement>(null)
  const pollRef = useRef<number | null>(null)

  async function fetchBoth() {
    const [{ data: m }, { data: t }] = await Promise.all([
      axios.get('/api/model/status'),
      axios.get<TrainState>('/api/train/status'),
    ])
    setTrained(m.trained)
    setTs(t)
    return t
  }

  useEffect(() => {
    fetchBoth()
    axios.get<ModelMeta | null>('/api/model/meta').then(r => setMeta(r.data)).catch(() => {})
    axios.get<TrainRun[]>('/api/training-history').then(r => setRunHistory(r.data)).catch(() => {})
  }, [])

  useEffect(() => {
    if (ts?.status !== 'training') { if (pollRef.current) clearInterval(pollRef.current); return }
    pollRef.current = window.setInterval(async () => {
      const t = await fetchBoth()
      if (t.status !== 'training' && pollRef.current) clearInterval(pollRef.current)
    }, 1000)
    return () => { if (pollRef.current) clearInterval(pollRef.current) }
  }, [ts?.status])

  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight
  }, [ts?.log])

  async function startTraining() {
    await axios.post('/api/train')
    fetchBoth()
  }

  async function handleZip(file: File) {
    if (!file.name.endsWith('.zip')) { setUploadError('Fichier ZIP requis (.zip)'); return }
    setUploading(true); setUploadResult(null); setUploadError(null)
    try {
      const form = new FormData(); form.append('file', file)
      const { data } = await axios.post<UploadResult>('/api/dataset/upload', form)
      setUploadResult(data)
    } catch (e) {
      setUploadError(axios.isAxiosError(e) ? e.response?.data?.error : 'Erreur upload')
    } finally { setUploading(false) }
  }

  const onZipDrop = useCallback(async (e: React.DragEvent) => {
    e.preventDefault(); setZipDrag(false)
    const f = e.dataTransfer.files[0]
    if (f) handleZip(f)
  }, [])

  async function shutdown() {
    try { await axios.post('/api/shutdown') } catch {}
    window.close()
  }

  useEffect(() => {
    if (ts?.status === 'done') {
      axios.get<ModelMeta | null>('/api/model/meta').then(r => setMeta(r.data)).catch(() => {})
      axios.get<TrainRun[]>('/api/training-history').then(r => setRunHistory(r.data)).catch(() => {})
    }
  }, [ts?.status])

  async function loadAugPreviews() {
    setAugLoading(true); setShowAug(true)
    try {
      const { data } = await axios.get<AugPreview[]>('/api/augmentation-preview')
      setAugPreviews(data)
    } finally { setAugLoading(false) }
  }

  const isTraining = ts?.status === 'training'
  const isDone     = ts?.status === 'done'
  const isError    = ts?.status === 'error'
  const progress   = ts && ts.total_epochs > 0 ? (ts.epoch / ts.total_epochs) * 100 : 0

  return (
    <div className="space-y-6 max-w-2xl">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Setup</h1>
        <p className="text-gray-500 text-sm mt-1">Configurer, entraîner et gérer l'application</p>
      </div>

      {/* ── Model status ── */}
      <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-5">
        <div className="flex items-center justify-between mb-4">
          <div>
            <p className="text-xs text-gray-500 uppercase tracking-wider mb-1">Modèle WasteNet</p>
            <p className="font-semibold text-lg">
              {trained === null ? '…' : trained ? 'Prêt à l\'emploi' : 'Non entraîné'}
            </p>
            <p className="text-gray-600 text-xs mt-0.5">{trained ? 'models/wastenet.pth' : 'Lance l\'entraînement ci-dessous'}</p>
          </div>
          <div className={`w-5 h-5 rounded-full transition-all ${
            trained === null ? 'bg-gray-700' :
            trained ? 'bg-green-500 animate-glow' : 'bg-red-500 animate-pulse'}`} />
        </div>
        {meta && (
          <div className="grid grid-cols-3 gap-3 pt-4 border-t border-gray-800">
            {[
              { label: 'Accuracy', value: `${(meta.best_accuracy * 100).toFixed(1)}%`, color: '#22c55e' },
              { label: 'Epochs',   value: `${meta.epochs_run}`,                         color: '#94a3b8' },
              { label: 'Entraîné le', value: new Date(meta.trained_at).toLocaleDateString('fr-FR'), color: '#94a3b8' },
            ].map(({ label, value, color }) => (
              <div key={label} className="text-center">
                <p className="text-gray-600 text-xs uppercase tracking-wider">{label}</p>
                <p className="font-semibold mt-1" style={{ color }}>{value}</p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* ── Run history chart ── */}
      {runHistory.length > 1 && (
        <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-5">
          <p className="text-gray-500 text-xs uppercase tracking-wider mb-4">Progression des entraînements</p>
          <ResponsiveContainer width="100%" height={160}>
            <LineChart data={runHistory} margin={{ top: 4, right: 8, left: -16, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
              <XAxis dataKey="run" label={{ value: 'Run', position: 'insideBottomRight', offset: -4, fill: '#6b7280', fontSize: 11 }}
                tick={{ fill: '#6b7280', fontSize: 11 }} />
              <YAxis domain={[0, 1]} tickFormatter={v => `${(v * 100).toFixed(0)}%`}
                tick={{ fill: '#6b7280', fontSize: 11 }} />
              <Tooltip
                contentStyle={{ background: '#111827', border: '1px solid #1f2937', borderRadius: 12 }}
                formatter={(v: any) => `${(v * 100).toFixed(1)}%`}
                labelFormatter={v => `Run ${v}`}
              />
              <Line type="monotone" dataKey="best_accuracy" stroke="#22c55e" strokeWidth={2}
                dot={{ fill: '#22c55e', r: 4 }} name="Accuracy" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* ── Training ── */}
      <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-5 space-y-5">
        <div className="flex items-start justify-between gap-4">
          <div>
            <h2 className="font-semibold text-lg">Entraîner le modèle</h2>
            <p className="text-gray-500 text-sm mt-0.5">CNN WasteNet · 6 classes · jusqu'à {ts?.total_epochs ?? 15} epochs · early stopping</p>
          </div>
          <button onClick={startTraining} disabled={isTraining}
            className={`shrink-0 flex items-center gap-2 px-5 py-2.5 rounded-xl font-semibold text-sm transition-all ${
              isTraining ? 'bg-gray-800 text-gray-600 cursor-not-allowed' :
              'bg-green-600 hover:bg-green-500 text-white shadow-lg shadow-green-900/30 hover:shadow-green-800/40'}`}>
            {isTraining
              ? <><span className="w-4 h-4 border-2 border-gray-500 border-t-gray-300 rounded-full animate-spin" />En cours</>
              : isDone ? '🔁 Ré-entraîner' : '▶ Lancer'}
          </button>
        </div>

        {(isTraining || isDone || isError) && (
          <>
            {/* Progress */}
            <div className="space-y-1.5">
              <div className="flex justify-between text-xs text-gray-500">
                <span>{isTraining ? `Epoch ${ts!.epoch} / ${ts!.total_epochs}` : isDone ? 'Terminé ✓' : 'Erreur'}</span>
                <span>{Math.round(isDone ? 100 : progress)}%</span>
              </div>
              <div className="w-full bg-gray-800 rounded-full h-2 overflow-hidden">
                <div className={`h-full rounded-full transition-all duration-700 ${isError ? 'bg-red-500' : isDone ? 'bg-green-500' : 'bg-green-400'}`}
                  style={{ width: `${isDone ? 100 : progress}%` }} />
              </div>
            </div>

            {/* Live metrics */}
            {ts?.accuracy !== null && (
              <div className="grid grid-cols-3 gap-2">
                <MetricBox label="Train Loss" value={ts!.train_loss?.toFixed(4) ?? null} color="#94a3b8" />
                <MetricBox label="Val Loss"   value={ts!.val_loss?.toFixed(4) ?? null}   color="#94a3b8" />
                <MetricBox label="Accuracy"   value={ts!.accuracy !== null ? `${(ts!.accuracy * 100).toFixed(1)}%` : null} />
              </div>
            )}

            {/* Loss chart */}
            {(ts?.log?.length ?? 0) > 2 && <LossChart log={ts!.log} />}

            {/* Best accuracy */}
            {isDone && ts?.best_accuracy !== null && (
              <div className="animate-fade-in bg-green-950/50 border border-green-800/60 rounded-xl p-4 text-center">
                <p className="text-3xl font-bold text-green-400">{((ts!.best_accuracy ?? 0) * 100).toFixed(1)}%</p>
                <p className="text-green-600 text-xs mt-1">Meilleure accuracy · modèle sauvegardé</p>
              </div>
            )}

            {isError && (
              <div className="bg-red-950/40 border border-red-800/60 rounded-xl p-3 text-red-400 text-sm">{ts!.message}</div>
            )}

            {/* Log */}
            {(ts?.log?.length ?? 0) > 0 && (
              <div>
                <p className="text-gray-600 text-xs uppercase tracking-wider mb-2">Log</p>
                <div ref={logRef}
                  className="bg-gray-950 border border-gray-800 rounded-xl p-3 h-32 overflow-y-auto font-mono text-xs space-y-0.5">
                  {ts!.log.map((line, i) => (
                    <p key={i} className={
                      line.startsWith('✅') || line.includes('✓') ? 'text-green-400' :
                      line.startsWith('❌') ? 'text-red-400' : 'text-gray-500'}>
                      {line}
                    </p>
                  ))}
                </div>
              </div>
            )}
          </>
        )}
      </div>

      {/* ── Augmentation preview ── */}
      <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-5 space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="font-semibold text-lg">Augmentations</h2>
            <p className="text-gray-500 text-sm mt-0.5">Transformations appliquées pendant l'entraînement</p>
          </div>
          <button onClick={showAug ? () => setShowAug(false) : loadAugPreviews}
            disabled={augLoading}
            className="px-4 py-2 rounded-xl text-sm font-medium bg-gray-800 hover:bg-gray-700 transition-colors disabled:opacity-50 flex items-center gap-2">
            {augLoading && <span className="w-3 h-3 border border-gray-400/30 border-t-gray-300 rounded-full animate-spin" />}
            {showAug ? 'Masquer' : 'Voir un exemple'}
          </button>
        </div>
        {showAug && !augLoading && augPreviews.length > 0 && (
          <div className="grid grid-cols-3 gap-3 animate-fade-in">
            {augPreviews.map(({ label, image }) => (
              <div key={label} className="space-y-1.5">
                <img src={image} alt={label} className="w-full aspect-square object-cover rounded-xl border border-gray-700" />
                <p className="text-gray-500 text-xs text-center">{label}</p>
              </div>
            ))}
          </div>
        )}
        {showAug && augLoading && (
          <div className="grid grid-cols-3 gap-3">
            {[...Array(6)].map((_, i) => <div key={i} className="aspect-square skeleton rounded-xl" />)}
          </div>
        )}
      </div>

      {/* ── Dataset import ── */}
      <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-5 space-y-4">
        <div>
          <h2 className="font-semibold text-lg">Importer un dataset</h2>
          <p className="text-gray-500 text-sm mt-0.5">Remplace ou complète le dataset d'entraînement</p>
        </div>

        {/* Instructions */}
        <div className="bg-gray-800/50 rounded-xl p-4 text-xs space-y-1.5 text-gray-400 border border-gray-700/50">
          <p className="font-semibold text-gray-300 mb-2">📋 Format attendu</p>
          <p>📁 Fichier <span className="text-white font-mono">.zip</span> contenant des sous-dossiers par classe :</p>
          <pre className="text-gray-500 font-mono mt-1 leading-5">{`dataset.zip/
├── cardboard/  ← min 50 images
├── glass/      ← min 50 images
├── metal/      ← min 50 images
├── paper/      ← min 50 images
├── plastic/    ← min 50 images
└── trash/      ← min 50 images`}</pre>
          <p className="mt-2 text-gray-500">Formats acceptés : <span className="text-gray-400">JPG, JPEG, PNG</span></p>
          <p className="text-gray-500">Minimum : <span className="text-yellow-400">50 images par classe</span></p>
        </div>

        {/* Drop zone */}
        <div
          onDragOver={e => { e.preventDefault(); setZipDrag(true) }}
          onDragLeave={() => setZipDrag(false)}
          onDrop={onZipDrop}
          onClick={() => zipRef.current?.click()}
          className={`rounded-xl border-2 border-dashed cursor-pointer transition-all duration-200 flex flex-col items-center justify-center gap-3 py-8
            ${zipDrag ? 'border-green-400 bg-green-950/20' : 'border-gray-700 hover:border-gray-500'}`}
        >
          <input ref={zipRef} type="file" accept=".zip" className="hidden"
            onChange={e => e.target.files?.[0] && handleZip(e.target.files[0])} />
          {uploading ? (
            <div className="flex items-center gap-2 text-green-400">
              <div className="w-5 h-5 border-2 border-green-400/30 border-t-green-400 rounded-full animate-spin" />
              <span className="text-sm">Import en cours…</span>
            </div>
          ) : (
            <>
              <div className={`text-3xl transition-all ${zipDrag ? 'scale-125' : ''}`}>🗜️</div>
              <p className="text-gray-400 text-sm font-medium">Glisse ton .zip ici</p>
              <p className="text-gray-600 text-xs">ou clique pour parcourir</p>
            </>
          )}
        </div>

        {/* Upload result */}
        {uploadResult && (
          <div className="animate-fade-in bg-green-950/40 border border-green-800/60 rounded-xl p-4 space-y-2">
            <p className="text-green-400 font-semibold text-sm">✓ Dataset importé — {uploadResult.total} images</p>
            <div className="grid grid-cols-3 gap-1.5">
              {Object.entries(uploadResult.classes).map(([cls, n]) => (
                <div key={cls} className="bg-green-900/30 rounded-lg px-2 py-1.5 text-center">
                  <p className="text-xs text-gray-400 capitalize">{cls}</p>
                  <p className="font-semibold text-green-300 text-sm">{n}</p>
                </div>
              ))}
            </div>
            <p className="text-green-700 text-xs">Relance l'entraînement pour utiliser ce nouveau dataset.</p>
          </div>
        )}

        {uploadError && (
          <div className="animate-fade-in bg-red-950/40 border border-red-800/60 rounded-xl p-3 text-red-400 text-sm">
            {uploadError}
          </div>
        )}
      </div>

      {/* ── Shutdown ── */}
      {shutdownConfirm && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center">
          <div className="bg-gray-900 border border-gray-700 rounded-2xl p-6 w-80 space-y-4 shadow-2xl">
            <p className="font-semibold text-lg">Arrêter l'application ?</p>
            <p className="text-gray-400 text-sm">Le serveur Flask sera coupé et l'onglet fermé.</p>
            <div className="flex gap-3">
              <button onClick={() => setShutdownConfirm(false)}
                className="flex-1 py-2 rounded-xl bg-gray-800 hover:bg-gray-700 text-sm font-medium transition-colors">
                Annuler
              </button>
              <button onClick={shutdown}
                className="flex-1 py-2 rounded-xl bg-red-600 hover:bg-red-500 text-white text-sm font-medium transition-colors">
                Confirmer
              </button>
            </div>
          </div>
        </div>
      )}
      <div className="rounded-2xl border border-gray-800/60 bg-gray-900/40 p-5 flex items-center justify-between">
        <div>
          <h2 className="font-semibold">Arrêter l'application</h2>
          <p className="text-gray-600 text-sm mt-0.5">Coupe le serveur Flask et ferme l'onglet</p>
        </div>
        <button onClick={() => setShutdownConfirm(true)}
          className="px-5 py-2.5 bg-red-600/80 hover:bg-red-600 text-white rounded-xl font-semibold text-sm transition-all hover:shadow-lg hover:shadow-red-900/30">
          ⏹ Shutdown
        </button>
      </div>
    </div>
  )
}
