import { useState, useRef, useEffect, useCallback } from 'react'
import axios from 'axios'
import Ring from '../components/Ring'
import TT from '../components/Tooltip'

interface DatasetItem  { path: string; filename: string; folder: string; dataset: string }
interface DatasetImages { clean: DatasetItem[]; unclean: DatasetItem[] }
interface Prediction {
  filename: string; class: string; confidence: number; recyclable: boolean
  final_label: string; all_probs: Record<string, number>
}
interface BatchItem {
  id: string; file: File; preview: string
  status: 'pending' | 'loading' | 'done' | 'error'
  result?: Prediction; error?: string
}

const EMOJI: Record<string, string> = { cardboard:'📦', glass:'🍾', metal:'🥫', paper:'📄', plastic:'🧴', trash:'🗑️' }
const COLOR: Record<string, string> = { cardboard:'#d97706', glass:'#3b82f6', metal:'#9ca3af', paper:'#eab308', plastic:'#f87171', trash:'#4b5563' }

function Bar({ label, val, top }: { label: string; val: number; top: boolean }) {
  const [w, setW] = useState(0)
  useEffect(() => { const t = setTimeout(() => setW(val), 120); return () => clearTimeout(t) }, [val])
  return (
    <div className="flex items-center gap-2 text-xs">
      <span className="w-[72px] text-right capitalize" style={{ color: top ? '#e2e8f0' : '#4b5563' }}>
        {EMOJI[label] ?? '▪'} {label}
      </span>
      <div className="flex-1 h-1.5 bg-gray-800 rounded-full overflow-hidden">
        <div className="h-full rounded-full" style={{
          width: `${w * 100}%`, backgroundColor: top ? (COLOR[label] ?? '#22c55e') : '#2d2d40',
          transition: 'width 0.8s cubic-bezier(0.4,0,0.2,1) 0.15s'
        }} />
      </div>
      <span className="w-10 text-right" style={{ color: top ? '#cbd5e1' : '#374151' }}>
        {(val * 100).toFixed(1)}%
      </span>
    </div>
  )
}

type GradCamState = 'idle' | 'loading' | 'done' | 'error'

function ResultCard({ result, preview, gradcamPayload }:
  { result: Prediction; preview: string | null; gradcamPayload: { form: FormData | null; path: string | null } }) {
  const [gcState, setGcState] = useState<GradCamState>('idle')
  const [gcSrc, setGcSrc]     = useState<string | null>(null)
  const [showGc, setShowGc]   = useState(false)

  useEffect(() => { setGcState('idle'); setGcSrc(null); setShowGc(false) }, [result])

  async function loadGradCam() {
    if (gcState === 'done') { setShowGc(s => !s); return }
    setGcState('loading'); setShowGc(true)
    try {
      const { form, path } = gradcamPayload
      let resp: Response
      if (form) {
        resp = await fetch('/api/gradcam', { method: 'POST', body: form })
      } else {
        resp = await fetch('/api/gradcam', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ path }),
        })
      }
      if (!resp.ok) throw new Error('Erreur GradCAM')
      const blob = await resp.blob()
      setGcSrc(URL.createObjectURL(blob))
      setGcState('done')
    } catch { setGcState('error') }
  }

  const isRecyclable = result.recyclable
  return (
    <div className="animate-float-in rounded-2xl overflow-hidden border border-gray-800 bg-gray-900/70 backdrop-blur-sm">
      <div className={`px-5 py-4 flex items-center justify-between ${isRecyclable ? 'bg-green-950/70' : 'bg-red-950/70'}`}>
        <div>
          <p className={`text-xs font-bold uppercase tracking-widest ${isRecyclable ? 'text-green-400' : 'text-red-400'}`}>
            {isRecyclable ? '♻ Recyclable' : '🗑 Trash'}
          </p>
          <p className="text-2xl font-bold capitalize mt-0.5 tracking-tight">{result.class}</p>
          <p className="text-gray-500 text-xs mt-0.5 truncate max-w-40">{result.filename}</p>
        </div>
        <div className="flex flex-col items-center gap-1">
          <Ring value={result.confidence} size={80} />
          <TT text="Niveau de certitude du modèle. 90%+ = très confiant. En dessous de 60%, la prédiction peut être moins fiable." />
        </div>
      </div>

      {/* Image / GradCAM toggle */}
      {preview && (
        <div className="relative">
          <div className="relative h-40 overflow-hidden">
            <img src={preview} alt="" className={`w-full h-full object-cover transition-opacity duration-300 ${showGc && gcSrc ? 'opacity-0' : 'opacity-100'}`} />
            {gcSrc && (
              <img src={gcSrc} alt="GradCAM" className={`absolute inset-0 w-full h-full object-cover transition-opacity duration-300 ${showGc ? 'opacity-100' : 'opacity-0'}`} />
            )}
            <div className="absolute inset-0 bg-gradient-to-t from-gray-900/60 to-transparent pointer-events-none" />
          </div>
          <div className="absolute bottom-2 left-2 z-10">
            <TT text="GradCAM montre les zones de l'image les plus décisives pour la prédiction. Rouge/chaud = zone très influente, bleu/froid = peu important. Permet de vérifier que le modèle regarde les bonnes parties de l'image." />
          </div>
          <button onClick={loadGradCam}
            className={`absolute bottom-2 right-2 flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium transition-all backdrop-blur-sm
              ${gcState === 'done' && showGc ? 'bg-orange-500/80 text-white' : 'bg-gray-900/80 hover:bg-gray-800 text-gray-300'}`}>
            {gcState === 'loading'
              ? <><span className="w-3 h-3 border border-white/30 border-t-white rounded-full animate-spin" />GradCAM…</>
              : gcState === 'error' ? '✗ Erreur'
              : gcState === 'done' && showGc ? '📷 Original'
              : '🔥 GradCAM'}
          </button>
        </div>
      )}

      <div className="p-5 space-y-3">
        <p className="text-gray-600 text-xs uppercase tracking-wider flex items-center gap-1">Probabilités<TT text="Pour chaque image, le modèle calcule un score entre 0 et 100% pour chaque catégorie. La classe avec le score le plus élevé est la prédiction retenue." /></p>
        {Object.entries(result.all_probs)
          .sort(([, a], [, b]) => b - a)
          .map(([cls, p]) => <Bar key={cls} label={cls} val={p} top={cls === result.class} />)}
      </div>
    </div>
  )
}

function BatchCard({ item }: { item: BatchItem }) {
  const color = item.result ? (COLOR[item.result.class] ?? '#22c55e') : '#374151'
  return (
    <div className={`rounded-xl border overflow-hidden transition-all ${
      item.status === 'done' ? 'border-gray-700' :
      item.status === 'error' ? 'border-red-800/60' : 'border-gray-800'} bg-gray-900/60`}>
      <div className="relative aspect-square overflow-hidden">
        <img src={item.preview} alt="" className="w-full h-full object-cover" />
        {item.status === 'loading' && (
          <div className="absolute inset-0 bg-black/60 flex items-center justify-center">
            <div className="w-7 h-7 border-2 border-green-400/30 border-t-green-400 rounded-full animate-spin" />
          </div>
        )}
        {item.status === 'done' && item.result && (
          <div className="absolute bottom-0 inset-x-0 bg-gradient-to-t from-black/80 to-transparent px-2 py-1.5">
            <p className="text-xs font-semibold capitalize truncate" style={{ color }}>{item.result.class}</p>
          </div>
        )}
        {item.status === 'pending' && (
          <div className="absolute inset-0 bg-black/40 flex items-center justify-center">
            <div className="w-2 h-2 rounded-full bg-gray-400 animate-pulse" />
          </div>
        )}
      </div>
      {item.status === 'done' && item.result && (
        <div className="px-2.5 py-2 flex items-center justify-between">
          <span className={`text-xs px-1.5 py-0.5 rounded-full font-medium ${
            item.result.recyclable ? 'bg-green-900/60 text-green-300' : 'bg-red-900/60 text-red-300'}`}>
            {item.result.recyclable ? '♻' : '🗑'}
          </span>
          <span className="text-xs font-mono text-gray-400">{(item.result.confidence * 100).toFixed(0)}%</span>
        </div>
      )}
      {item.status === 'error' && <p className="text-xs text-red-400 px-2.5 py-2 truncate">{item.error}</p>}
    </div>
  )
}

type Mode = 'dataset' | 'upload' | 'batch'

export default function Analyze() {
  const [mode, setMode]           = useState<Mode>('dataset')
  const [dataset, setDataset]     = useState<DatasetImages | null>(null)
  const [filter, setFilter]       = useState('all')
  const [visibleCount, setVisible]= useState(48)
  const [selected, setSelected]   = useState<string | null>(null)
  const [preview, setPreview]     = useState<string | null>(null)
  const [result, setResult]       = useState<Prediction | null>(null)
  const [loading, setLoading]     = useState(false)
  const [error, setError]         = useState<string | null>(null)
  const [dragging, setDragging]   = useState(false)
  const [batchItems, setBatch]    = useState<BatchItem[]>([])
  const [batchRunning, setBatchRunning] = useState(false)
  const [gradcamPayload, setGradcamPayload] = useState<{ form: FormData | null; path: string | null }>({ form: null, path: null })
  const fileRef   = useRef<HTMLInputElement>(null)
  const batchRef  = useRef<HTMLInputElement>(null)
  const resultRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    axios.get<DatasetImages>('/api/dataset-images').then(r => setDataset(r.data))
  }, [])

  const currentList   = dataset?.clean ?? []
  const categories    = ['all', ...new Set(currentList.map(i => i.folder).filter(Boolean))]
  const visible       = currentList.filter(i => filter === 'all' || i.folder === filter).slice(0, visibleCount)
  const totalFiltered = currentList.filter(i => filter === 'all' || i.folder === filter).length

  async function runPredict(form: FormData | null, path: string | null, prev: string) {
    setPreview(prev); setResult(null); setError(null); setLoading(true)
    setGradcamPayload({ form, path })
    try {
      const { data } = form
        ? await axios.post<Prediction>('/api/predict', form)
        : await axios.post<Prediction>('/api/predict', { path })
      setResult(data)
      setTimeout(() => resultRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' }), 80)
    } catch (e) {
      setError(axios.isAxiosError(e) ? e.response?.data?.error : 'Erreur serveur')
    } finally { setLoading(false) }
  }

  function pickDataset(item: DatasetItem) {
    setSelected(item.path)
    runPredict(null, item.path, `/api/image?path=${encodeURIComponent(item.path)}`)
  }

  async function handleFile(file: File) {
    const form = new FormData(); form.append('file', file)
    runPredict(form, null, URL.createObjectURL(file))
  }

  const onDrop = useCallback(async (e: React.DragEvent) => {
    e.preventDefault(); setDragging(false)
    const f = e.dataTransfer.files[0]
    if (f?.type.startsWith('image/')) handleFile(f)
  }, [])

  function addBatchFiles(files: FileList) {
    const items: BatchItem[] = Array.from(files)
      .filter(f => f.type.startsWith('image/'))
      .map(f => ({ id: Math.random().toString(36).slice(2), file: f, preview: URL.createObjectURL(f), status: 'pending' }))
    setBatch(prev => [...prev, ...items])
  }

  async function runBatch() {
    const pending = batchItems.filter(i => i.status === 'pending' || i.status === 'error')
    if (!pending.length) return
    setBatchRunning(true)
    await Promise.all(pending.map(async item => {
      setBatch(prev => prev.map(i => i.id === item.id ? { ...i, status: 'loading' } : i))
      try {
        const form = new FormData(); form.append('file', item.file)
        const { data } = await axios.post<Prediction>('/api/predict', form)
        setBatch(prev => prev.map(i => i.id === item.id ? { ...i, status: 'done', result: data } : i))
      } catch (e) {
        const msg = axios.isAxiosError(e) ? e.response?.data?.error : 'Erreur'
        setBatch(prev => prev.map(i => i.id === item.id ? { ...i, status: 'error', error: msg } : i))
      }
    }))
    setBatchRunning(false)
  }

  function resetMode(m: Mode) {
    setMode(m); setResult(null); setError(null); setPreview(null); setSelected(null)
    if (m !== 'batch') setBatch([])
  }

  const batchDone   = batchItems.filter(i => i.status === 'done').length
  const batchErrors = batchItems.filter(i => i.status === 'error').length

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Analyser un déchet</h1>
        <p className="text-gray-500 mt-1 text-sm">Clique sur une image du dataset ou importe la tienne</p>
      </div>

      <div className="inline-flex bg-gray-900 border border-gray-800 rounded-xl p-1 gap-1">
        {([
          { key: 'dataset', label: '🗂 Dataset' },
          { key: 'upload',  label: '📤 Upload'  },
          { key: 'batch',   label: '⚡ Batch'   },
        ] as { key: Mode; label: string }[]).map(({ key, label }) => (
          <button key={key} onClick={() => resetMode(key)}
            className={`px-5 py-2 rounded-lg text-sm font-medium transition-all duration-200 ${
              mode === key ? 'bg-green-600 text-white shadow-lg shadow-green-900/40' : 'text-gray-400 hover:text-white'}`}>
            {label}
          </button>
        ))}
      </div>

      {/* ── Batch mode ── */}
      {mode === 'batch' && (
        <div className="space-y-4">
          <div
            onClick={() => batchRef.current?.click()}
            onDragOver={e => { e.preventDefault(); setDragging(true) }}
            onDragLeave={() => setDragging(false)}
            onDrop={e => { e.preventDefault(); setDragging(false); addBatchFiles(e.dataTransfer.files) }}
            className={`rounded-2xl border-2 border-dashed cursor-pointer transition-all flex flex-col items-center justify-center gap-3 py-8
              ${dragging ? 'border-green-400 bg-green-950/20' : 'border-gray-700 hover:border-gray-500'}`}>
            <input ref={batchRef} type="file" accept="image/*" multiple className="hidden"
              onChange={e => e.target.files && addBatchFiles(e.target.files)} />
            <div className={`text-3xl transition-all ${dragging ? 'scale-125' : ''}`}>⚡</div>
            <p className="text-gray-400 text-sm font-medium">Glisse plusieurs images ici</p>
            <p className="text-gray-600 text-xs">ou clique pour sélectionner</p>
          </div>

          {batchItems.length > 0 && (
            <>
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-3 text-sm text-gray-400">
                  <span>{batchItems.length} image{batchItems.length > 1 ? 's' : ''}</span>
                  {batchDone > 0 && <span className="text-green-400">✓ {batchDone} analysée{batchDone > 1 ? 's' : ''}</span>}
                  {batchErrors > 0 && <span className="text-red-400">✗ {batchErrors} erreur{batchErrors > 1 ? 's' : ''}</span>}
                </div>
                <div className="flex gap-2">
                  <button onClick={() => setBatch([])} className="px-3 py-1.5 rounded-lg text-xs text-gray-500 hover:text-white bg-gray-800 hover:bg-gray-700 transition-colors">Vider</button>
                  <button onClick={runBatch} disabled={batchRunning || !batchItems.some(i => i.status === 'pending' || i.status === 'error')}
                    className="px-4 py-1.5 rounded-lg text-xs font-semibold bg-green-600 hover:bg-green-500 text-white transition-colors disabled:opacity-40 flex items-center gap-2">
                    {batchRunning && <span className="w-3 h-3 border border-white/30 border-t-white rounded-full animate-spin" />}
                    {batchRunning ? 'Analyse…' : '▶ Lancer'}
                  </button>
                </div>
              </div>
              <div className="grid grid-cols-4 sm:grid-cols-6 lg:grid-cols-8 gap-2">
                {batchItems.map(item => <BatchCard key={item.id} item={item} />)}
              </div>
              {batchDone === batchItems.length && batchItems.length > 0 && (
                <div className="animate-fade-in rounded-2xl border border-green-800/50 bg-green-950/30 p-4">
                  <p className="text-green-400 font-semibold text-sm mb-3">✓ Analyse terminée — {batchDone} images</p>
                  <div className="flex flex-wrap gap-4 text-sm">
                    {(() => {
                      const counts: Record<string, number> = {}
                      batchItems.forEach(i => { if (i.result) counts[i.result.class] = (counts[i.result.class] ?? 0) + 1 })
                      return Object.entries(counts).sort(([,a],[,b]) => b-a).map(([cls, n]) => (
                        <span key={cls} className="flex items-center gap-1" style={{ color: COLOR[cls] ?? '#e5e7eb' }}>
                          {EMOJI[cls] ?? '▪'} {cls} <span className="text-gray-400">×{n}</span>
                        </span>
                      ))
                    })()}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      )}

      {/* ── Dataset + Upload modes ── */}
      {mode !== 'batch' && (
        <div className="grid grid-cols-1 xl:grid-cols-5 gap-6 items-start">
          <div className="xl:col-span-3 space-y-3">
            {mode === 'upload' ? (
              <div
                onDragOver={e => { e.preventDefault(); setDragging(true) }}
                onDragLeave={() => setDragging(false)}
                onDrop={onDrop}
                onClick={() => fileRef.current?.click()}
                className={`relative rounded-2xl border-2 border-dashed cursor-pointer transition-all duration-300
                  flex flex-col items-center justify-center gap-4 min-h-72
                  ${dragging ? 'border-green-400 bg-green-950/20 scale-[1.01]' : 'border-gray-700 hover:border-gray-500 bg-gray-900/30'}`}>
                <input ref={fileRef} type="file" accept="image/*" className="hidden"
                  onChange={e => e.target.files?.[0] && handleFile(e.target.files[0])} />
                {preview ? (
                  <img src={preview} alt="preview" className="max-h-60 rounded-xl object-contain" />
                ) : (
                  <>
                    <div className={`w-20 h-20 rounded-2xl flex items-center justify-center text-4xl transition-all ${dragging ? 'bg-green-900/60 scale-110' : 'bg-gray-800'}`}>
                      {dragging ? '⬇️' : '📷'}
                    </div>
                    <div className="text-center">
                      <p className="text-gray-300 font-medium">Glisse ton image ici</p>
                      <p className="text-gray-600 text-sm mt-1">ou clique pour parcourir · JPG, PNG acceptés</p>
                    </div>
                  </>
                )}
              </div>
            ) : (
              <>
                <div className="flex flex-wrap gap-1.5">
                  {categories.map(cat => (
                    <button key={cat} onClick={() => { setFilter(cat); setVisible(48) }}
                      className={`px-3 py-1 rounded-full text-xs font-medium transition-all duration-200 border
                        ${filter === cat ? 'border-transparent text-white' : 'border-gray-800 text-gray-500 hover:text-white hover:border-gray-600'}`}
                      style={filter === cat ? { backgroundColor: cat === 'all' ? '#16a34a' : (COLOR[cat] ?? '#16a34a') } : {}}>
                      {cat !== 'all' && (EMOJI[cat] ?? '▪')} {cat === 'all' ? 'Tout' : cat}
                    </button>
                  ))}
                </div>
                {!dataset ? (
                  <div className="grid grid-cols-6 gap-2">
                    {Array.from({ length: 36 }).map((_, i) => (
                      <div key={i} className="aspect-square skeleton" style={{ animationDelay: `${i * 30}ms` }} />
                    ))}
                  </div>
                ) : visible.length === 0 ? (
                  <div className="text-center py-12 text-gray-700 text-sm">Aucune image</div>
                ) : (
                  <>
                    <div className="grid grid-cols-6 gap-1.5 max-h-[420px] overflow-y-auto pr-1">
                      {visible.map(item => (
                        <button key={item.path} onClick={() => pickDataset(item)}
                          className={`aspect-square rounded-lg overflow-hidden transition-all duration-150 ring-2 ring-offset-1 ring-offset-gray-950
                            ${selected === item.path ? 'ring-green-400 scale-90' : 'ring-transparent hover:scale-95 hover:ring-gray-600'}`}>
                          <img src={`/api/image?path=${encodeURIComponent(item.path)}`}
                            alt={item.filename} loading="lazy" className="w-full h-full object-cover" />
                        </button>
                      ))}
                    </div>
                    {visibleCount < totalFiltered && (
                      <button onClick={() => setVisible(v => v + 48)}
                        className="w-full py-2 rounded-xl text-xs text-gray-500 hover:text-white bg-gray-800/60 hover:bg-gray-800 transition-colors">
                        Voir plus ({totalFiltered - visibleCount} restantes)
                      </button>
                    )}
                  </>
                )}
              </>
            )}
          </div>

          <div className="xl:col-span-2 xl:sticky xl:top-6" ref={resultRef}>
            {loading ? (
              <div className="rounded-2xl border border-gray-800 bg-gray-900/40 flex flex-col items-center justify-center gap-5 py-16">
                {preview && (
                  <div className="relative">
                    <img src={preview} alt="" className="w-20 h-20 rounded-xl object-cover opacity-50" />
                    <div className="absolute inset-0 flex items-center justify-center">
                      <div className="w-8 h-8 border-2 border-green-400/30 border-t-green-400 rounded-full animate-spin" />
                    </div>
                  </div>
                )}
                <div className="text-center">
                  <p className="text-green-400 text-sm font-medium">Analyse en cours…</p>
                  <p className="text-gray-600 text-xs mt-1">Inférence CNN WasteNet</p>
                </div>
              </div>
            ) : error ? (
              <div className={`animate-fade-in rounded-2xl border p-5 text-sm space-y-2 ${
                error.includes('train') || error.includes('Modèle')
                  ? 'border-yellow-800/60 bg-yellow-950/30 text-yellow-300'
                  : 'border-red-800/60 bg-red-950/30 text-red-400'}`}>
                <p className="font-semibold">{error.includes('train') || error.includes('Modèle') ? '⚠️ Modèle non entraîné' : '❌ Erreur'}</p>
                <p className="text-xs opacity-80">{error}</p>
                {(error.includes('train') || error.includes('Modèle')) && (
                  <a href="/setup" className="inline-block mt-2 px-3 py-1.5 bg-yellow-800/50 hover:bg-yellow-700/50 rounded-lg text-xs font-medium transition-colors">→ Aller dans Setup</a>
                )}
              </div>
            ) : result ? (
              <ResultCard result={result} preview={preview} gradcamPayload={gradcamPayload} />
            ) : (
              <div className="rounded-2xl border-2 border-dashed border-gray-800 flex flex-col items-center justify-center gap-3 py-16 text-gray-700">
                <div className="text-5xl">🔍</div>
                <p className="text-sm font-medium">Sélectionne une image</p>
                <p className="text-xs opacity-60">Le résultat apparaît ici</p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
