import { useState, useRef, useEffect, useCallback } from 'react'
import axios from 'axios'
import Ring from '../components/Ring'

interface DatasetItem  { path: string; filename: string; folder: string; dataset: string }
interface DatasetImages { clean: DatasetItem[]; unclean: DatasetItem[] }
interface Prediction {
  filename: string; class: string; confidence: number; recyclable: boolean
  final_label: string; weight: number; volume: number; all_probs: Record<string, number>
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
          width: `${w * 100}%`,
          backgroundColor: top ? (COLOR[label] ?? '#22c55e') : '#2d2d40',
          transition: 'width 0.8s cubic-bezier(0.4,0,0.2,1) 0.15s'
        }} />
      </div>
      <span className="w-10 text-right" style={{ color: top ? '#cbd5e1' : '#374151' }}>
        {(val * 100).toFixed(1)}%
      </span>
    </div>
  )
}

function ResultCard({ result, preview }: { result: Prediction; preview: string | null }) {
  const isRecyclable = result.recyclable
  return (
    <div className="animate-float-in rounded-2xl overflow-hidden border border-gray-800 bg-gray-900/70 backdrop-blur-sm">
      {/* Banner */}
      <div className={`px-5 py-4 flex items-center justify-between ${isRecyclable ? 'bg-green-950/70' : 'bg-red-950/70'}`}>
        <div>
          <p className={`text-xs font-bold uppercase tracking-widest ${isRecyclable ? 'text-green-400' : 'text-red-400'}`}>
            {isRecyclable ? '♻ Recyclable' : '🗑 Trash'}
          </p>
          <p className="text-2xl font-bold capitalize mt-0.5 tracking-tight">{result.class}</p>
          <p className="text-gray-500 text-xs mt-0.5 truncate max-w-40">{result.filename}</p>
        </div>
        <Ring value={result.confidence} size={80} />
      </div>

      {/* Image preview */}
      {preview && (
        <div className="relative h-36 overflow-hidden">
          <img src={preview} alt="" className="w-full h-full object-cover" />
          <div className="absolute inset-0 bg-gradient-to-t from-gray-900/80 to-transparent" />
        </div>
      )}

      <div className="p-5 space-y-4">
        {/* Metrics */}
        <div className="grid grid-cols-2 gap-2">
          {[
            { icon: '⚖️', label: 'Poids',  val: `${result.weight.toFixed(1)} g` },
            { icon: '📦', label: 'Volume', val: `${result.volume.toFixed(1)} cm³` },
          ].map(({ icon, label, val }) => (
            <div key={label} className="bg-gray-800/60 rounded-xl p-3 text-center">
              <p className="text-gray-500 text-xs">{icon} {label}</p>
              <p className="font-semibold text-sm mt-0.5">{val}</p>
            </div>
          ))}
        </div>

        {/* Probability bars */}
        <div className="space-y-2">
          <p className="text-gray-600 text-xs uppercase tracking-wider">Probabilités</p>
          {Object.entries(result.all_probs)
            .sort(([, a], [, b]) => b - a)
            .map(([cls, p]) => <Bar key={cls} label={cls} val={p} top={cls === result.class} />)}
        </div>
      </div>
    </div>
  )
}

type Mode = 'dataset' | 'upload'

export default function Analyze() {
  const [mode, setMode]             = useState<Mode>('dataset')
  const [dataset, setDataset]       = useState<DatasetImages | null>(null)
  const [source, setSource]         = useState<'clean' | 'unclean'>('clean')
  const [filter, setFilter]         = useState('all')
  const [selected, setSelected]     = useState<string | null>(null)
  const [preview, setPreview]       = useState<string | null>(null)
  const [result, setResult]         = useState<Prediction | null>(null)
  const [loading, setLoading]       = useState(false)
  const [error, setError]           = useState<string | null>(null)
  const [dragging, setDragging]     = useState(false)
  const fileRef  = useRef<HTMLInputElement>(null)
  const resultRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    axios.get<DatasetImages>('/api/dataset-images').then(r => setDataset(r.data))
  }, [])

  const currentList = dataset ? (source === 'clean' ? dataset.clean : dataset.unclean) : []
  const categories  = ['all', ...new Set(currentList.map(i => i.folder).filter(Boolean))]
  const visible     = currentList.filter(i => filter === 'all' || i.folder === filter).slice(0, 80)

  async function runPredict(form: FormData | null, path: string | null, filename: string, prev: string) {
    setPreview(prev); setResult(null); setError(null); setLoading(true)
    try {
      const { data } = form
        ? await axios.post<Prediction>('/api/predict', form)
        : await axios.post<Prediction>('/api/predict', { path })
      setResult(data)
      setTimeout(() => resultRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' }), 80)
    } catch (e) {
      const msg = axios.isAxiosError(e) ? e.response?.data?.error : 'Erreur serveur'
      setError(msg ?? 'Erreur inconnue')
    } finally { setLoading(false) }
  }

  function pickDataset(item: DatasetItem) {
    const prev = `/api/image?path=${encodeURIComponent(item.path)}`
    setSelected(item.path)
    runPredict(null, item.path, item.filename, prev)
  }

  async function handleFile(file: File) {
    const form = new FormData(); form.append('file', file)
    runPredict(form, null, file.name, URL.createObjectURL(file))
  }

  const onDrop = useCallback(async (e: React.DragEvent) => {
    e.preventDefault(); setDragging(false)
    const f = e.dataTransfer.files[0]
    if (f?.type.startsWith('image/')) handleFile(f)
  }, [])

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Analyser un déchet</h1>
        <p className="text-gray-500 mt-1 text-sm">Clique sur une image du dataset ou importe la tienne</p>
      </div>

      {/* Mode toggle */}
      <div className="inline-flex bg-gray-900 border border-gray-800 rounded-xl p-1 gap-1">
        {(['dataset', 'upload'] as Mode[]).map(m => (
          <button key={m} onClick={() => { setMode(m); setResult(null); setError(null); setPreview(null); setSelected(null) }}
            className={`px-5 py-2 rounded-lg text-sm font-medium transition-all duration-200 ${
              mode === m ? 'bg-green-600 text-white shadow-lg shadow-green-900/40' : 'text-gray-400 hover:text-white'}`}>
            {m === 'dataset' ? '🗂 Dataset' : '📤 Upload'}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-5 gap-6 items-start">

        {/* ── Left panel ── */}
        <div className="xl:col-span-3 space-y-3">
          {mode === 'upload' ? (
            <div
              onDragOver={e => { e.preventDefault(); setDragging(true) }}
              onDragLeave={() => setDragging(false)}
              onDrop={onDrop}
              onClick={() => fileRef.current?.click()}
              className={`relative rounded-2xl border-2 border-dashed cursor-pointer transition-all duration-300
                flex flex-col items-center justify-center gap-4 min-h-72
                ${dragging ? 'border-green-400 bg-green-950/20 scale-[1.01]' : 'border-gray-700 hover:border-gray-500 bg-gray-900/30'}`}
            >
              <input ref={fileRef} type="file" accept="image/*" className="hidden"
                onChange={e => e.target.files?.[0] && handleFile(e.target.files[0])} />

              {preview && mode === 'upload' ? (
                <img src={preview} alt="preview" className="max-h-60 rounded-xl object-contain" />
              ) : (
                <>
                  <div className={`w-20 h-20 rounded-2xl flex items-center justify-center text-4xl transition-all duration-200
                    ${dragging ? 'bg-green-900/60 scale-110' : 'bg-gray-800'}`}>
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
              {/* Source tabs */}
              <div className="flex gap-2">
                {(['clean', 'unclean'] as const).map(s => (
                  <button key={s} onClick={() => { setSource(s); setFilter('all') }}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                      source === s ? 'bg-gray-700 text-white' : 'text-gray-600 hover:text-gray-300'}`}>
                    {s === 'clean' ? '✓ data/clean' : '⚠ data/unclean'}
                    {dataset && <span className="ml-1 opacity-50">({(s === 'clean' ? dataset.clean : dataset.unclean).length})</span>}
                  </button>
                ))}
              </div>

              {/* Category filter pills */}
              <div className="flex flex-wrap gap-1.5">
                {categories.map(cat => (
                  <button key={cat} onClick={() => setFilter(cat)}
                    className={`px-3 py-1 rounded-full text-xs font-medium transition-all duration-200 border
                      ${filter === cat ? 'border-transparent text-white' : 'border-gray-800 text-gray-500 hover:text-white hover:border-gray-600'}`}
                    style={filter === cat ? { backgroundColor: cat === 'all' ? '#16a34a' : (COLOR[cat] ?? '#16a34a') } : {}}>
                    {cat !== 'all' && (EMOJI[cat] ?? '▪')} {cat === 'all' ? 'Tout' : cat}
                  </button>
                ))}
              </div>

              {/* Grid */}
              {!dataset ? (
                <div className="grid grid-cols-6 gap-2">
                  {Array.from({ length: 36 }).map((_, i) => (
                    <div key={i} className="aspect-square skeleton" style={{ animationDelay: `${i * 30}ms` }} />
                  ))}
                </div>
              ) : visible.length === 0 ? (
                <div className="text-center py-12 text-gray-700 text-sm">Aucune image</div>
              ) : (
                <div className="grid grid-cols-6 gap-1.5 max-h-[420px] overflow-y-auto pr-1">
                  {visible.map(item => (
                    <button key={item.path} onClick={() => pickDataset(item)}
                      className={`aspect-square rounded-lg overflow-hidden transition-all duration-150 ring-2 ring-offset-1 ring-offset-gray-950
                        ${selected === item.path
                          ? 'ring-green-400 scale-90'
                          : 'ring-transparent hover:scale-95 hover:ring-gray-600'}`}>
                      <img
                        src={`/api/image?path=${encodeURIComponent(item.path)}`}
                        alt={item.filename} loading="lazy"
                        className="w-full h-full object-cover"
                      />
                    </button>
                  ))}
                </div>
              )}
            </>
          )}
        </div>

        {/* ── Right panel: Result ── */}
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
              <p className="font-semibold">
                {error.includes('train') || error.includes('Modèle') ? '⚠️ Modèle non entraîné' : '❌ Erreur'}
              </p>
              <p className="text-xs opacity-80">{error}</p>
              {(error.includes('train') || error.includes('Modèle')) && (
                <a href="/setup" className="inline-block mt-2 px-3 py-1.5 bg-yellow-800/50 hover:bg-yellow-700/50 rounded-lg text-xs font-medium transition-colors">
                  → Aller dans Setup pour entraîner
                </a>
              )}
            </div>
          ) : result ? (
            <ResultCard result={result} preview={preview} />
          ) : (
            <div className="rounded-2xl border-2 border-dashed border-gray-800 flex flex-col items-center justify-center gap-3 py-16 text-gray-700">
              <div className="text-5xl">🔍</div>
              <p className="text-sm font-medium">Sélectionne une image</p>
              <p className="text-xs opacity-60">Le résultat apparaît ici</p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
