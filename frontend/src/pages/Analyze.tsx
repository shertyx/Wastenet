import { useState, useRef, useEffect } from 'react'
import axios from 'axios'
import PredictionCard from '../components/PredictionCard'

type Mode = 'upload' | 'dataset'

interface DatasetItem {
  path: string
  filename: string
  folder: string
  dataset: string
}

interface DatasetImages {
  clean: DatasetItem[]
  unclean: DatasetItem[]
}

interface PredictionResult {
  id: string
  filename: string
  class: string
  confidence: number
  recyclable: boolean
  final_label: string
  weight: number
  volume: number
  all_probs: Record<string, number>
}

export default function Analyze() {
  const [mode, setMode] = useState<Mode>('upload')
  const [preview, setPreview] = useState<string | null>(null)
  const [result, setResult] = useState<PredictionResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [datasetImages, setDatasetImages] = useState<DatasetImages | null>(null)
  const [datasetFilter, setDatasetFilter] = useState<'clean' | 'unclean'>('clean')
  const fileRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (mode === 'dataset' && !datasetImages) {
      axios.get<DatasetImages>('/api/dataset-images').then(r => setDatasetImages(r.data))
    }
  }, [mode, datasetImages])

  function handleModeChange(newMode: Mode) {
    setMode(newMode)
    setResult(null)
    setError(null)
    setPreview(null)
  }

  async function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    if (!file) return
    setPreview(URL.createObjectURL(file))
    setResult(null)
    setError(null)
    setLoading(true)
    try {
      const form = new FormData()
      form.append('file', file)
      const { data } = await axios.post<PredictionResult>('/api/predict', form)
      setResult(data)
    } catch (err: unknown) {
      const msg = axios.isAxiosError(err) ? err.response?.data?.error : 'Erreur serveur'
      setError(msg ?? 'Erreur inconnue')
    } finally {
      setLoading(false)
    }
  }

  async function handleDatasetSelect(item: DatasetItem) {
    setPreview(`/api/image?path=${encodeURIComponent(item.path)}`)
    setResult(null)
    setError(null)
    setLoading(true)
    try {
      const { data } = await axios.post<PredictionResult>('/api/predict', { path: item.path })
      setResult(data)
    } catch (err: unknown) {
      const msg = axios.isAxiosError(err) ? err.response?.data?.error : 'Erreur serveur'
      setError(msg ?? 'Erreur inconnue')
    } finally {
      setLoading(false)
    }
  }

  const currentDataset = datasetImages?.[datasetFilter] ?? []

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold">Analyser un déchet</h1>

      <div className="flex bg-gray-900 rounded-lg p-1 w-fit border border-gray-800">
        {(['upload', 'dataset'] as Mode[]).map((m) => (
          <button
            key={m}
            onClick={() => handleModeChange(m)}
            className={`px-4 py-2 rounded-md text-sm font-medium transition-colors ${mode === m ? 'bg-green-600 text-white' : 'text-gray-400 hover:text-white'}`}
          >
            {m === 'upload' ? '📤 Upload une image' : '🗂 Choisir depuis le dataset'}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div>
          {mode === 'upload' ? (
            <div
              onClick={() => fileRef.current?.click()}
              className="border-2 border-dashed border-gray-700 hover:border-green-500 rounded-xl p-8 text-center cursor-pointer transition-colors min-h-48 flex flex-col items-center justify-center"
            >
              <input ref={fileRef} type="file" accept="image/*" className="hidden" onChange={handleFileUpload} />
              {preview ? (
                <img src={preview} alt="preview" className="max-h-64 mx-auto rounded-lg object-contain" />
              ) : (
                <>
                  <p className="text-4xl mb-3">📷</p>
                  <p className="text-gray-400">Cliquez pour sélectionner une image</p>
                  <p className="text-gray-600 text-sm mt-1">JPG, PNG acceptés</p>
                </>
              )}
            </div>
          ) : (
            <div className="space-y-3">
              <div className="flex gap-2">
                {(['clean', 'unclean'] as const).map((d) => (
                  <button
                    key={d}
                    onClick={() => setDatasetFilter(d)}
                    className={`px-3 py-1.5 rounded-lg text-sm font-medium transition-colors ${datasetFilter === d ? 'bg-green-600 text-white' : 'bg-gray-800 text-gray-400 hover:text-white'}`}
                  >
                    {d === 'clean' ? 'data/clean' : 'data/unclean'}
                    <span className="ml-1 text-xs opacity-70">({datasetImages?.[d].length ?? '…'})</span>
                  </button>
                ))}
              </div>

              {!datasetImages && (
                <p className="text-gray-500 text-sm animate-pulse">Chargement des images…</p>
              )}

              <div className="grid grid-cols-4 gap-2 max-h-72 overflow-y-auto pr-1">
                {currentDataset.slice(0, 80).map((item) => (
                  <button
                    key={item.path}
                    onClick={() => handleDatasetSelect(item)}
                    title={item.filename}
                    className="aspect-square rounded-lg overflow-hidden border-2 border-transparent hover:border-green-500 transition-colors"
                  >
                    <img
                      src={`/api/image?path=${encodeURIComponent(item.path)}`}
                      alt={item.filename}
                      className="w-full h-full object-cover"
                      loading="lazy"
                    />
                  </button>
                ))}
              </div>

              {preview && (
                <div className="mt-2">
                  <p className="text-gray-500 text-xs mb-1">Image sélectionnée :</p>
                  <img src={preview} alt="selected" className="max-h-40 rounded-lg object-contain" />
                </div>
              )}
            </div>
          )}
        </div>

        <div>
          {loading && (
            <div className="flex flex-col items-center justify-center h-48 gap-3 text-green-400">
              <div className="animate-spin rounded-full h-10 w-10 border-b-2 border-green-400" />
              <p className="text-sm text-gray-400">Analyse en cours…</p>
            </div>
          )}
          {error && !loading && (
            <div className={`rounded-lg p-4 text-sm border ${error.includes('train.py') ? 'bg-yellow-950 border-yellow-800 text-yellow-300' : 'bg-red-950 border-red-800 text-red-400'}`}>
              <p className="font-semibold mb-1">{error.includes('train.py') ? '⚠️ Modèle non entraîné' : '❌ Erreur'}</p>
              <p>{error}</p>
            </div>
          )}
          {result && !loading && <PredictionCard result={result} />}
          {!result && !loading && !error && (
            <div className="flex flex-col items-center justify-center h-48 text-gray-600 border-2 border-dashed border-gray-800 rounded-xl gap-2">
              <p className="text-3xl">🔍</p>
              <p className="text-sm">Le résultat apparaîtra ici</p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
