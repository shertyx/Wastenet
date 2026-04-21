import { useEffect, useRef, useState } from 'react'
import axios from 'axios'

interface TrainState {
  status: 'idle' | 'training' | 'done' | 'error'
  epoch: number
  total_epochs: number
  train_loss: number | null
  val_loss: number | null
  accuracy: number | null
  best_accuracy: number | null
  message: string
  log: string[]
}

export default function Setup() {
  const [trainState, setTrainState] = useState<TrainState | null>(null)
  const [modelTrained, setModelTrained] = useState<boolean | null>(null)
  const logRef = useRef<HTMLDivElement>(null)

  async function fetchStatus() {
    const [{ data: ms }, { data: ts }] = await Promise.all([
      axios.get('/api/model/status'),
      axios.get<TrainState>('/api/train/status'),
    ])
    setModelTrained(ms.trained)
    setTrainState(ts)
    return ts
  }

  useEffect(() => { fetchStatus() }, [])

  useEffect(() => {
    if (trainState?.status !== 'training') return
    const id = setInterval(async () => {
      const ts = await fetchStatus()
      if (ts.status !== 'training') clearInterval(id)
    }, 1000)
    return () => clearInterval(id)
  }, [trainState?.status])

  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight
  }, [trainState?.log])

  async function startTraining() {
    await axios.post('/api/train')
    fetchStatus()
  }

  async function shutdown() {
    try { await axios.post('/api/shutdown') } catch {}
    window.close()
  }

  const isTraining = trainState?.status === 'training'
  const isDone = trainState?.status === 'done'
  const isError = trainState?.status === 'error'
  const progress = trainState && trainState.total_epochs > 0
    ? Math.round((trainState.epoch / trainState.total_epochs) * 100)
    : 0

  return (
    <div className="space-y-8 max-w-2xl">
      <h1 className="text-2xl font-bold">Setup</h1>

      {/* Model status */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 flex items-center justify-between">
        <div>
          <p className="text-sm text-gray-400 uppercase tracking-wide mb-1">Statut du modèle</p>
          <p className="font-semibold text-lg">
            {modelTrained === null ? '…' : modelTrained ? 'WasteNet entraîné ✓' : 'Modèle non entraîné'}
          </p>
          {modelTrained && <p className="text-sm text-gray-500 mt-0.5">models/wastenet.pth</p>}
        </div>
        <div className={`w-4 h-4 rounded-full ${modelTrained === null ? 'bg-gray-600' : modelTrained ? 'bg-green-500' : 'bg-red-500'}`} />
      </div>

      {/* Train section */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-5">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-lg font-semibold">Entraîner le modèle</h2>
            <p className="text-sm text-gray-400 mt-0.5">CNN WasteNet — 6 classes — jusqu'à {trainState?.total_epochs ?? 15} epochs</p>
          </div>
          <button
            onClick={startTraining}
            disabled={isTraining}
            className={`px-5 py-2.5 rounded-lg font-semibold text-sm transition-all ${
              isTraining
                ? 'bg-gray-700 text-gray-500 cursor-not-allowed'
                : isDone
                ? 'bg-green-700 hover:bg-green-600 text-white'
                : 'bg-green-600 hover:bg-green-500 text-white'
            }`}
          >
            {isTraining ? (
              <span className="flex items-center gap-2">
                <span className="inline-block w-3.5 h-3.5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                Entraînement…
              </span>
            ) : isDone ? '🔁 Ré-entraîner' : '▶ Lancer l\'entraînement'}
          </button>
        </div>

        {/* Progress bar */}
        {(isTraining || isDone || isError) && (
          <div className="space-y-2">
            <div className="flex justify-between text-xs text-gray-400">
              <span>
                {isTraining ? `Epoch ${trainState!.epoch} / ${trainState!.total_epochs}` : isDone ? 'Terminé' : 'Erreur'}
              </span>
              <span>{progress}%</span>
            </div>
            <div className="w-full bg-gray-800 rounded-full h-2">
              <div
                className={`h-2 rounded-full transition-all duration-500 ${isError ? 'bg-red-500' : isDone ? 'bg-green-500' : 'bg-green-400'}`}
                style={{ width: `${isDone ? 100 : progress}%` }}
              />
            </div>
          </div>
        )}

        {/* Live metrics */}
        {(isTraining || isDone) && trainState?.accuracy !== null && (
          <div className="grid grid-cols-3 gap-3">
            {[
              { label: 'Train Loss', value: trainState!.train_loss?.toFixed(4) },
              { label: 'Val Loss',   value: trainState!.val_loss?.toFixed(4) },
              { label: 'Accuracy',   value: trainState!.accuracy !== null ? `${(trainState!.accuracy * 100).toFixed(1)}%` : null },
            ].map(({ label, value }) => (
              <div key={label} className="bg-gray-800 rounded-lg p-3 text-center">
                <p className="text-gray-500 text-xs uppercase tracking-wide">{label}</p>
                <p className="font-semibold mt-1">{value ?? '—'}</p>
              </div>
            ))}
          </div>
        )}

        {/* Best accuracy badge */}
        {isDone && trainState?.best_accuracy !== null && (
          <div className="bg-green-950 border border-green-800 rounded-lg p-4 text-center">
            <p className="text-green-300 font-semibold text-lg">
              Meilleure accuracy : {((trainState!.best_accuracy ?? 0) * 100).toFixed(1)}%
            </p>
            <p className="text-green-600 text-sm mt-1">Modèle sauvegardé dans models/</p>
          </div>
        )}

        {/* Error */}
        {isError && (
          <div className="bg-red-950 border border-red-800 rounded-lg p-4">
            <p className="text-red-400 text-sm">{trainState?.message}</p>
          </div>
        )}

        {/* Log */}
        {(isTraining || isDone || isError) && (trainState?.log?.length ?? 0) > 0 && (
          <div>
            <p className="text-gray-500 text-xs uppercase tracking-wide mb-2">Log</p>
            <div
              ref={logRef}
              className="bg-gray-950 border border-gray-800 rounded-lg p-3 h-36 overflow-y-auto font-mono text-xs text-gray-400 space-y-0.5"
            >
              {trainState!.log.map((line, i) => (
                <p key={i} className={line.startsWith('✅') || line.startsWith('  ✓') ? 'text-green-400' : line.startsWith('❌') ? 'text-red-400' : ''}>
                  {line}
                </p>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Shutdown */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold">Arrêter l'application</h2>
          <p className="text-sm text-gray-400 mt-0.5">Ferme le serveur Flask et le frontend</p>
        </div>
        <button
          onClick={shutdown}
          className="px-5 py-2.5 bg-red-600 hover:bg-red-700 text-white rounded-lg font-semibold text-sm transition-colors"
        >
          ⏹ Shutdown
        </button>
      </div>
    </div>
  )
}
