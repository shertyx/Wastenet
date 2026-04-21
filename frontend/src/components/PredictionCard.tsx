interface PredictionResult {
  filename: string
  class: string
  confidence: number
  recyclable: boolean
  final_label: string
  weight: number
  volume: number
  all_probs: Record<string, number>
}

const CLASS_COLORS: Record<string, string> = {
  cardboard: 'bg-yellow-700',
  glass: 'bg-blue-600',
  metal: 'bg-gray-500',
  paper: 'bg-yellow-500',
  plastic: 'bg-red-500',
  trash: 'bg-gray-700',
}

export default function PredictionCard({ result }: { result: PredictionResult }) {
  return (
    <div className="bg-gray-900 rounded-xl border border-gray-800 p-6 space-y-4">
      <div className="flex items-start justify-between gap-4">
        <div>
          <p className="text-gray-500 text-sm truncate max-w-48">{result.filename}</p>
          <h2 className="text-2xl font-bold capitalize mt-1">{result.class}</h2>
          <p className="text-gray-400 text-sm">Confiance : {(result.confidence * 100).toFixed(1)}%</p>
        </div>
        <span className={`shrink-0 px-4 py-2 rounded-full text-white font-semibold text-sm ${result.recyclable ? 'bg-green-600' : 'bg-red-600'}`}>
          {result.recyclable ? '♻ Recyclable' : '🗑 Trash'}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <div className="bg-gray-800 rounded-lg p-3 text-center">
          <p className="text-gray-400 text-xs uppercase tracking-wide">Poids estimé</p>
          <p className="text-xl font-semibold mt-1">{result.weight.toFixed(1)} g</p>
        </div>
        <div className="bg-gray-800 rounded-lg p-3 text-center">
          <p className="text-gray-400 text-xs uppercase tracking-wide">Volume estimé</p>
          <p className="text-xl font-semibold mt-1">{result.volume.toFixed(1)} cm³</p>
        </div>
      </div>

      <div>
        <p className="text-gray-400 text-xs uppercase tracking-wide mb-2">Probabilités</p>
        <div className="space-y-1.5">
          {Object.entries(result.all_probs)
            .sort(([, a], [, b]) => b - a)
            .map(([cls, prob]) => (
              <div key={cls} className="flex items-center gap-2">
                <span className="text-xs w-20 capitalize text-gray-400">{cls}</span>
                <div className="flex-1 bg-gray-800 rounded-full h-1.5">
                  <div
                    className={`h-1.5 rounded-full transition-all ${CLASS_COLORS[cls] ?? 'bg-gray-500'}`}
                    style={{ width: `${(prob * 100).toFixed(1)}%` }}
                  />
                </div>
                <span className="text-xs text-gray-400 w-12 text-right">{(prob * 100).toFixed(1)}%</span>
              </div>
            ))}
        </div>
      </div>
    </div>
  )
}
