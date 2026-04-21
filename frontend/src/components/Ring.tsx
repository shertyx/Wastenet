import { useEffect, useState } from 'react'

export default function Ring({ value, size = 88 }: { value: number; size?: number }) {
  const r = size / 2 - 9
  const circ = 2 * Math.PI * r
  const [drawn, setDrawn] = useState(0)

  useEffect(() => {
    const t = setTimeout(() => setDrawn(value), 100)
    return () => clearTimeout(t)
  }, [value])

  const color = value > 0.8 ? '#22c55e' : value > 0.55 ? '#f59e0b' : '#ef4444'
  const offset = circ * (1 - drawn)

  return (
    <svg width={size} height={size}>
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="#1e1e30" strokeWidth={7} />
      <circle
        cx={size / 2} cy={size / 2} r={r}
        fill="none" stroke={color} strokeWidth={7}
        strokeDasharray={circ} strokeDashoffset={offset}
        strokeLinecap="round"
        transform={`rotate(-90 ${size / 2} ${size / 2})`}
        style={{ transition: 'stroke-dashoffset 1.1s cubic-bezier(0.4,0,0.2,1)' }}
      />
      <text x={size / 2} y={size / 2 - 3} textAnchor="middle" fill="white" fontSize={size * 0.21} fontWeight="700">
        {Math.round(drawn * 100)}%
      </text>
      <text x={size / 2} y={size / 2 + 12} textAnchor="middle" fill="#4b5563" fontSize={size * 0.13}>
        conf.
      </text>
    </svg>
  )
}
