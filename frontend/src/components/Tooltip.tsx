import { useState, useRef, useEffect } from 'react'
import { createPortal } from 'react-dom'

export default function Tooltip({ text }: { text: string }) {
  const [open, setOpen] = useState(false)
  const [pos, setPos] = useState({ bottom: 0, left: 0 })
  const btnRef = useRef<HTMLButtonElement>(null)

  function calcPos() {
    if (!btnRef.current) return
    const r = btnRef.current.getBoundingClientRect()
    setPos({ bottom: window.innerHeight - r.top + 8, left: r.left + r.width / 2 })
  }

  useEffect(() => {
    if (!open) return
    function handle(e: MouseEvent) {
      if (btnRef.current && !btnRef.current.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('mousedown', handle)
    return () => document.removeEventListener('mousedown', handle)
  }, [open])

  return (
    <span className="inline-flex items-center" style={{ verticalAlign: 'middle' }}>
      <button
        ref={btnRef}
        onMouseEnter={() => { calcPos(); setOpen(true) }}
        onMouseLeave={() => setOpen(false)}
        onClick={e => { e.stopPropagation(); calcPos(); setOpen(o => !o) }}
        className="w-4 h-4 rounded-full bg-gray-700 hover:bg-gray-600 text-gray-400 hover:text-white
          text-[10px] font-bold flex items-center justify-center transition-colors cursor-help ml-1 shrink-0"
        aria-label="Aide"
      >?</button>
      {open && createPortal(
        <div
          className="w-64 bg-gray-800 border border-gray-700 rounded-xl p-3 shadow-2xl pointer-events-none"
          style={{ position: 'fixed', bottom: pos.bottom, left: pos.left, transform: 'translateX(-50%)', zIndex: 9999 }}
        >
          <p className="text-gray-300 text-xs leading-relaxed">{text}</p>
          <div className="absolute top-full left-1/2 -translate-x-1/2 w-2 h-2 bg-gray-800
            border-r border-b border-gray-700 rotate-45 -mt-1" />
        </div>,
        document.body
      )}
    </span>
  )
}
