import { useCallback, useRef, useState } from 'react'

export default function ImageUploader({ onFileSelect }) {
  const dropRef = useRef(null)
  const inputRef = useRef(null)
  const [isDrag, setIsDrag] = useState(false)

  const handleDragOver = useCallback((e) => {
    e.preventDefault()
    setIsDrag(true)
  }, [])

  const handleDragLeave = useCallback(() => {
    setIsDrag(false)
  }, [])

  const handleDrop = useCallback((e) => {
    e.preventDefault()
    setIsDrag(false)
    const file = e.dataTransfer.files[0]
    if (file && file.type.startsWith('image/')) onFileSelect(file)
  }, [onFileSelect])

  const handleChange = (e) => {
    if (e.target.files[0]) onFileSelect(e.target.files[0])
  }

  return (
    <div
      ref={dropRef}
      onClick={() => inputRef.current.click()}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className={`cyber-panel max-w-md mx-auto p-12 text-center cursor-pointer transition-all duration-300 relative group overflow-hidden ${
        isDrag ? 'border-cyan-400 bg-cyan-900/20 shadow-[0_0_30px_rgba(0,240,255,0.2)]' : 'border-cyan-400/30 hover:border-cyan-400/80 hover:bg-cyan-900/10'
      }`}
      style={{ borderStyle: 'dashed', borderWidth: '2px' }}
    >
      {/* Glitch Overlay Effect on Hover */}
      <div className="absolute inset-0 bg-[url('data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI0IiBoZWlnaHQ9IjQiPgo8cmVjdCB3aWR0aD0iNCIgaGVpZ2h0PSI0IiBmaWxsPSIjMDAwIiBmaWxsLW9wYWNpdHk9IjAuMDUiLz4KPC9zdmc+')] opacity-0 group-hover:opacity-100 transition-opacity"></div>

      {/* Cyber Upload Icon */}
      <div className="relative w-20 h-20 mx-auto mb-6 bg-black border-2 border-cyan-400 flex items-center justify-center transform rotate-45 group-hover:rotate-0 transition-transform duration-500 shadow-[0_0_15px_rgba(0,240,255,0.4)]">
        <svg 
          className="w-10 h-10 text-cyan-400 transform -rotate-45 group-hover:rotate-0 transition-transform duration-500" 
          fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.5"
        >
          <path strokeLinecap="square" strokeLinejoin="miter" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" />
        </svg>
      </div>

      <h3 className="text-2xl font-display font-bold text-white mb-2 tracking-wider group-hover:neon-text-cyan transition-colors">
        DROP_IMAGE.DAT
      </h3>
      <p className="text-cyan-400/60 font-medium tracking-widest text-sm uppercase">
        &gt; CLICK_OR_DRAG [JPG, PNG, WEBP]
      </p>

      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        onChange={handleChange}
        className="hidden"
      />
    </div>
  )
}
