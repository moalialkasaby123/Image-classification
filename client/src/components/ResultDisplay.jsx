import { useEffect, useRef } from 'react'
import gsap from 'gsap'

export default function ResultDisplay({ result, preview, onReset }) {
  const containerRef = useRef(null)
  const barsRef = useRef([])

  useEffect(() => {
    gsap.from(containerRef.current.children, {
      y: 20, opacity: 0, stagger: 0.15, duration: 0.6, ease: 'power3.out',
    })
    barsRef.current.forEach((bar, i) => {
      if (bar) {
        gsap.from(bar, {
          scaleX: 0, duration: 0.8, delay: 0.3 + i * 0.1,
          ease: 'expo.out', transformOrigin: 'left center',
        })
      }
    })
  }, [])

  const sorted = Object.entries(result.probabilities).sort((a, b) => b[1] - a[1])

  return (
    <div ref={containerRef} className="max-w-3xl mx-auto space-y-6">
      
      <div className="grid md:grid-cols-5 gap-6">
        {/* Left Side: Image */}
        {preview && (
          <div className="md:col-span-2 cyber-panel p-2">
            <div className="relative h-full min-h-[200px]">
              <div className="absolute top-0 left-0 w-4 h-4 border-t-2 border-l-2 border-cyan-400 z-10"></div>
              <div className="absolute bottom-0 right-0 w-4 h-4 border-b-2 border-r-2 border-cyan-400 z-10"></div>
              <img src={preview} alt="Classified" className="w-full h-full object-cover filter contrast-125 saturate-110" />
              <div className="absolute top-2 right-2 bg-black/80 px-2 py-1 text-[10px] font-display text-cyan-400 border border-cyan-400/50">REC</div>
            </div>
          </div>
        )}

        {/* Right Side: Primary Result */}
        <div className="md:col-span-3 cyber-panel p-6 flex flex-col justify-center items-start relative overflow-hidden">
          {/* Background decorative text */}
          <div className="absolute -right-4 -bottom-4 text-[120px] font-display font-black text-white/[0.02] uppercase leading-none select-none pointer-events-none">
            {result.prediction}
          </div>
          
          <p className="text-xs font-display uppercase tracking-[0.3em] text-pink-500 mb-2 border-b border-pink-500/30 pb-1 w-full">MATCH_FOUND</p>
          <h2 className="text-5xl font-display font-black uppercase mb-3 neon-text-cyan">
            {result.prediction}
          </h2>
          <div className="flex items-center gap-3 bg-black/50 px-4 py-2 border border-cyan-400/20">
            <span className="text-sm uppercase tracking-widest text-cyan-400/70">CONFIDENCE:</span>
            <span className="text-2xl font-bold font-display text-cyan-400">
              {result.confidence.toFixed(1)}%
            </span>
          </div>
        </div>
      </div>

      {/* Probability Bars */}
      <div className="cyber-panel p-6">
        <h3 className="text-sm font-display font-bold text-cyan-400 uppercase tracking-widest mb-6 flex items-center gap-2">
          <span className="w-2 h-2 bg-pink-500 animate-pulse"></span>
          DATA_DISTRIBUTION_ANALYSIS
        </h3>
        <div className="space-y-4">
          {sorted.map(([name, pct], i) => {
            const isTop = i === 0;
            return (
              <div key={name} className="flex items-center gap-4 group">
                <span className={`w-28 text-right text-sm font-display uppercase tracking-wider shrink-0 ${isTop ? 'text-cyan-400' : 'text-gray-400'}`}>
                  {name}
                </span>
                <div className="flex-1 h-4 bg-black border border-gray-800 relative overflow-hidden">
                  {/* Grid background for the bar */}
                  <div className="absolute inset-0 bg-[url('data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI0IiBoZWlnaHQ9IjQiPjxyZWN0IHdpZHRoPSIxIiBoZWlnaHQ9IjQiIGZpbGw9IiMzMzMiLz48L3N2Zz4=')] opacity-30"></div>
                  <div
                    ref={(el) => (barsRef.current[i] = el)}
                    className={`h-full relative z-10 ${
                      isTop
                        ? 'bg-cyan-400 shadow-[0_0_10px_#00f0ff]'
                        : 'bg-pink-500/60 shadow-[0_0_5px_#ff0055]'
                    }`}
                    style={{ width: `${Math.max(pct, 1)}%` }}
                  >
                    {isTop && (
                      <div className="absolute right-0 top-0 bottom-0 w-2 bg-white opacity-50 animate-pulse"></div>
                    )}
                  </div>
                </div>
                <span className={`w-16 text-right font-display text-sm font-bold ${isTop ? 'text-cyan-400' : 'text-gray-400'}`}>
                  {pct.toFixed(1)}%
                </span>
              </div>
            )
          })}
        </div>
      </div>

      <div className="text-center pt-4">
        <button
          onClick={onReset}
          className="cyber-btn px-10 py-4 font-bold"
        >
          &lt; RETURN_AND_RETRY /&gt;
        </button>
      </div>
    </div>
  )
}
