export default function Header() {
  return (
    <header className="text-center mb-12 pt-8">
      {/* System Status Badge */}
      <div className="inline-flex items-center gap-3 px-4 py-1.5 border border-cyan-500/40 bg-cyan-500/10 text-cyan-400 text-[11px] font-bold uppercase tracking-[0.2em] mb-6 shadow-[0_0_10px_rgba(0,240,255,0.15)]">
        <span className="w-2 h-2 bg-cyan-400 animate-pulse shadow-[0_0_8px_#00f0ff]" />
        SYSTEM // ONLINE :: NEURAL_LINK_ESTABLISHED
      </div>

      {/* Cyber Title */}
      <h1 className="font-display text-5xl md:text-7xl font-black mb-4 neon-text-cyan tracking-wider">
        SCENE<span className="text-white">_</span>CLASSIFIER
      </h1>

      {/* Subtitle */}
      <p className="text-cyan-100/70 text-lg max-w-lg mx-auto mb-8 font-medium tracking-wide">
        &gt; INITIATE_UPLOAD SEQUENCE FOR TOPOGRAPHICAL ANALYSIS.
      </p>

      {/* Class Targets */}
      <div className="flex flex-wrap justify-center gap-3">
        {['Buildings', 'Forest', 'Glacier', 'Mountain', 'Sea', 'Street'].map((c) => (
          <div
            key={c}
            className="px-4 py-1 border border-pink-500/30 bg-pink-500/5 text-pink-400 text-xs font-bold uppercase tracking-widest font-display relative overflow-hidden"
          >
            <div className="absolute top-0 left-0 w-1 h-full bg-pink-500/50"></div>
            TARGET::{c}
          </div>
        ))}
      </div>
    </header>
  )
}
