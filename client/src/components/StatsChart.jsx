import { useEffect, useRef } from 'react'
import gsap from 'gsap'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Legend, AreaChart, Area,
} from 'recharts'

const ChartTooltip = ({ active, payload, label, isLoss }) => {
  if (!active || !payload) return null
  return (
    <div className="bg-black/90 border border-cyan-500/50 p-3 shadow-[0_0_15px_rgba(0,240,255,0.2)] font-display text-sm tracking-wider">
      <p className="text-cyan-400 mb-2 border-b border-cyan-400/30 pb-1">EPOCH_{label}</p>
      {payload.map((e) => (
        <p key={e.name} style={{ color: e.color }} className="font-bold flex justify-between gap-4">
          <span>{e.name}:</span>
          <span>{isLoss ? e.value.toFixed(4) : `${(e.value * 100).toFixed(1)}%`}</span>
        </p>
      ))}
    </div>
  )
}

export default function StatsChart({ stats }) {
  const ref = useRef(null)

  useEffect(() => {
    gsap.from(ref.current.children, {
      y: 20, opacity: 0, stagger: 0.15, duration: 0.6, ease: 'power3.out',
    })
  }, [])

  const cnn = stats.cnn_scratch || {}
  const transfer = stats.transfer_mobilenetv2 || {}
  const epochs = Math.max(cnn.train_acc?.length || 0, transfer.train_acc?.length || 0)

  const accData = Array.from({ length: epochs }, (_, i) => ({
    epoch: i + 1,
    'CNN Val': cnn.val_acc?.[i] ?? null,
    'Transfer Val': transfer.val_acc?.[i] ?? null,
    'CNN Train': cnn.train_acc?.[i] ?? null,
    'Transfer Train': transfer.train_acc?.[i] ?? null,
  }))

  const lossData = Array.from({ length: epochs }, (_, i) => ({
    epoch: i + 1,
    'CNN Train': cnn.train_loss?.[i] ?? null,
    'CNN Val': cnn.val_loss?.[i] ?? null,
    'Transfer Train': transfer.train_loss?.[i] ?? null,
    'Transfer Val': transfer.val_loss?.[i] ?? null,
  }))

  return (
    <div ref={ref} className="space-y-6">
      {/* Accuracy Summary Cards */}
      <div className="grid grid-cols-2 gap-4">
        <div className="cyber-panel p-6 text-center group">
          <p className="text-xs font-display uppercase tracking-[0.2em] text-pink-500 mb-2">MODEL_01 // CNN_BASE</p>
          <p className="text-4xl md:text-5xl font-display font-black neon-text-pink">
            {((cnn.test_accuracy || 0) * 100).toFixed(1)}%
          </p>
          <p className="text-pink-500/60 text-xs mt-2 font-display tracking-widest">FINAL_ACCURACY</p>
        </div>
        <div className="cyber-panel p-6 text-center group">
          <p className="text-xs font-display uppercase tracking-[0.2em] text-cyan-400 mb-2">MODEL_02 // TRANSFER</p>
          <p className="text-4xl md:text-5xl font-display font-black neon-text-cyan">
            {((transfer.test_accuracy || 0) * 100).toFixed(1)}%
          </p>
          <p className="text-cyan-400/60 text-xs mt-2 font-display tracking-widest">FINAL_ACCURACY</p>
        </div>
      </div>

      {/* Accuracy Chart */}
      <div className="cyber-panel p-6">
        <h3 className="text-sm font-display font-bold text-white uppercase tracking-widest mb-6 flex items-center gap-2">
          <span className="w-2 h-2 bg-cyan-400"></span>
          ACCURACY_TRAJECTORY
        </h3>
        <ResponsiveContainer width="100%" height={300}>
          <AreaChart data={accData}>
            <defs>
              <linearGradient id="gCnn" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#ff0055" stopOpacity={0.3} />
                <stop offset="95%" stopColor="#ff0055" stopOpacity={0} />
              </linearGradient>
              <linearGradient id="gTransfer" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#00f0ff" stopOpacity={0.3} />
                <stop offset="95%" stopColor="#00f0ff" stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="#111" />
            <XAxis dataKey="epoch" stroke="#444" tick={{ fill: '#888', fontFamily: 'Orbitron', fontSize: 10 }} />
            <YAxis stroke="#444" tick={{ fill: '#888', fontFamily: 'Orbitron', fontSize: 10 }} domain={[0.3, 1]} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
            <Tooltip content={<ChartTooltip />} />
            <Legend wrapperStyle={{ fontFamily: 'Orbitron', fontSize: 11, color: '#aaa', paddingTop: '10px' }} />
            <Area type="step" dataKey="CNN Val" stroke="#ff0055" fill="url(#gCnn)" strokeWidth={2} dot={false} />
            <Area type="step" dataKey="Transfer Val" stroke="#00f0ff" fill="url(#gTransfer)" strokeWidth={2} dot={false} />
            <Line type="step" dataKey="CNN Train" stroke="#ff0055" strokeWidth={1} strokeDasharray="3 3" dot={false} />
            <Line type="step" dataKey="Transfer Train" stroke="#00f0ff" strokeWidth={1} strokeDasharray="3 3" dot={false} />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      {/* Loss Chart */}
      <div className="cyber-panel p-6">
        <h3 className="text-sm font-display font-bold text-white uppercase tracking-widest mb-6 flex items-center gap-2">
          <span className="w-2 h-2 bg-pink-500"></span>
          LOSS_DEGRADATION
        </h3>
        <ResponsiveContainer width="100%" height={300}>
          <LineChart data={lossData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#111" />
            <XAxis dataKey="epoch" stroke="#444" tick={{ fill: '#888', fontFamily: 'Orbitron', fontSize: 10 }} />
            <YAxis stroke="#444" tick={{ fill: '#888', fontFamily: 'Orbitron', fontSize: 10 }} />
            <Tooltip content={<ChartTooltip isLoss />} />
            <Legend wrapperStyle={{ fontFamily: 'Orbitron', fontSize: 11, color: '#aaa', paddingTop: '10px' }} />
            <Line type="step" dataKey="CNN Train" stroke="#ff0055" strokeWidth={2} dot={false} />
            <Line type="step" dataKey="CNN Val" stroke="#ff0055" strokeWidth={1} strokeDasharray="3 3" dot={false} />
            <Line type="step" dataKey="Transfer Train" stroke="#00f0ff" strokeWidth={2} dot={false} />
            <Line type="step" dataKey="Transfer Val" stroke="#00f0ff" strokeWidth={1} strokeDasharray="3 3" dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}
