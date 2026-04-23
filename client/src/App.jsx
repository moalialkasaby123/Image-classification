import { useState, useEffect } from 'react'
import Header from './components/Header'
import ImageUploader from './components/ImageUploader'
import ResultDisplay from './components/ResultDisplay'
import StatsChart from './components/StatsChart'
import axios from 'axios'

export default function App() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [stats, setStats] = useState(null)
  const [activeTab, setActiveTab] = useState('classify')

  useEffect(() => {
    axios.get('/stats').then(r => setStats(r.data)).catch(() => {})
  }, [])

  const handleFileSelect = (selectedFile) => {
    setFile(selectedFile)
    setPreview(URL.createObjectURL(selectedFile))
    setResult(null)
    setError(null)
  }

  const handleClassify = async () => {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const formData = new FormData()
      formData.append('file', file)
      const res = await axios.post('/predict', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      })
      setResult(res.data)
    } catch (err) {
      setError(err.response?.data?.detail || 'Classification failed.')
    } finally {
      setLoading(false)
    }
  }

  const handleReset = () => {
    setFile(null)
    setPreview(null)
    setResult(null)
    setError(null)
  }

  return (
    <div className="min-h-screen relative p-4 lg:p-8">
      {/* Decorative Cyber Elements */}
      <div className="fixed top-0 left-0 w-full h-1 bg-gradient-to-r from-cyan-400 via-pink-500 to-cyan-400 opacity-80 z-50 shadow-[0_0_15px_rgba(0,240,255,0.8)]"></div>
      
      <div className="max-w-5xl mx-auto">
        <Header />

        {/* Tabs */}
        <div className="flex justify-center gap-4 mb-10">
          {['classify', 'stats'].map((tab) => (
            <button
              key={tab}
              onClick={() => setActiveTab(tab)}
              className={`px-8 py-3 text-sm font-bold cursor-pointer cyber-btn ${
                activeTab === tab ? 'cyber-btn-active' : ''
              }`}
            >
              {tab === 'classify' ? 'System_Init::Classify' : 'System_Init::Metrics'}
            </button>
          ))}
        </div>

        {/* Classify Tab */}
        {activeTab === 'classify' && (
          <div className="animate-in fade-in zoom-in duration-300">
            {!preview && <ImageUploader onFileSelect={handleFileSelect} />}

            {preview && !result && (
              <div className="cyber-panel p-8 max-w-lg mx-auto">
                <div className="relative mb-6">
                  <div className="absolute inset-0 border-2 border-cyan-400/30 animate-pulse rounded-lg"></div>
                  <img src={preview} alt="Preview" className="w-full max-h-72 object-cover rounded-lg relative z-10" />
                  {/* Scanning line effect overlay */}
                  <div className="absolute top-0 left-0 w-full h-1 bg-cyan-400/80 shadow-[0_0_10px_#00f0ff] animate-[scan_2s_ease-in-out_infinite] z-20"></div>
                </div>
                
                <style>{`
                  @keyframes scan {
                    0% { top: 0; opacity: 0; }
                    10% { opacity: 1; }
                    90% { opacity: 1; }
                    100% { top: 100%; opacity: 0; }
                  }
                `}</style>

                <div className="flex gap-4 justify-center">
                  <button
                    onClick={handleClassify}
                    disabled={loading}
                    className="px-8 py-3 cyber-btn text-base font-bold disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer flex items-center gap-2 w-full justify-center"
                  >
                    {loading ? (
                      <>
                        <span className="inline-block w-4 h-4 border-2 border-cyan-400 border-t-transparent rounded-full animate-spin"></span>
                        PROCESSING...
                      </>
                    ) : 'EXECUTE_CLASSIFY'}
                  </button>
                  <button
                    onClick={handleReset}
                    className="px-6 py-3 cyber-btn text-sm opacity-80 hover:opacity-100 cursor-pointer"
                    style={{ borderColor: '#ff0055', color: '#ff0055' }}
                  >
                    ABORT
                  </button>
                </div>
                {error && (
                  <div className="mt-4 p-3 border border-red-500/50 bg-red-500/10 text-red-400 text-center text-sm font-bold tracking-wider">
                    [ERROR] {error}
                  </div>
                )}
              </div>
            )}

            {result && (
              <ResultDisplay result={result} preview={preview} onReset={handleReset} />
            )}
          </div>
        )}

        {/* Stats Tab */}
        {activeTab === 'stats' && stats && (
          <div className="animate-in fade-in slide-in-from-bottom-4 duration-300">
            <StatsChart stats={stats} />
          </div>
        )}

        <footer className="text-center text-cyan-700/60 text-xs mt-16 pb-6 font-display tracking-widest uppercase">
          Neural_Net v1.0 &middot; Sec_Level: ALPHA &middot; Terminal Ready
        </footer>
      </div>
    </div>
  )
}
