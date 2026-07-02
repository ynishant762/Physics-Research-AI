import React, { useState, useCallback } from 'react'
import { useDropzone } from 'react-dropzone'
import { FileText, FlaskConical, CheckCircle, Loader2, X, FolderOpen } from 'lucide-react'
import { uploadPaper, uploadExperimentalData, indexPaper } from '../utils/api'
import { useStore } from '../utils/store'
import { useWebSocket } from '../hooks/useWebSocket'
import toast from 'react-hot-toast'

function DropZone({ accept, label, hint, icon: Icon, onDrop }) {
  const { getRootProps, getInputProps, isDragActive } = useDropzone({ onDrop, accept, multiple: false })
  return (
    <div {...getRootProps()} className={`dropzone${isDragActive ? ' active' : ''}`}>
      <input {...getInputProps()} />
      <Icon size={28} className="dropzone-icon" />
      <div className="dropzone-text">{label}</div>
      <div className="dropzone-hint">{hint || 'Drop here or click to select'}</div>
    </div>
  )
}

function FileItem({ file, status, onRemove, id }) {
  const borderMap = {
    uploading: 'rgba(251,191,36,0.25)',
    indexing:  'rgba(79,124,255,0.25)',
    done:      'rgba(52,211,153,0.25)',
    error:     'rgba(248,113,113,0.25)',
  }
  return (
    <div style={{
      display: 'flex', alignItems: 'center', gap: 10, padding: '10px 12px',
      borderRadius: 'var(--radius-sm)', border: `1px solid ${borderMap[status] || 'var(--border)'}`,
      background: 'var(--bg-card)', fontSize: 13
    }}>
      <FileText size={15} color="var(--text-muted)" style={{ flexShrink: 0 }} />
      <span style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', color: 'var(--text-secondary)' }}>{file.name}</span>
      <span style={{ fontSize: 11, color: 'var(--text-muted)', flexShrink: 0 }}>{(file.size / 1024 / 1024).toFixed(1)} MB</span>
      {status === 'uploading' && <Loader2 size={14} color="var(--yellow)" style={{ animation: 'spin 0.8s linear infinite', flexShrink: 0 }} />}
      {status === 'indexing'  && <Loader2 size={14} color="var(--accent)" style={{ animation: 'spin 0.8s linear infinite', flexShrink: 0 }} />}
      {status === 'done'      && <CheckCircle size={14} color="var(--green)" style={{ flexShrink: 0 }} />}
      {status !== 'uploading' && status !== 'indexing' && (
        <button className="btn-icon" style={{ padding: 3 }} onClick={() => onRemove(id)}>
          <X size={13} />
        </button>
      )}
    </div>
  )
}

export default function UploadPage() {
  const [paperFiles, setPaperFiles] = useState([])
  const [dataFiles, setDataFiles] = useState([])
  const [description, setDescription] = useState('')
  const [analyzeAfterUpload, setAnalyzeAfterUpload] = useState(true)
  const { currentProject, clearStream, clearAgents } = useStore()
  const { send } = useWebSocket()

  const onDropPaper = useCallback(async (acceptedFiles) => {
    for (const file of acceptedFiles) {
      const entry = { file, status: 'uploading', id: Date.now() + Math.random() }
      setPaperFiles(prev => [entry, ...prev])
      try {
        const result = await uploadPaper(file, currentProject?.id)
        setPaperFiles(prev => prev.map(e => e.id === entry.id ? { ...e, status: 'indexing', result } : e))
        await indexPaper(result.id)
        setPaperFiles(prev => prev.map(e => e.id === entry.id ? { ...e, status: 'done' } : e))
        toast.success(`${file.name} indexed!`)
        if (analyzeAfterUpload) {
          clearStream(); clearAgents()
          send({ action: 'literature_review', payload: { topic: result.title || file.name, project_id: currentProject?.id, paper_ids: [result.id] } })
        }
      } catch (e) {
        setPaperFiles(prev => prev.map(x => x.id === entry.id ? { ...x, status: 'error' } : x))
        toast.error(`Upload failed: ${e.message}`)
      }
    }
  }, [currentProject, analyzeAfterUpload, send])

  const onDropData = useCallback(async (acceptedFiles) => {
    for (const file of acceptedFiles) {
      const entry = { file, status: 'uploading', id: Date.now() + Math.random() }
      setDataFiles(prev => [entry, ...prev])
      try {
        const result = await uploadExperimentalData(file, currentProject?.id, description)
        setDataFiles(prev => prev.map(e => e.id === entry.id ? { ...e, status: 'done', result } : e))
        toast.success('Data uploaded!')
        if (analyzeAfterUpload) {
          clearStream(); clearAgents()
          send({ action: 'analyze_data', payload: { data: result, context: `Project: ${currentProject?.name || 'Unknown'}, Description: ${description}` } })
        }
      } catch (e) {
        setDataFiles(prev => prev.map(x => x.id === entry.id ? { ...x, status: 'error' } : x))
        toast.error(`Upload failed: ${e.message}`)
      }
    }
  }, [currentProject, description, analyzeAfterUpload, send])

  return (
    <div className="page" style={{ maxWidth: 720, margin: '0 auto' }}>
      <div className="page-header">
        <h1 className="page-title">Upload <span>Data</span></h1>
        <p className="page-subtitle">Add research papers and experimental data to your knowledge base</p>
      </div>

      {currentProject && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 20, padding: '8px 12px', background: 'rgba(79,124,255,0.06)', border: '1px solid rgba(79,124,255,0.15)', borderRadius: 'var(--radius-sm)', fontSize: 12, color: 'var(--accent)' }}>
          <FolderOpen size={13} />
          Uploading to project: <strong>{currentProject.name}</strong>
        </div>
      )}

      <div className="card mb-4">
        <label className="checkbox-label">
          <input
            type="checkbox"
            checked={analyzeAfterUpload}
            onChange={e => setAnalyzeAfterUpload(e.target.checked)}
          />
          <div>
            <div style={{ fontWeight: 500, color: 'var(--text-primary)', fontSize: 13 }}>Auto-analyze after upload</div>
            <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 2 }}>Automatically run literature review or data analysis</div>
          </div>
        </label>
      </div>

      <div className="card mb-6">
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 16 }}>
          <FileText size={15} color="var(--accent)" />
          <span style={{ fontWeight: 600, fontSize: 13, color: 'var(--text-primary)' }}>Research Papers (PDF)</span>
        </div>
        <DropZone
          accept={{ 'application/pdf': ['.pdf'] }}
          label="Drop research papers here"
          hint="PDF files only"
          icon={FileText}
          onDrop={onDropPaper}
        />
        {paperFiles.length > 0 && (
          <div className="space-y-sm" style={{ marginTop: 12 }}>
            {paperFiles.map(e => (
              <FileItem key={e.id} file={e.file} status={e.status} id={e.id}
                onRemove={id => setPaperFiles(prev => prev.filter(x => x.id !== id))} />
            ))}
          </div>
        )}
      </div>

      <div className="card">
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 16 }}>
          <FlaskConical size={15} color="var(--green)" />
          <span style={{ fontWeight: 600, fontSize: 13, color: 'var(--text-primary)' }}>Experimental Data</span>
        </div>
        <div className="form-group">
          <label className="form-label">Describe your data (optional)</label>
          <input
            className="input"
            placeholder="e.g. X-ray diffraction patterns for TiO2 nanoparticles at 300K"
            value={description}
            onChange={e => setDescription(e.target.value)}
          />
        </div>
        <DropZone
          accept={{
            'text/csv': ['.csv'],
            'application/json': ['.json'],
            'image/*': ['.png', '.jpg', '.jpeg', '.tiff'],
            'text/plain': ['.txt'],
            'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': ['.xlsx'],
          }}
          label="Drop experimental data here"
          hint="CSV, JSON, Excel, Images, TXT"
          icon={FlaskConical}
          onDrop={onDropData}
        />
        {dataFiles.length > 0 && (
          <div className="space-y-sm" style={{ marginTop: 12 }}>
            {dataFiles.map(e => (
              <FileItem key={e.id} file={e.file} status={e.status} id={e.id}
                onRemove={id => setDataFiles(prev => prev.filter(x => x.id !== id))} />
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
