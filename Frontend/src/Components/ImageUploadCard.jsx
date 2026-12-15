import { useRef, useState } from 'react'
import { API_STATUS } from '../services/analysisService'
import {
  MAX_FILE_SIZE_BYTES,
  formatFileSize,
  getFileFormatLabel,
} from '../utils/imageValidation'
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  InfoCircleIcon,
  ShieldInfoIcon,
  SlidersIcon,
  UploadIcon,
} from './Icons'

const VIEWER_FILTERS = [
  { id: 'standard', label: 'Standard', cssFilter: 'none' },
  { id: 'contrast', label: 'Contrast+', cssFilter: 'contrast(1.38) brightness(1.04)' },
  { id: 'inverted', label: 'Invert', cssFilter: 'invert(1) contrast(1.12)' },
]

const ZOOM_LEVELS = [1, 1.5, 2]

const SEX_OPTIONS = [
  { value: 'Unknown', label: 'Not provided' },
  { value: 'Female', label: 'Female' },
  { value: 'Male', label: 'Male' },
]

const VIEW_OPTIONS = [
  { value: 'Unknown', label: 'Not provided' },
  { value: 'Frontal', label: 'Frontal' },
  { value: 'Lateral', label: 'Lateral' },
]

const PROJECTION_OPTIONS = [
  { value: 'Unknown', label: 'Not provided' },
  { value: 'AP', label: 'AP' },
  { value: 'PA', label: 'PA' },
]

function SegmentedGroup({ id, label, options, value, disabled, onChange }) {
  return (
    <div className="flex flex-col gap-1.5">
      <span id={id} className="text-xs font-semibold text-ink">
        {label}
      </span>
      <div
        role="group"
        aria-labelledby={id}
        className="grid grid-cols-3 gap-1 p-1 rounded-xl bg-recessed/70 border border-line"
      >
        {options.map((opt) => {
          const active = value === opt.value
          return (
            <button
              key={opt.value}
              type="button"
              disabled={disabled}
              aria-pressed={active}
              onClick={() => onChange(opt.value)}
              className={`px-2 py-1.5 rounded-lg text-xs font-semibold transition-all truncate ${
                active
                  ? 'bg-cobalt text-white shadow-xs'
                  : 'text-ink-soft hover:text-ink hover:bg-white/80'
              } disabled:opacity-50`}
            >
              {opt.label}
            </button>
          )
        })}
      </div>
    </div>
  )
}

export default function ImageUploadCard({
  selectedImage,
  validationError,
  metadata,
  metadataError,
  apiStatus,
  isAnalyzing,
  onSelectFile,
  onRemoveImage,
  onClearError,
  onMetadataChange,
  onResetMetadata,
  onAnalyze,
}) {
  const fileInputRef = useRef(null)
  const dragDepthRef = useRef(0)
  const [isDragging, setIsDragging] = useState(false)
  const [viewerMode, setViewerMode] = useState('standard')
  const [zoomLevel, setZoomLevel] = useState(1)

  const isBackendConnected = apiStatus === API_STATUS.CONNECTED
  const canAnalyze =
    Boolean(selectedImage) && !metadataError && isBackendConnected && !isAnalyzing

  const activeFieldCount = [
    metadata.age !== '',
    metadata.sex !== 'Unknown',
    metadata.viewPosition !== 'Unknown',
    metadata.viewPosition !== 'Lateral' && metadata.projection !== 'Unknown',
  ].filter(Boolean).length

  const openFilePicker = () => {
    if (isAnalyzing) return
    fileInputRef.current?.click()
  }

  const handleInputChange = (event) => {
    const file = event.target.files?.[0]
    if (file) {
      setZoomLevel(1)
      onSelectFile(file)
    }
    event.target.value = ''
  }

  const handleDragEnter = (event) => {
    event.preventDefault()
    event.stopPropagation()
    if (isAnalyzing) return
    dragDepthRef.current += 1
    setIsDragging(true)
  }

  const handleDragOver = (event) => {
    event.preventDefault()
    event.stopPropagation()
    if (!isAnalyzing && event.dataTransfer) {
      event.dataTransfer.dropEffect = 'copy'
    }
  }

  const handleDragLeave = (event) => {
    event.preventDefault()
    event.stopPropagation()
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1)
    if (dragDepthRef.current === 0) {
      setIsDragging(false)
    }
  }

  const handleDrop = (event) => {
    event.preventDefault()
    event.stopPropagation()
    dragDepthRef.current = 0
    setIsDragging(false)
    if (isAnalyzing) return

    const files = event.dataTransfer?.files
    if (files && files.length > 0) {
      setZoomLevel(1)
      onSelectFile(files[0])
    }
  }

  let analyzeHelperText = ''
  if (isAnalyzing) {
    analyzeHelperText =
      'Multimodal inference in progress. Duplicate submissions are locked until complete.'
  } else if (!selectedImage) {
    analyzeHelperText =
      'Upload a valid PNG or JPG radiograph image to enable analysis.'
  } else if (metadataError) {
    analyzeHelperText = metadataError
  } else if (apiStatus === API_STATUS.MODEL_NOT_LOADED) {
    analyzeHelperText =
      'Backend API is reachable, but no trained checkpoint is loaded yet.'
  } else if (!isBackendConnected) {
    analyzeHelperText =
      'Analysis requires a connected backend API (check status in header).'
  } else {
    analyzeHelperText =
      'Submits radiograph + anonymous study metadata to compute 14 model scores and Grad-CAM.'
  }

  const activeFilter =
    VIEWER_FILTERS.find((f) => f.id === viewerMode) || VIEWER_FILTERS[0]
  const isLateralView = metadata.viewPosition === 'Lateral'

  return (
    <div className="flex flex-col gap-5">
      {/* Modality 1: Radiograph Lightbox Card */}
      <section
        className="bg-panel border border-line rounded-2xl shadow-sm overflow-hidden flex flex-col"
        aria-labelledby="upload-card-title"
      >
        <div className="px-5 py-3.5 border-b border-line flex flex-wrap items-center justify-between gap-2 bg-slate-50/80">
          <div className="flex items-center gap-2.5">
            <span className="h-6 w-6 rounded-md bg-cobalt text-white font-mono text-xs font-bold inline-flex items-center justify-center shadow-xs">
              01
            </span>
            <div>
              <h2 id="upload-card-title" className="text-sm font-semibold text-ink">
                Radiograph Lightbox
              </h2>
              <p className="text-xs text-ink-soft">
                Modality 1 · De-identified PNG or JPG input
              </p>
            </div>
          </div>

          <span className="px-2.5 py-1 rounded-md text-[11px] font-mono font-semibold bg-white border border-line text-ink-soft">
            PNG / JPG ≤ 10 MB
          </span>
        </div>

        <div className="p-5 flex flex-col gap-4">
          <input
            ref={fileInputRef}
            id="radiograph-file-input"
            type="file"
            accept="image/png,image/jpeg,.png,.jpg,.jpeg"
            className="sr-only"
            onChange={handleInputChange}
            disabled={isAnalyzing}
          />

          {validationError && (
            <div
              className="rounded-xl border border-crimson-border bg-crimson-soft text-crimson p-3.5 flex items-start gap-3 text-xs sm:text-sm"
              role="alert"
            >
              <AlertTriangleIcon size={18} className="shrink-0 mt-0.5" />
              <div className="flex-1 flex flex-col gap-1.5">
                <p className="font-semibold">{validationError.title}</p>
                <p className="leading-relaxed">{validationError.message}</p>
                <div className="flex flex-wrap gap-2 pt-1">
                  <button
                    type="button"
                    className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-white border border-crimson-border text-crimson hover:bg-red-100/60 transition-colors"
                    onClick={openFilePicker}
                    disabled={isAnalyzing}
                  >
                    Choose another file
                  </button>
                  <button
                    type="button"
                    className="px-2.5 py-1.5 rounded-lg text-xs font-medium text-crimson hover:bg-white/80 transition-colors"
                    onClick={onClearError}
                  >
                    Dismiss
                  </button>
                </div>
              </div>
            </div>
          )}

          {!selectedImage ? (
            <div
              className={`relative border-2 border-dashed rounded-xl px-5 py-10 text-center flex flex-col items-center gap-3.5 transition-all ${
                isDragging
                  ? 'border-cobalt bg-cobalt-soft ring-4 ring-cobalt/15'
                  : validationError
                    ? 'border-crimson-border bg-crimson-soft/40'
                    : 'border-line bg-workspace/70 hover:border-cobalt/60 hover:bg-cobalt-soft/30'
              }`}
              onDragEnter={handleDragEnter}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
            >
              <div className="relative">
                <span
                  className="absolute -inset-2 rounded-full bg-cobalt/10"
                  aria-hidden="true"
                />
                <div
                  className={`relative h-12 w-12 rounded-2xl border flex items-center justify-center transition-colors ${
                    isDragging
                      ? 'bg-cobalt border-cobalt text-white'
                      : 'bg-white border-line text-cobalt shadow-xs'
                  }`}
                >
                  <UploadIcon size={21} />
                </div>
              </div>

              <div className="flex flex-col gap-1 max-w-xs">
                <p className="text-sm font-semibold text-ink">
                  {isDragging
                    ? 'Drop PNG or JPG radiograph here'
                    : 'Drag and drop chest radiograph'}
                </p>
                <p className="text-xs text-ink-soft">
                  Or open the keyboard-accessible device file picker.
                </p>
              </div>

              <button
                type="button"
                className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-xl text-sm font-semibold bg-cobalt text-white hover:bg-cobalt-hover shadow-xs transition-colors"
                onClick={openFilePicker}
                disabled={isAnalyzing}
              >
                Select image file
              </button>

              <div className="flex flex-wrap items-center justify-center gap-1.5 pt-1 text-[11px] font-mono text-ink-soft">
                <span className="px-2 py-0.5 rounded bg-white border border-line">
                  PNG / JPEG
                </span>
                <span className="px-2 py-0.5 rounded bg-white border border-line">
                  Max {formatFileSize(MAX_FILE_SIZE_BYTES)}
                </span>
                <span className="px-2 py-0.5 rounded bg-white border border-line">
                  224×224 RGB pipeline
                </span>
              </div>
            </div>
          ) : (
            <div
              className={`rounded-xl border overflow-hidden transition-all ${
                isDragging ? 'border-cobalt ring-4 ring-cobalt/20' : 'border-line'
              }`}
              onDragEnter={handleDragEnter}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
            >
              {/* Lightbox Filter & Zoom Toolbar */}
              <div className="px-3 py-2 bg-command text-slate-200 border-b border-command-border flex flex-wrap items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-[11px] font-mono uppercase tracking-wider text-slate-300">
                  <SlidersIcon size={13} />
                  Viewer
                </span>

                <div className="flex flex-wrap items-center gap-2">
                  <div
                    className="flex items-center gap-0.5 bg-slate-900/80 p-0.5 rounded-md border border-slate-700/80"
                    role="group"
                    aria-label="Lightbox display filter"
                  >
                    {VIEWER_FILTERS.map((flt) => {
                      const active = viewerMode === flt.id
                      return (
                        <button
                          key={flt.id}
                          type="button"
                          aria-pressed={active}
                          onClick={() => setViewerMode(flt.id)}
                          className={`px-2 py-0.5 rounded text-[11px] font-semibold transition-colors ${
                            active
                              ? 'bg-cobalt text-white'
                              : 'text-slate-300 hover:bg-slate-800 hover:text-white'
                          }`}
                        >
                          {flt.label}
                        </button>
                      )
                    })}
                  </div>

                  <div
                    className="flex items-center gap-0.5 bg-slate-900/80 p-0.5 rounded-md border border-slate-700/80"
                    role="group"
                    aria-label="Lightbox zoom level"
                  >
                    {ZOOM_LEVELS.map((z) => {
                      const active = zoomLevel === z
                      return (
                        <button
                          key={z}
                          type="button"
                          aria-pressed={active}
                          onClick={() => setZoomLevel(z)}
                          className={`px-1.5 py-0.5 rounded font-mono text-[11px] font-semibold transition-colors ${
                            active
                              ? 'bg-sky-500/30 text-sky-200 border border-sky-400/40'
                              : 'text-slate-300 hover:bg-slate-800 hover:text-white'
                          }`}
                        >
                          {z}×
                        </button>
                      )
                    })}
                  </div>
                </div>
              </div>

              <div className="relative bg-lightbox flex items-center justify-center min-h-[250px] max-h-[360px] p-4 overflow-auto">
                {/* Subtle PACS viewfinder ticks */}
                <span
                  className="pointer-events-none absolute top-2.5 left-2.5 h-3 w-3 border-t border-l border-sky-400/40"
                  aria-hidden="true"
                />
                <span
                  className="pointer-events-none absolute top-2.5 right-2.5 h-3 w-3 border-t border-r border-sky-400/40"
                  aria-hidden="true"
                />
                <span
                  className="pointer-events-none absolute bottom-2.5 left-2.5 h-3 w-3 border-b border-l border-sky-400/40"
                  aria-hidden="true"
                />
                <span
                  className="pointer-events-none absolute bottom-2.5 right-2.5 h-3 w-3 border-b border-r border-sky-400/40"
                  aria-hidden="true"
                />

                <img
                  src={selectedImage.previewUrl}
                  alt={`Selected radiograph preview: ${selectedImage.file.name}`}
                  style={{
                    filter: activeFilter.cssFilter,
                    transform: `scale(${zoomLevel})`,
                    transformOrigin: 'center center',
                  }}
                  className="max-w-full max-h-[324px] w-auto h-auto object-contain rounded-sm transition-transform duration-200"
                />
                {isDragging && (
                  <div className="absolute inset-0 bg-cobalt/80 flex items-center justify-center p-4">
                    <p className="px-4 py-2 rounded-lg bg-white text-ink text-sm font-semibold shadow-md">
                      Drop PNG or JPG to replace preview
                    </p>
                  </div>
                )}
              </div>

              <div className="p-3.5 bg-white border-t border-line flex flex-col gap-3">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <CheckCircleIcon size={15} className="shrink-0 text-mint" />
                    <span
                      className="text-xs sm:text-sm font-semibold text-ink truncate"
                      title={selectedImage.file.name}
                    >
                      {selectedImage.file.name}
                    </span>
                  </div>
                  <span className="shrink-0 px-2 py-0.5 rounded text-[11px] font-semibold bg-mint-soft border border-mint-border text-mint">
                    Validated locally
                  </span>
                </div>

                <div className="grid grid-cols-3 gap-2 text-xs">
                  <div className="rounded-lg bg-workspace px-2.5 py-1.5 border border-line/70">
                    <span className="block text-[10px] uppercase tracking-wider text-ink-soft">
                      Format
                    </span>
                    <span className="font-mono font-semibold text-ink">
                      {getFileFormatLabel(selectedImage.file)}
                    </span>
                  </div>
                  <div className="rounded-lg bg-workspace px-2.5 py-1.5 border border-line/70">
                    <span className="block text-[10px] uppercase tracking-wider text-ink-soft">
                      Size
                    </span>
                    <span className="font-mono font-semibold text-ink">
                      {formatFileSize(selectedImage.file.size)}
                    </span>
                  </div>
                  <div className="rounded-lg bg-workspace px-2.5 py-1.5 border border-line/70">
                    <span className="block text-[10px] uppercase tracking-wider text-ink-soft">
                      Pixels
                    </span>
                    <span className="font-mono font-semibold text-ink">
                      {selectedImage.dimensions
                        ? `${selectedImage.dimensions.width}×${selectedImage.dimensions.height}`
                        : '—'}
                    </span>
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    className="flex-1 px-3 py-2 rounded-lg text-xs font-semibold bg-workspace border border-line text-ink hover:bg-recessed disabled:opacity-50 transition-colors"
                    onClick={openFilePicker}
                    disabled={isAnalyzing}
                  >
                    Replace
                  </button>
                  <button
                    type="button"
                    className="flex-1 px-3 py-2 rounded-lg text-xs font-semibold bg-white border border-line text-ink-soft hover:bg-crimson-soft hover:text-crimson hover:border-crimson-border disabled:opacity-50 transition-colors"
                    onClick={() => {
                      setZoomLevel(1)
                      onRemoveImage()
                    }}
                    disabled={isAnalyzing}
                  >
                    Remove
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Modality 2: Segmented Clinical Metadata Card + Submit CTA */}
      <section
        className="bg-panel border border-line rounded-2xl shadow-sm overflow-hidden flex flex-col"
        aria-labelledby="metadata-card-title"
      >
        <div className="px-5 py-3.5 border-b border-line flex flex-wrap items-center justify-between gap-2 bg-slate-50/80">
          <div className="flex items-center gap-2.5">
            <span className="h-6 w-6 rounded-md bg-mint text-white font-mono text-xs font-bold inline-flex items-center justify-center shadow-xs">
              02
            </span>
            <div>
              <h2 id="metadata-card-title" className="text-sm font-semibold text-ink">
                Study &amp; Demographic Metadata
              </h2>
              <p className="text-xs text-ink-soft">
                Modality 2 · Optional CheXpert tabular inputs
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span className="px-2 py-0.5 rounded text-[11px] font-mono font-medium bg-white border border-line text-ink-soft">
              {activeFieldCount}/4 set
            </span>
            {activeFieldCount > 0 && (
              <button
                type="button"
                disabled={isAnalyzing}
                onClick={onResetMetadata}
                className="px-2 py-0.5 rounded text-[11px] font-semibold text-cobalt hover:bg-cobalt-soft disabled:opacity-50 transition-colors"
              >
                Clear
              </button>
            )}
          </div>
        </div>

        <div className="p-5 flex flex-col gap-4">
          <div className="flex flex-col gap-1.5">
            <label htmlFor="meta-age" className="text-xs font-semibold text-ink">
              Age (years)
            </label>
            <input
              id="meta-age"
              type="number"
              min="0"
              max="120"
              step="1"
              inputMode="numeric"
              placeholder="Optional (0–120 years)"
              value={metadata.age}
              disabled={isAnalyzing}
              onChange={(e) => onMetadataChange('age', e.target.value)}
              className="w-full rounded-xl border border-line bg-workspace/60 px-3.5 py-2 text-sm text-ink placeholder:text-ink-soft/70 disabled:opacity-50"
            />
          </div>

          <SegmentedGroup
            id="meta-sex-label"
            label="Sex"
            options={SEX_OPTIONS}
            value={metadata.sex}
            disabled={isAnalyzing}
            onChange={(val) => onMetadataChange('sex', val)}
          />

          <SegmentedGroup
            id="meta-view-label"
            label="View position"
            options={VIEW_OPTIONS}
            value={metadata.viewPosition}
            disabled={isAnalyzing}
            onChange={(val) => onMetadataChange('viewPosition', val)}
          />

          <div className="flex flex-col gap-1">
            <SegmentedGroup
              id="meta-proj-label"
              label="Projection (AP / PA)"
              options={PROJECTION_OPTIONS}
              value={isLateralView ? 'Unknown' : metadata.projection}
              disabled={isAnalyzing || isLateralView}
              onChange={(val) => onMetadataChange('projection', val)}
            />
            {isLateralView && (
              <p className="text-[11px] text-ink-soft">
                Not applicable for Lateral views (automatically set to Unknown).
              </p>
            )}
          </div>

          {metadataError && (
            <p className="text-xs font-semibold text-crimson" role="alert">
              {metadataError}
            </p>
          )}

          <div className="rounded-xl bg-workspace border border-line px-3.5 py-2.5 flex items-start gap-2.5 text-xs text-ink-soft">
            <ShieldInfoIcon size={16} className="shrink-0 mt-0.5 text-cobalt" />
            <p>
              Do not upload images with visible patient names, IDs, or dates of birth.
            </p>
          </div>

          <div className="flex flex-col gap-2 pt-1">
            <button
              type="button"
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-3 rounded-xl text-sm font-semibold transition-colors bg-cobalt text-white hover:bg-cobalt-hover shadow-sm disabled:bg-recessed disabled:text-ink-soft disabled:border disabled:border-line disabled:shadow-none"
              disabled={!canAnalyze}
              aria-busy={isAnalyzing}
              onClick={onAnalyze}
            >
              {isAnalyzing && (
                <span
                  className="h-4 w-4 border-2 border-current border-r-transparent rounded-full animate-spin shrink-0"
                  aria-hidden="true"
                />
              )}
              {isAnalyzing ? 'Analyzing multimodal input…' : 'Analyze image & metadata'}
            </button>

            <p className="flex items-start gap-2 text-xs text-ink-soft leading-relaxed">
              <InfoCircleIcon size={15} className="shrink-0 mt-0.5" />
              <span>{analyzeHelperText}</span>
            </p>
          </div>
        </div>
      </section>
    </div>
  )
}
