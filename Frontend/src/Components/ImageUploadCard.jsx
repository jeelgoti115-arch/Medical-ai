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
  UploadIcon,
} from './Icons'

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
  onAnalyze,
}) {
  const fileInputRef = useRef(null)
  const dragDepthRef = useRef(0)
  const [isDragging, setIsDragging] = useState(false)

  const isBackendConnected = apiStatus === API_STATUS.CONNECTED
  const canAnalyze =
    Boolean(selectedImage) && !metadataError && isBackendConnected && !isAnalyzing

  const openFilePicker = () => {
    if (isAnalyzing) return
    fileInputRef.current?.click()
  }

  const handleInputChange = (event) => {
    const file = event.target.files?.[0]
    if (file) {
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
      onSelectFile(files[0])
    }
  }

  let analyzeHelperText = ''
  if (isAnalyzing) {
    analyzeHelperText =
      'Multimodal request in progress. Duplicate submissions are disabled until complete.'
  } else if (!selectedImage) {
    analyzeHelperText =
      'Select a valid PNG or JPG radiograph image to prepare multimodal analysis.'
  } else if (metadataError) {
    analyzeHelperText = metadataError
  } else if (apiStatus === API_STATUS.MODEL_NOT_LOADED) {
    analyzeHelperText =
      'Backend API is running, but no trained model checkpoint is loaded yet.'
  } else if (!isBackendConnected) {
    analyzeHelperText =
      'Analysis is disabled because the backend model API is not currently connected.'
  } else {
    analyzeHelperText =
      'Submits the selected radiograph and non-identifying study metadata to the multimodal backend.'
  }

  const dropzoneStateClasses = isDragging
    ? 'border-aubergine bg-aubergine-soft/80 ring-4 ring-aubergine/10'
    : !selectedImage && validationError
      ? 'border-rosewood-border bg-rosewood-soft/60'
      : 'border-hairline bg-limestone/60 hover:border-aubergine-border hover:bg-linen/50'

  const isLateralView = metadata.viewPosition === 'Lateral'

  return (
    <section
      className="bg-ivory border border-hairline rounded-2xl shadow-xs overflow-hidden flex flex-col"
      aria-labelledby="upload-card-title"
    >
      {/* Workbench Header */}
      <div className="px-5 sm:px-6 py-4 border-b border-hairline bg-white flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-col gap-0.5">
          <div className="flex items-center gap-2">
            <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-aubergine">
              Multimodal Input
            </span>
            <span className="text-hairline" aria-hidden="true">
              /
            </span>
            <h2 id="upload-card-title" className="text-base font-semibold text-ink">
              Radiograph &amp; Metadata Workbench
            </h2>
          </div>
          <p className="text-xs sm:text-sm text-ink-muted">
            Pair a chest radiograph image with optional non-identifying study metadata.
          </p>
        </div>

        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-mono font-medium bg-linen border border-hairline text-ink">
          PNG · JPG ≤ 10 MB
        </span>
      </div>

      <div className="p-5 sm:p-6 flex flex-col gap-5">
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
            className="rounded-xl border border-rosewood-border bg-rosewood-soft text-rosewood p-4 flex items-start gap-3 text-sm"
            role="alert"
          >
            <AlertTriangleIcon size={18} className="shrink-0 mt-0.5" />
            <div className="flex-1 flex flex-col gap-2">
              <p className="font-semibold">{validationError.title}</p>
              <p className="text-xs sm:text-sm leading-relaxed">
                {validationError.message}
              </p>
              <div className="flex flex-wrap gap-2 pt-1">
                <button
                  type="button"
                  className="inline-flex items-center justify-center px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-white border border-rosewood-border text-rosewood hover:bg-rosewood-soft transition-colors"
                  onClick={openFilePicker}
                  disabled={isAnalyzing}
                >
                  Choose another file
                </button>
                <button
                  type="button"
                  className="inline-flex items-center justify-center px-3 py-1.5 rounded-lg text-xs font-medium text-rosewood hover:bg-white/70 transition-colors"
                  onClick={onClearError}
                >
                  Dismiss
                </button>
              </div>
            </div>
          </div>
        )}

        {/* Modality 1: Image Input */}
        <div className="flex flex-col gap-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-mono font-semibold uppercase tracking-wider text-aubergine">
              Modality 1 · Radiograph Image
            </span>
            <span className="text-xs text-ink-muted">Required</span>
          </div>

          {!selectedImage ? (
            <div
              className={`relative border-2 border-dashed rounded-xl px-5 py-10 sm:py-12 text-center flex flex-col items-center gap-4 transition-colors ${dropzoneStateClasses}`}
              onDragEnter={handleDragEnter}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
            >
              <span
                className="pointer-events-none absolute top-3 left-3 h-3 w-3 border-t-2 border-l-2 border-aubergine/30 rounded-tl-xs"
                aria-hidden="true"
              />
              <span
                className="pointer-events-none absolute top-3 right-3 h-3 w-3 border-t-2 border-r-2 border-aubergine/30 rounded-tr-xs"
                aria-hidden="true"
              />
              <span
                className="pointer-events-none absolute bottom-3 left-3 h-3 w-3 border-b-2 border-l-2 border-aubergine/30 rounded-bl-xs"
                aria-hidden="true"
              />
              <span
                className="pointer-events-none absolute bottom-3 right-3 h-3 w-3 border-b-2 border-r-2 border-aubergine/30 rounded-br-xs"
                aria-hidden="true"
              />

              <div
                className={`h-12 w-12 rounded-2xl border flex items-center justify-center transition-colors ${
                  isDragging
                    ? 'bg-aubergine border-aubergine text-white'
                    : 'bg-white border-hairline text-aubergine shadow-xs'
                }`}
              >
                <UploadIcon size={21} />
              </div>

              <div className="flex flex-col gap-1 max-w-sm">
                <p className="text-sm sm:text-base font-semibold text-ink">
                  {isDragging
                    ? 'Drop PNG or JPG image to preview'
                    : 'Drag and drop a radiograph image here'}
                </p>
                <p className="text-sm text-ink-muted">
                  Or use the keyboard-accessible picker below to select a file.
                </p>
              </div>

              <button
                type="button"
                className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-xl text-sm font-semibold bg-aubergine text-white hover:bg-aubergine-hover shadow-xs transition-colors"
                onClick={openFilePicker}
                disabled={isAnalyzing}
              >
                Select image file
              </button>

              <div className="flex flex-wrap items-center justify-center gap-2 pt-0.5 text-xs text-ink-muted">
                <span className="px-2 py-0.5 rounded bg-white border border-hairline font-mono text-[11px] font-medium text-ink">
                  .PNG
                </span>
                <span className="px-2 py-0.5 rounded bg-white border border-hairline font-mono text-[11px] font-medium text-ink">
                  .JPG / .JPEG
                </span>
                <span>Max {formatFileSize(MAX_FILE_SIZE_BYTES)}</span>
              </div>
            </div>
          ) : (
            <div
              className={`rounded-xl border overflow-hidden transition-colors ${
                isDragging
                  ? 'border-aubergine ring-4 ring-aubergine/15'
                  : 'border-hairline'
              }`}
              onDragEnter={handleDragEnter}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
            >
              <div className="relative bg-darkroom flex items-center justify-center min-h-[240px] max-h-[360px] p-4">
                <img
                  src={selectedImage.previewUrl}
                  alt={`Selected radiograph preview: ${selectedImage.file.name}`}
                  className="max-w-full max-h-[330px] w-auto h-auto object-contain rounded-sm"
                />
                {isDragging && (
                  <div className="absolute inset-0 bg-aubergine/80 flex items-center justify-center p-4">
                    <p className="px-4 py-2 rounded-lg bg-white text-ink text-sm font-semibold shadow-md">
                      Drop PNG or JPG to replace preview
                    </p>
                  </div>
                )}
              </div>

              <div className="px-4 py-3.5 bg-white border-t border-hairline flex flex-col gap-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <CheckCircleIcon size={16} className="shrink-0 text-celadon" />
                    <span
                      className="text-sm font-semibold text-ink truncate"
                      title={selectedImage.file.name}
                    >
                      {selectedImage.file.name}
                    </span>
                  </div>
                  <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-semibold bg-celadon-soft border border-celadon-border text-celadon">
                    Validated locally
                  </span>
                </div>

                <div className="grid grid-cols-3 gap-2 text-xs">
                  <div className="rounded-lg bg-limestone/80 border border-hairline/70 px-2.5 py-1.5">
                    <span className="block text-[10px] uppercase tracking-wider text-ink-muted">
                      Format
                    </span>
                    <span className="font-mono font-semibold text-ink">
                      {getFileFormatLabel(selectedImage.file)}
                    </span>
                  </div>
                  <div className="rounded-lg bg-limestone/80 border border-hairline/70 px-2.5 py-1.5">
                    <span className="block text-[10px] uppercase tracking-wider text-ink-muted">
                      Size
                    </span>
                    <span className="font-mono font-semibold text-ink">
                      {formatFileSize(selectedImage.file.size)}
                    </span>
                  </div>
                  <div className="rounded-lg bg-limestone/80 border border-hairline/70 px-2.5 py-1.5">
                    <span className="block text-[10px] uppercase tracking-wider text-ink-muted">
                      Dimensions
                    </span>
                    <span className="font-mono font-semibold text-ink">
                      {selectedImage.dimensions
                        ? `${selectedImage.dimensions.width}×${selectedImage.dimensions.height}`
                        : '—'}
                    </span>
                  </div>
                </div>

                <div className="flex items-center gap-2 pt-0.5">
                  <button
                    type="button"
                    className="flex-1 inline-flex items-center justify-center px-3.5 py-2 rounded-lg text-xs font-semibold bg-linen/70 border border-hairline text-ink hover:bg-linen disabled:opacity-50 transition-colors"
                    onClick={openFilePicker}
                    disabled={isAnalyzing}
                  >
                    Replace image
                  </button>
                  <button
                    type="button"
                    className="flex-1 inline-flex items-center justify-center px-3.5 py-2 rounded-lg text-xs font-semibold bg-white border border-hairline text-ink-muted hover:bg-rosewood-soft hover:text-rosewood hover:border-rosewood-border disabled:opacity-50 transition-colors"
                    onClick={onRemoveImage}
                    disabled={isAnalyzing}
                  >
                    Remove
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Modality 2: Non-identifying Tabular Clinical Metadata */}
        <div className="rounded-xl bg-white border border-hairline p-4 flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-mono font-semibold uppercase tracking-wider text-aubergine">
              Modality 2 · Non-identifying study metadata
            </span>
            <span className="text-[11px] font-medium px-2 py-0.5 rounded bg-limestone border border-hairline text-ink-muted">
              Optional · CheXpert schema
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div className="flex flex-col gap-1">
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
                placeholder="Not provided (0–120)"
                value={metadata.age}
                disabled={isAnalyzing}
                onChange={(e) => onMetadataChange('age', e.target.value)}
                className="w-full rounded-lg border border-hairline bg-limestone/40 px-3 py-2 text-sm text-ink placeholder:text-ink-muted/70 disabled:opacity-50"
              />
            </div>

            <div className="flex flex-col gap-1">
              <label htmlFor="meta-sex" className="text-xs font-semibold text-ink">
                Sex
              </label>
              <select
                id="meta-sex"
                value={metadata.sex}
                disabled={isAnalyzing}
                onChange={(e) => onMetadataChange('sex', e.target.value)}
                className="w-full rounded-lg border border-hairline bg-limestone/40 px-3 py-2 text-sm text-ink disabled:opacity-50"
              >
                <option value="Unknown">Not provided</option>
                <option value="Female">Female</option>
                <option value="Male">Male</option>
              </select>
            </div>

            <div className="flex flex-col gap-1">
              <label htmlFor="meta-view" className="text-xs font-semibold text-ink">
                View position
              </label>
              <select
                id="meta-view"
                value={metadata.viewPosition}
                disabled={isAnalyzing}
                onChange={(e) => onMetadataChange('viewPosition', e.target.value)}
                className="w-full rounded-lg border border-hairline bg-limestone/40 px-3 py-2 text-sm text-ink disabled:opacity-50"
              >
                <option value="Unknown">Not provided</option>
                <option value="Frontal">Frontal</option>
                <option value="Lateral">Lateral</option>
              </select>
            </div>

            <div className="flex flex-col gap-1">
              <label htmlFor="meta-projection" className="text-xs font-semibold text-ink">
                Projection (AP / PA)
              </label>
              <select
                id="meta-projection"
                value={isLateralView ? 'Unknown' : metadata.projection}
                disabled={isAnalyzing || isLateralView}
                onChange={(e) => onMetadataChange('projection', e.target.value)}
                className="w-full rounded-lg border border-hairline bg-limestone/40 px-3 py-2 text-sm text-ink disabled:opacity-50"
              >
                <option value="Unknown">
                  {isLateralView ? 'Not applicable (Lateral)' : 'Not provided'}
                </option>
                <option value="AP">AP (Anteroposterior)</option>
                <option value="PA">PA (Posteroanterior)</option>
              </select>
            </div>
          </div>

          {metadataError && (
            <p className="text-xs font-medium text-rosewood" role="alert">
              {metadataError}
            </p>
          )}
        </div>

        {/* Privacy Notice */}
        <div className="rounded-xl bg-linen/60 border border-hairline px-3.5 py-3 flex items-start gap-2.5 text-xs text-ink-muted leading-relaxed">
          <ShieldInfoIcon size={17} className="shrink-0 mt-0.5 text-aubergine" />
          <p>
            Do not upload images with visible patient names, IDs, dates of birth, or
            other identifying information. Only anonymous age, sex, and radiograph view
            fields are accepted.
          </p>
        </div>

        {/* Analyze Action Dock */}
        <div className="flex flex-col gap-2 pt-0.5">
          <button
            type="button"
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-3 rounded-xl text-sm font-semibold transition-colors bg-aubergine text-white hover:bg-aubergine-hover disabled:bg-linen disabled:text-ink-muted disabled:border disabled:border-hairline"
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

          <p className="flex items-start gap-2 text-xs text-ink-muted leading-relaxed">
            <InfoCircleIcon size={15} className="shrink-0 mt-0.5" />
            <span>{analyzeHelperText}</span>
          </p>
        </div>
      </div>
    </section>
  )
}
