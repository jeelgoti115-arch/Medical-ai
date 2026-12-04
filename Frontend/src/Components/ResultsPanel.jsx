import { API_STATUS, SAMPLE_PREVIEW_DATA } from '../services/analysisService'
import {
  AlertTriangleIcon,
  ChartBarIcon,
  CheckCircleIcon,
  InfoCircleIcon,
  RefreshIcon,
} from './Icons'

function summarizeMetadata(metadata) {
  const parts = []
  if (metadata.age !== '' && metadata.age !== null && metadata.age !== undefined) {
    parts.push(`Age ${metadata.age}`)
  }
  if (metadata.sex && metadata.sex !== 'Unknown') parts.push(metadata.sex)
  if (metadata.viewPosition && metadata.viewPosition !== 'Unknown') {
    parts.push(metadata.viewPosition)
  }
  if (
    metadata.viewPosition !== 'Lateral' &&
    metadata.projection &&
    metadata.projection !== 'Unknown'
  ) {
    parts.push(metadata.projection)
  }
  return parts.length > 0 ? parts.join(' · ') : 'Optional defaults'
}

export default function ResultsPanel({
  selectedImage,
  metadata,
  apiStatus,
  apiDetail,
  apiConfigured,
  trainingSummary,
  isAnalyzing,
  analysisError,
  analysisResult,
  samplePreviewActive,
  onToggleSamplePreview,
  onRetryAnalysis,
  onRetryHealth,
}) {
  const showSample = samplePreviewActive && !analysisResult && !isAnalyzing
  const displayedScores = analysisResult
    ? analysisResult.scores
    : showSample
      ? SAMPLE_PREVIEW_DATA.scores
      : null

  const isConnected = apiStatus === API_STATUS.CONNECTED
  const metadataSummary = summarizeMetadata(metadata)

  return (
    <section
      className="bg-ivory border border-hairline rounded-2xl shadow-xs overflow-hidden flex flex-col"
      aria-labelledby="results-card-title"
      aria-busy={isAnalyzing}
    >
      {/* Header Band */}
      <div className="px-5 sm:px-6 py-4 border-b border-hairline bg-white flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-col gap-0.5">
          <div className="flex items-center gap-2">
            <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-aubergine">
              Output
            </span>
            <span className="text-hairline" aria-hidden="true">
              /
            </span>
            <h2
              id="results-card-title"
              className="text-base font-semibold text-ink inline-flex items-center gap-2"
            >
              <ChartBarIcon size={17} className="text-aubergine" />
              Model scores
            </h2>
          </div>
          <p className="text-xs sm:text-sm text-ink-muted">
            {analysisResult
              ? 'Raw multimodal model scores (image + metadata) from the backend.'
              : showSample
                ? 'Static UI preview showing how model scores will be formatted.'
                : 'Uncalibrated model scores appear here after backend analysis.'}
          </p>
        </div>

        {!analysisResult && !isAnalyzing && (
          <button
            type="button"
            className={`inline-flex items-center px-3 py-1.5 rounded-lg text-xs font-semibold border transition-colors ${
              samplePreviewActive
                ? 'bg-ochre-soft border-ochre-border text-ochre hover:bg-ochre-border/30'
                : 'bg-limestone border-hairline text-ink hover:bg-linen'
            }`}
            onClick={onToggleSamplePreview}
            aria-pressed={samplePreviewActive}
          >
            {samplePreviewActive ? 'Exit sample preview' : 'Preview sample interface'}
          </button>
        )}
      </div>

      <div className="p-5 sm:p-6 flex flex-col gap-4">
        {isAnalyzing && (
          <div
            className="rounded-xl border border-aubergine-border bg-aubergine-soft p-5 flex flex-col gap-2"
            role="status"
            aria-live="polite"
          >
            <div className="flex items-center gap-2.5 text-sm font-semibold text-aubergine">
              <span
                className="h-4 w-4 border-2 border-aubergine border-r-transparent rounded-full animate-spin shrink-0"
                aria-hidden="true"
              />
              <span>Running multimodal inference…</span>
            </div>
            <p className="text-sm text-ink-muted">
              Sending radiograph image and study metadata to the connected backend and
              awaiting model scores.
            </p>
          </div>
        )}

        {!isAnalyzing && analysisError && (
          <div
            className="rounded-xl border border-rosewood-border bg-rosewood-soft text-rosewood p-4 flex items-start gap-3 text-sm"
            role="alert"
          >
            <AlertTriangleIcon size={18} className="shrink-0 mt-0.5" />
            <div className="flex-1 flex flex-col gap-2">
              <p className="font-semibold">Analysis request failed</p>
              <p className="text-xs sm:text-sm leading-relaxed">{analysisError}</p>
              <div className="flex flex-wrap gap-2 pt-1">
                {selectedImage && isConnected && (
                  <button
                    type="button"
                    className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-white border border-rosewood-border text-rosewood hover:bg-rosewood-soft transition-colors"
                    onClick={onRetryAnalysis}
                  >
                    <RefreshIcon size={14} />
                    Retry analysis
                  </button>
                )}
                {apiConfigured && !isConnected && (
                  <button
                    type="button"
                    className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-white border border-rosewood-border text-rosewood hover:bg-rosewood-soft transition-colors"
                    onClick={onRetryHealth}
                  >
                    <RefreshIcon size={14} />
                    Retry API check
                  </button>
                )}
              </div>
            </div>
          </div>
        )}

        {!isAnalyzing && showSample && (
          <div
            className="rounded-xl bg-ochre-soft border border-ochre-border text-ochre px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs"
            role="note"
          >
            <span className="inline-flex items-center gap-1.5 font-semibold">
              <InfoCircleIcon size={15} className="shrink-0" />
              Illustrative sample — not model output
            </span>
            <span>Static layout preview only; no model ran on your image.</span>
          </div>
        )}

        {!isAnalyzing &&
          analysisResult &&
          trainingSummary &&
          trainingSummary.isFullDatasetRun === false && (
            <div
              className="rounded-xl bg-ochre-soft border border-ochre-border text-ochre px-4 py-2.5 text-xs leading-relaxed"
              role="note"
            >
              <strong>Subset research checkpoint:</strong> Loaded weights were trained on{' '}
              {trainingSummary.trainSamples} CheXpert sample rows (not the full dataset).
              Scores are uncalibrated research outputs only.
            </div>
          )}

        {!isAnalyzing && displayedScores && (
          <>
            {analysisResult && (
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-ink-muted">
                <span>
                  Modalities:{' '}
                  <strong className="text-ink">Image + Study metadata</strong>
                </span>
                {analysisResult.modelId && (
                  <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-linen border border-hairline text-ink">
                    {analysisResult.modelId}
                  </span>
                )}
              </div>
            )}

            <ul className="flex flex-col gap-2.5" aria-label="Model scores by finding">
              {displayedScores.map((item) => {
                const clamped = Math.min(1, Math.max(0, item.score))
                const widthPercent = `${Math.round(clamped * 100)}%`
                return (
                  <li
                    key={item.label}
                    className="rounded-xl border border-hairline bg-white px-4 py-3 flex flex-col gap-2"
                  >
                    <div className="flex items-baseline justify-between gap-3">
                      <span className="text-sm font-semibold text-ink">
                        {item.label}
                      </span>
                      <span className="font-mono tabular-nums text-xs font-semibold px-2 py-0.5 rounded bg-limestone border border-hairline text-ink">
                        {clamped.toFixed(2)} / 1.00
                      </span>
                    </div>
                    <div
                      className="w-full h-2 bg-linen rounded-full overflow-hidden"
                      role="meter"
                      aria-label={`${item.label} model score`}
                      aria-valuemin={0}
                      aria-valuemax={1}
                      aria-valuenow={Number(clamped.toFixed(2))}
                      aria-valuetext={`${clamped.toFixed(2)} out of 1.00`}
                    >
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${
                          showSample ? 'bg-ink-muted' : 'bg-aubergine'
                        }`}
                        style={{ width: widthPercent }}
                      />
                    </div>
                  </li>
                )
              })}
            </ul>

            <div className="rounded-xl bg-linen/70 border border-hairline px-3.5 py-3 text-xs text-ink-muted leading-relaxed">
              <strong className="text-ink">Interpretation boundary:</strong>{' '}
              {showSample
                ? 'Values shown above are illustrative sample scores for UI review only.'
                : 'Values shown above are uncalibrated model scores (0.00–1.00 scale), not disease probabilities, diagnoses, clinical risk tiers, or treatment guidance.'}
            </div>
          </>
        )}

        {!isAnalyzing && !displayedScores && !analysisError && (
          <div className="flex flex-col gap-4">
            <div className="rounded-xl border border-dashed border-hairline bg-white/80 p-4 flex flex-col gap-2">
              <div className="flex items-center gap-2 text-sm font-semibold text-ink">
                <InfoCircleIcon size={17} className="text-aubergine shrink-0" />
                <span>
                  {selectedImage && isConnected
                    ? 'Ready for multimodal analysis'
                    : selectedImage
                      ? 'Inputs prepared — waiting for backend model'
                      : 'No model scores available yet'}
                </span>
              </div>
              <p className="text-xs sm:text-sm text-ink-muted leading-relaxed">
                {selectedImage && isConnected
                  ? 'Both the radiograph image and study metadata are ready. Click "Analyze image & metadata" to compute raw model scores.'
                  : selectedImage
                    ? 'Your radiograph passed local checks. Connect a running backend with a trained checkpoint to compute multimodal scores.'
                    : 'Select a PNG or JPG image and optional study metadata on the left. Connected inference outputs 14 uncalibrated CheXpert model scores.'}
              </p>
            </div>

            <div className="rounded-xl border border-hairline bg-white overflow-hidden">
              <div className="px-3.5 py-2 border-b border-hairline bg-limestone/70 text-[11px] font-mono font-semibold uppercase tracking-wider text-ink-muted">
                Multimodal pipeline readiness
              </div>
              <ul className="divide-y divide-hairline/70 text-xs">
                <li className="px-3.5 py-2.5 flex items-center justify-between gap-2">
                  <span className="font-medium text-ink">1. Radiograph image</span>
                  {selectedImage ? (
                    <span className="inline-flex items-center gap-1 font-semibold text-celadon">
                      <CheckCircleIcon size={14} />
                      Validated
                    </span>
                  ) : (
                    <span className="text-ink-muted">Awaiting file</span>
                  )}
                </li>
                <li className="px-3.5 py-2.5 flex items-center justify-between gap-2">
                  <span className="font-medium text-ink">2. Study metadata</span>
                  <span className="font-mono text-[11px] text-ink-muted">
                    {metadataSummary}
                  </span>
                </li>
                <li className="px-3.5 py-2.5 flex items-center justify-between gap-2">
                  <span className="font-medium text-ink">3. Backend &amp; model</span>
                  <span
                    className={`font-semibold ${
                      isConnected
                        ? 'text-celadon'
                        : apiStatus === API_STATUS.MODEL_NOT_LOADED
                          ? 'text-ochre'
                          : apiStatus === API_STATUS.UNAVAILABLE
                            ? 'text-rosewood'
                            : 'text-ink-muted'
                    }`}
                  >
                    {isConnected
                      ? 'Connected & loaded'
                      : apiStatus === API_STATUS.MODEL_NOT_LOADED
                        ? 'Model not loaded'
                        : apiStatus === API_STATUS.UNAVAILABLE
                          ? 'Unavailable'
                          : 'Not connected'}
                  </span>
                </li>
              </ul>
            </div>

            {apiConfigured &&
              (apiStatus === API_STATUS.UNAVAILABLE ||
                apiStatus === API_STATUS.MODEL_NOT_LOADED) && (
                <div className="flex flex-col gap-2">
                  <p className="text-xs text-ink-muted">{apiDetail}</p>
                  <div>
                    <button
                      type="button"
                      className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-white border border-hairline text-ink hover:bg-linen transition-colors"
                      onClick={onRetryHealth}
                    >
                      <RefreshIcon size={14} />
                      Retry connection
                    </button>
                  </div>
                </div>
              )}
          </div>
        )}
      </div>
    </section>
  )
}
