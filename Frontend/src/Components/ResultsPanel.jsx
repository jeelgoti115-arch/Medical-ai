import { useState } from 'react'
import { API_STATUS, SAMPLE_PREVIEW_DATA } from '../services/analysisService'
import {
  AlertTriangleIcon,
  ChartBarIcon,
  CheckCircleIcon,
  InfoCircleIcon,
  RefreshIcon,
} from './Icons'

const CHEXPERT5_SET = new Set([
  'Cardiomegaly',
  'Edema',
  'Consolidation',
  'Atelectasis',
  'Pleural Effusion',
])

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
  const [scoreFilter, setScoreFilter] = useState('all')

  const showSample = samplePreviewActive && !analysisResult && !isAnalyzing
  const allScores = analysisResult
    ? analysisResult.scores
    : showSample
      ? SAMPLE_PREVIEW_DATA.scores
      : null

  const filteredScores = allScores
    ? scoreFilter === 'top5'
      ? allScores.slice(0, 5)
      : scoreFilter === 'chexpert5' && analysisResult
        ? allScores.filter((item) => CHEXPERT5_SET.has(item.label))
        : allScores
    : null

  const isConnected = apiStatus === API_STATUS.CONNECTED
  const metadataSummary = summarizeMetadata(metadata)
  const topFinding = allScores && allScores.length > 0 ? allScores[0] : null

  return (
    <section
      className="bg-panel border border-line rounded-2xl shadow-sm overflow-hidden flex flex-col"
      aria-labelledby="results-card-title"
      aria-busy={isAnalyzing}
    >
      <div className="px-5 py-3.5 border-b border-line bg-slate-50/80 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <span className="h-6 w-6 rounded-md bg-command text-white font-mono text-xs font-bold inline-flex items-center justify-center shadow-xs">
            03
          </span>
          <div>
            <h2
              id="results-card-title"
              className="text-sm font-semibold text-ink inline-flex items-center gap-1.5"
            >
              <ChartBarIcon size={16} className="text-cobalt" />
              Multimodal Model Scores
            </h2>
            <p className="text-xs text-ink-soft">
              {analysisResult
                ? 'Uncalibrated raw model scores (0.00–1.00) sorted descending.'
                : showSample
                  ? 'Static layout preview — not generated from any model.'
                  : '14 CheXpert finding scores appear here after analysis.'}
            </p>
          </div>
        </div>

        {!analysisResult && !isAnalyzing && (
          <button
            type="button"
            className={`px-3 py-1.5 rounded-lg text-xs font-semibold border transition-colors ${
              samplePreviewActive
                ? 'bg-amberbg border-amberborder text-amberink hover:bg-amber-100/70'
                : 'bg-white border-line text-ink hover:bg-workspace'
            }`}
            onClick={onToggleSamplePreview}
            aria-pressed={samplePreviewActive}
          >
            {samplePreviewActive ? 'Exit sample preview' : 'Preview sample interface'}
          </button>
        )}
      </div>

      <div className="p-5 flex flex-col gap-4">
        {isAnalyzing && (
          <div
            className="rounded-xl border border-cobalt-border bg-cobalt-soft p-5 flex flex-col gap-2"
            role="status"
            aria-live="polite"
          >
            <div className="flex items-center gap-2.5 text-sm font-semibold text-cobalt">
              <span
                className="h-4 w-4 border-2 border-cobalt border-r-transparent rounded-full animate-spin shrink-0"
                aria-hidden="true"
              />
              <span>Running multimodal inference…</span>
            </div>
            <p className="text-xs sm:text-sm text-ink-soft">
              Encoding radiograph features and study metadata, computing 14 model scores,
              and generating qualitative Grad-CAM attribution.
            </p>
          </div>
        )}

        {!isAnalyzing && analysisError && (
          <div
            className="rounded-xl border border-crimson-border bg-crimson-soft text-crimson p-4 flex items-start gap-3 text-sm"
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
                    className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-white border border-crimson-border text-crimson hover:bg-red-100/60 transition-colors"
                    onClick={onRetryAnalysis}
                  >
                    <RefreshIcon size={14} />
                    Retry analysis
                  </button>
                )}
                {apiConfigured && !isConnected && (
                  <button
                    type="button"
                    className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-white border border-crimson-border text-crimson hover:bg-red-100/60 transition-colors"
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
            className="rounded-xl bg-amberbg border border-amberborder text-amberink px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs"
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
              className="rounded-xl bg-amberbg border border-amberborder text-amberink px-4 py-2.5 text-xs leading-relaxed"
              role="note"
            >
              <strong>Subset research checkpoint:</strong> Loaded weights were trained on{' '}
              {trainingSummary.trainSamples} CheXpert sample rows (not the full dataset).
              Scores are uncalibrated research outputs only.
            </div>
          )}

        {!isAnalyzing && filteredScores && (
          <>
            {topFinding && (
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div className="rounded-xl bg-workspace border border-line p-3 flex flex-col gap-0.5">
                  <span className="text-[10px] font-mono uppercase tracking-wider text-ink-soft">
                    Highest raw score
                  </span>
                  <span className="text-sm font-semibold text-ink truncate" title={topFinding.label}>
                    {topFinding.label}
                  </span>
                  <span className="font-mono text-xs font-bold text-cobalt">
                    {topFinding.score.toFixed(2)} / 1.00
                  </span>
                </div>

                <div className="rounded-xl bg-workspace border border-line p-3 flex flex-col gap-0.5">
                  <span className="text-[10px] font-mono uppercase tracking-wider text-ink-soft">
                    Active modalities
                  </span>
                  <span className="text-sm font-semibold text-ink">
                    {showSample ? 'Sample preview' : 'Image + Metadata'}
                  </span>
                  <span className="text-xs text-ink-soft truncate">{metadataSummary}</span>
                </div>

                <div className="rounded-xl bg-workspace border border-line p-3 flex flex-col gap-0.5">
                  <span className="text-[10px] font-mono uppercase tracking-wider text-ink-soft">
                    Checkpoint scope
                  </span>
                  <span className="text-sm font-semibold text-ink">
                    {showSample
                      ? 'Sample UI'
                      : trainingSummary?.isFullDatasetRun
                        ? 'Full dataset'
                        : trainingSummary
                          ? `${trainingSummary.trainSamples} rows · Epoch ${trainingSummary.epochsCompleted}`
                          : `${allScores.length} labels`}
                  </span>
                  <span className="font-mono text-[11px] text-ink-soft truncate">
                    {analysisResult?.modelId || 'Static UI sample'}
                  </span>
                </div>
              </div>
            )}

            {/* Score Subset Filter Pills */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-medium text-ink-soft">
                Showing {filteredScores.length} of {allScores.length} findings
              </span>
              <div
                role="group"
                aria-label="Filter model scores"
                className="inline-flex items-center gap-1 p-1 rounded-xl bg-recessed/70 border border-line"
              >
                {[
                  { id: 'all', label: `All (${allScores.length})` },
                  { id: 'top5', label: 'Top 5' },
                  ...(analysisResult ? [{ id: 'chexpert5', label: 'CheXpert-5' }] : []),
                ].map((tab) => {
                  const active = scoreFilter === tab.id
                  return (
                    <button
                      key={tab.id}
                      type="button"
                      aria-pressed={active}
                      onClick={() => setScoreFilter(tab.id)}
                      className={`px-2.5 py-1 rounded-lg text-xs font-semibold transition-colors ${
                        active
                          ? 'bg-white text-ink shadow-xs'
                          : 'text-ink-soft hover:text-ink'
                      }`}
                    >
                      {tab.label}
                    </button>
                  )
                })}
              </div>
            </div>

            <ul
              className="grid grid-cols-1 md:grid-cols-2 gap-2.5"
              aria-label="Model scores by finding"
            >
              {filteredScores.map((item) => {
                const clamped = Math.min(1, Math.max(0, item.score))
                const widthPercent = `${Math.round(clamped * 100)}%`
                const isProminentScore = clamped >= 0.5
                return (
                  <li
                    key={item.label}
                    className="rounded-xl border border-line bg-white px-3.5 py-2.5 flex flex-col gap-2 hover:border-cobalt/40 transition-colors"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className="text-xs sm:text-sm font-semibold text-ink truncate"
                        title={item.label}
                      >
                        {item.label}
                      </span>
                      <span
                        className={`shrink-0 font-mono tabular-nums text-xs font-semibold px-2 py-0.5 rounded border ${
                          !showSample && isProminentScore
                            ? 'bg-cobalt-soft border-cobalt-border text-cobalt'
                            : 'bg-workspace border-line text-ink'
                        }`}
                      >
                        {clamped.toFixed(2)}
                      </span>
                    </div>
                    <div
                      className="relative w-full h-1.5 bg-recessed rounded-full overflow-hidden"
                      role="meter"
                      aria-label={`${item.label} model score`}
                      aria-valuemin={0}
                      aria-valuemax={1}
                      aria-valuenow={Number(clamped.toFixed(2))}
                      aria-valuetext={`${clamped.toFixed(2)} out of 1.00`}
                    >
                      <span
                        className="absolute top-0 bottom-0 left-1/2 w-px bg-white/70 z-10"
                        aria-hidden="true"
                      />
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${
                          showSample
                            ? 'bg-slate-500'
                            : isProminentScore
                              ? 'bg-cobalt'
                              : 'bg-slate-400'
                        }`}
                        style={{ width: widthPercent }}
                      />
                    </div>
                  </li>
                )
              })}
            </ul>

            <div className="rounded-xl bg-workspace border border-line px-3.5 py-3 text-xs text-ink-soft leading-relaxed">
              <strong className="text-ink">Interpretation boundary:</strong>{' '}
              {showSample
                ? 'Values shown above are illustrative sample scores for UI review only.'
                : 'Values shown above are uncalibrated model scores (0.00–1.00 scale), not disease probabilities, diagnoses, clinical risk tiers, or treatment guidance.'}
            </div>
          </>
        )}

        {!isAnalyzing && !filteredScores && !analysisError && (
          <div className="flex flex-col gap-4">
            <div className="rounded-xl border border-dashed border-line bg-workspace/60 p-4 flex flex-col gap-1.5">
              <div className="flex items-center gap-2 text-sm font-semibold text-ink">
                <InfoCircleIcon size={17} className="text-cobalt shrink-0" />
                <span>
                  {selectedImage && isConnected
                    ? 'Ready for multimodal analysis'
                    : selectedImage
                      ? 'Inputs prepared — awaiting backend model'
                      : 'No model scores available yet'}
                </span>
              </div>
              <p className="text-xs sm:text-sm text-ink-soft leading-relaxed">
                {selectedImage && isConnected
                  ? 'Both radiograph image and study metadata are ready. Click "Analyze image & metadata" to compute raw model scores.'
                  : selectedImage
                    ? 'Your radiograph passed local validation. Ensure the backend API is connected with a trained checkpoint to run analysis.'
                    : 'Upload a PNG or JPG radiograph and set optional study metadata on the left to inspect all 14 CheXpert model scores.'}
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-xs">
              <div className="rounded-xl border border-line bg-white p-3 flex flex-col gap-1">
                <span className="font-mono text-[10px] uppercase tracking-wider text-ink-soft">
                  1. Image check
                </span>
                {selectedImage ? (
                  <span className="inline-flex items-center gap-1 font-semibold text-mint">
                    <CheckCircleIcon size={14} />
                    Validated
                  </span>
                ) : (
                  <span className="font-semibold text-ink-soft">Awaiting file</span>
                )}
              </div>

              <div className="rounded-xl border border-line bg-white p-3 flex flex-col gap-1">
                <span className="font-mono text-[10px] uppercase tracking-wider text-ink-soft">
                  2. Study metadata
                </span>
                <span className="font-semibold text-ink truncate" title={metadataSummary}>
                  {metadataSummary}
                </span>
              </div>

              <div className="rounded-xl border border-line bg-white p-3 flex flex-col gap-1">
                <span className="font-mono text-[10px] uppercase tracking-wider text-ink-soft">
                  3. Backend API
                </span>
                <span
                  className={`font-semibold ${
                    isConnected
                      ? 'text-mint'
                      : apiStatus === API_STATUS.MODEL_NOT_LOADED
                        ? 'text-amberink'
                        : apiStatus === API_STATUS.UNAVAILABLE
                          ? 'text-crimson'
                          : 'text-ink-soft'
                  }`}
                >
                  {isConnected
                    ? 'Connected & ready'
                    : apiStatus === API_STATUS.MODEL_NOT_LOADED
                      ? 'Model not loaded'
                      : apiStatus === API_STATUS.UNAVAILABLE
                        ? 'Unavailable'
                        : 'Not connected'}
                </span>
              </div>
            </div>

            {apiConfigured &&
              (apiStatus === API_STATUS.UNAVAILABLE ||
                apiStatus === API_STATUS.MODEL_NOT_LOADED) && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-workspace border border-line px-3.5 py-2.5">
                  <p className="text-xs text-ink-soft">{apiDetail}</p>
                  <button
                    type="button"
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-white border border-line text-ink hover:bg-recessed transition-colors"
                    onClick={onRetryHealth}
                  >
                    <RefreshIcon size={13} />
                    Retry connection
                  </button>
                </div>
              )}
          </div>
        )}
      </div>
    </section>
  )
}
