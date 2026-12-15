import { useState } from 'react'
import { InfoCircleIcon, LayersIcon } from './Icons'

export default function ExplainabilityPanel({
  selectedImage,
  isAnalyzing,
  explanation,
  samplePreviewActive,
  hasRealResult,
}) {
  const [compareMode, setCompareMode] = useState('split')
  const [focusSource, setFocusSource] = useState('gradcam')
  const showSample = samplePreviewActive && !hasRealResult && !isAnalyzing

  return (
    <section
      className="bg-panel border border-line rounded-2xl shadow-sm overflow-hidden flex flex-col"
      aria-labelledby="explainability-card-title"
    >
      <div className="px-5 py-3.5 border-b border-line bg-slate-50/80 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <span className="h-6 w-6 rounded-md bg-slate-700 text-white font-mono text-xs font-bold inline-flex items-center justify-center shadow-xs">
            04
          </span>
          <div>
            <h2
              id="explainability-card-title"
              className="text-sm font-semibold text-ink inline-flex items-center gap-1.5"
            >
              <LayersIcon size={16} className="text-cobalt" />
              Qualitative Explainability (Grad-CAM)
            </h2>
            <p className="text-xs text-ink-soft">
              Visual saliency comparison (unavailable without backend explanation output).
            </p>
          </div>
        </div>

        {!isAnalyzing && hasRealResult && explanation && (
          <div
            role="group"
            aria-label="Explainability layout mode"
            className="inline-flex items-center gap-1 p-1 rounded-xl bg-recessed/70 border border-line"
          >
            <button
              type="button"
              aria-pressed={compareMode === 'split'}
              onClick={() => setCompareMode('split')}
              className={`px-2.5 py-1 rounded-lg text-xs font-semibold transition-colors ${
                compareMode === 'split'
                  ? 'bg-white text-ink shadow-xs'
                  : 'text-ink-soft hover:text-ink'
              }`}
            >
              Side-by-Side
            </button>
            <button
              type="button"
              aria-pressed={compareMode === 'focus'}
              onClick={() => setCompareMode('focus')}
              className={`px-2.5 py-1 rounded-lg text-xs font-semibold transition-colors ${
                compareMode === 'focus'
                  ? 'bg-white text-ink shadow-xs'
                  : 'text-ink-soft hover:text-ink'
              }`}
            >
              Focus View
            </button>
          </div>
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
              <span>Generating qualitative saliency overlay…</span>
            </div>
            <p className="text-xs sm:text-sm text-ink-soft">
              Waiting for the backend to return the Grad-CAM visualization alongside
              model scores.
            </p>
          </div>
        )}

        {!isAnalyzing && hasRealResult && explanation && (
          <>
            <div
              className="rounded-xl border border-cobalt-border bg-cobalt-soft text-ink p-3.5 flex items-start gap-2.5 text-xs leading-relaxed"
              role="note"
            >
              <InfoCircleIcon size={17} className="shrink-0 mt-0.5 text-cobalt" />
              <div className="flex flex-col gap-1">
                <p className="font-semibold text-ink">
                  Qualitative visualization — not a validated clinical explanation
                </p>
                <p className="text-ink-soft">
                  Attribution maps highlight spatial regions that influenced the selected
                  model score and must not be interpreted as clinical localization.
                </p>
              </div>
            </div>

            {compareMode === 'split' ? (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {selectedImage && (
                  <div className="rounded-xl border border-line overflow-hidden bg-white">
                    <div className="px-3 py-1.5 bg-workspace border-b border-line text-[11px] font-mono font-semibold text-ink-soft">
                      Original input
                    </div>
                    <div className="bg-lightbox flex items-center justify-center p-2.5 min-h-[210px]">
                      <img
                        src={selectedImage.previewUrl}
                        alt={`Original radiograph input: ${selectedImage.file.name}`}
                        className="max-h-[230px] w-auto object-contain rounded-sm"
                      />
                    </div>
                  </div>
                )}

                <div
                  className={`rounded-xl border border-line overflow-hidden bg-white ${
                    selectedImage ? '' : 'sm:col-span-2'
                  }`}
                >
                  <div className="px-3 py-1.5 bg-workspace border-b border-line text-[11px] font-mono font-semibold text-cobalt">
                    Grad-CAM overlay{' '}
                    {explanation.targetLabel ? `· ${explanation.targetLabel}` : ''}
                  </div>
                  <div className="bg-lightbox flex items-center justify-center p-2.5 min-h-[210px]">
                    <img
                      src={explanation.imageUrl}
                      alt="Qualitative model attribution visualization returned by backend"
                      className="max-h-[230px] w-auto object-contain rounded-sm"
                    />
                  </div>
                </div>
              </div>
            ) : (
              <div className="rounded-xl border border-line overflow-hidden bg-white">
                <div className="px-3 py-2 bg-command text-slate-200 border-b border-command-border flex flex-wrap items-center justify-between gap-2">
                  <span className="text-[11px] font-mono font-semibold text-sky-200">
                    {focusSource === 'gradcam'
                      ? `Grad-CAM overlay${explanation.targetLabel ? ` · ${explanation.targetLabel}` : ''}`
                      : 'Original radiograph'}
                  </span>
                  {selectedImage && (
                    <div
                      role="group"
                      aria-label="Toggle between Grad-CAM and original image"
                      className="inline-flex items-center gap-1 bg-slate-900/80 p-0.5 rounded-md border border-slate-700"
                    >
                      <button
                        type="button"
                        aria-pressed={focusSource === 'gradcam'}
                        onClick={() => setFocusSource('gradcam')}
                        className={`px-2 py-0.5 rounded text-[11px] font-semibold transition-colors ${
                          focusSource === 'gradcam'
                            ? 'bg-cobalt text-white'
                            : 'text-slate-300 hover:text-white'
                        }`}
                      >
                        Grad-CAM
                      </button>
                      <button
                        type="button"
                        aria-pressed={focusSource === 'original'}
                        onClick={() => setFocusSource('original')}
                        className={`px-2 py-0.5 rounded text-[11px] font-semibold transition-colors ${
                          focusSource === 'original'
                            ? 'bg-cobalt text-white'
                            : 'text-slate-300 hover:text-white'
                        }`}
                      >
                        Original
                      </button>
                    </div>
                  )}
                </div>

                <div className="bg-lightbox flex items-center justify-center p-3 min-h-[260px]">
                  <img
                    src={
                      focusSource === 'original' && selectedImage
                        ? selectedImage.previewUrl
                        : explanation.imageUrl
                    }
                    alt={
                      focusSource === 'original'
                        ? 'Original radiograph input'
                        : 'Qualitative model attribution visualization returned by backend'
                    }
                    className="max-h-[300px] w-auto object-contain rounded-sm"
                  />
                </div>
              </div>
            )}

            <p className="text-xs text-ink-soft leading-relaxed">{explanation.note}</p>
          </>
        )}

        {!isAnalyzing && hasRealResult && !explanation && (
          <div className="rounded-xl border border-dashed border-line lab-grid-bg p-4 flex flex-col gap-1.5">
            <div className="flex items-center gap-2 text-sm font-semibold text-ink">
              <InfoCircleIcon size={17} className="text-cobalt shrink-0" />
              <span>No explanation artifact returned</span>
            </div>
            <p className="text-xs sm:text-sm text-ink-soft">
              The backend returned model scores without an explainability map. Visual
              explainability remains unavailable for this response.
            </p>
          </div>
        )}

        {!isAnalyzing && !hasRealResult && showSample && (
          <>
            <div
              className="rounded-xl bg-amberbg border border-amberborder text-amberink px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs"
              role="note"
            >
              <span className="inline-flex items-center gap-1.5 font-semibold">
                <InfoCircleIcon size={15} className="shrink-0" />
                Illustrative sample — not model output
              </span>
              <span>Static placeholder diagram only; no Grad-CAM was computed.</span>
            </div>

            <div className="rounded-xl border border-line overflow-hidden bg-white">
              <svg
                viewBox="0 0 480 190"
                role="img"
                aria-label="Illustrative sample placeholder showing where a future qualitative saliency visualization would appear"
                className="block w-full h-auto bg-lightbox"
              >
                <rect
                  x="20"
                  y="16"
                  width="440"
                  height="158"
                  rx="10"
                  fill="#111b2e"
                  stroke="#28354d"
                />
                <ellipse
                  cx="185"
                  cy="95"
                  rx="54"
                  ry="54"
                  fill="#18243b"
                  stroke="#3b4d6e"
                />
                <ellipse
                  cx="295"
                  cy="95"
                  rx="54"
                  ry="54"
                  fill="#18243b"
                  stroke="#3b4d6e"
                />
                <circle
                  cx="295"
                  cy="112"
                  r="25"
                  fill="rgba(11, 94, 215, 0.38)"
                  stroke="#93c5fd"
                  strokeDasharray="4 4"
                />
                <text
                  x="240"
                  y="99"
                  textAnchor="middle"
                  fill="#e2e8f0"
                  fontSize="12.5"
                  fontFamily="system-ui, sans-serif"
                  fontWeight="600"
                >
                  Illustrative placeholder — not Grad-CAM output
                </text>
              </svg>
              <p className="px-4 py-3 border-t border-line text-xs text-ink-soft leading-relaxed">
                <strong className="text-ink">
                  Qualitative visualization — not a validated clinical explanation.
                </strong>{' '}
                When returned by the backend, Grad-CAM maps are strictly qualitative aids.
              </p>
            </div>
          </>
        )}

        {!isAnalyzing && !hasRealResult && !showSample && (
          <div className="rounded-xl border border-dashed border-line lab-grid-bg p-5 flex flex-col gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-ink">
              <InfoCircleIcon size={17} className="text-cobalt shrink-0" />
              <span>Explainability unavailable</span>
            </div>
            <p className="text-xs sm:text-sm text-ink-soft leading-relaxed">
              Grad-CAM overlays are unavailable until a connected backend model returns an
              explanation artifact for a submitted radiograph.
            </p>
            <p className="text-xs text-ink-soft leading-relaxed pt-1 border-t border-line">
              When displayed, overlays are labeled as qualitative visualizations and are
              not validated clinical explanations.
            </p>
          </div>
        )}
      </div>
    </section>
  )
}
