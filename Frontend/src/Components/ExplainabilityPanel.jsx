import { InfoCircleIcon, LayersIcon } from './Icons'

export default function ExplainabilityPanel({
  isAnalyzing,
  explanation,
  samplePreviewActive,
  hasRealResult,
}) {
  const showSample = samplePreviewActive && !hasRealResult && !isAnalyzing

  return (
    <section
      className="bg-ivory border border-hairline rounded-2xl shadow-xs overflow-hidden flex flex-col"
      aria-labelledby="explainability-card-title"
    >
      {/* Header Band */}
      <div className="px-5 sm:px-6 py-4 border-b border-hairline bg-white flex flex-col gap-0.5">
        <div className="flex items-center gap-2">
          <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-aubergine">
            Attribution
          </span>
          <span className="text-hairline" aria-hidden="true">
            /
          </span>
          <h2
            id="explainability-card-title"
            className="text-base font-semibold text-ink inline-flex items-center gap-2"
          >
            <LayersIcon size={17} className="text-aubergine" />
            Explainability
          </h2>
        </div>
        <p className="text-xs sm:text-sm text-ink-muted">
          Qualitative visual attribution area (unavailable without backend output).
        </p>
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
              <span>Awaiting backend response…</span>
            </div>
            <p className="text-sm text-ink-muted">
              If the backend returns a saliency visualization alongside model scores, it
              will appear here.
            </p>
          </div>
        )}

        {!isAnalyzing && hasRealResult && explanation && (
          <>
            <div
              className="rounded-xl border border-aubergine-border bg-aubergine-soft text-aubergine p-3.5 flex items-start gap-2.5 text-xs leading-relaxed"
              role="note"
            >
              <InfoCircleIcon size={17} className="shrink-0 mt-0.5" />
              <div className="flex flex-col gap-1">
                <p className="font-semibold">
                  Qualitative visualization — not a validated clinical explanation
                </p>
                <p className="text-ink-muted">
                  Attribution maps highlight image regions that influenced the model score
                  and must not be interpreted as anatomical proof or clinical localization.
                </p>
              </div>
            </div>

            <div className="rounded-xl border border-hairline overflow-hidden bg-white">
              <img
                src={explanation.imageUrl}
                alt="Qualitative model attribution visualization returned by backend"
                className="block w-full max-h-[260px] object-contain bg-darkroom"
              />
              <p className="px-4 py-3 border-t border-hairline text-xs text-ink-muted leading-relaxed">
                {explanation.note}
              </p>
            </div>
          </>
        )}

        {!isAnalyzing && hasRealResult && !explanation && (
          <div className="rounded-xl border border-dashed border-hairline blueprint-grid p-4 flex flex-col gap-1.5">
            <div className="flex items-center gap-2 text-sm font-semibold text-ink">
              <InfoCircleIcon size={17} className="text-aubergine shrink-0" />
              <span>No explanation artifact returned</span>
            </div>
            <p className="text-xs sm:text-sm text-ink-muted">
              The backend returned model scores without an explainability map. Visual
              explainability remains unavailable for this response.
            </p>
          </div>
        )}

        {!isAnalyzing && !hasRealResult && showSample && (
          <>
            <div
              className="rounded-xl bg-ochre-soft border border-ochre-border text-ochre px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs"
              role="note"
            >
              <span className="inline-flex items-center gap-1.5 font-semibold">
                <InfoCircleIcon size={15} className="shrink-0" />
                Illustrative sample — not model output
              </span>
              <span>Static placeholder diagram only; no Grad-CAM was computed.</span>
            </div>

            <div className="rounded-xl border border-hairline overflow-hidden bg-white">
              <svg
                viewBox="0 0 480 200"
                role="img"
                aria-label="Illustrative sample placeholder showing where a future qualitative saliency visualization would appear"
                className="block w-full h-auto bg-darkroom"
              >
                <rect
                  x="20"
                  y="18"
                  width="440"
                  height="164"
                  rx="10"
                  fill="#1a1f2b"
                  stroke="#31384a"
                />
                <ellipse
                  cx="185"
                  cy="100"
                  rx="56"
                  ry="58"
                  fill="#232938"
                  stroke="#424b61"
                />
                <ellipse
                  cx="295"
                  cy="100"
                  rx="56"
                  ry="58"
                  fill="#232938"
                  stroke="#424b61"
                />
                <circle
                  cx="295"
                  cy="120"
                  r="26"
                  fill="rgba(59, 43, 84, 0.48)"
                  stroke="#cbbfe0"
                  strokeDasharray="4 4"
                />
                <text
                  x="240"
                  y="104"
                  textAnchor="middle"
                  fill="#f3f1ec"
                  fontSize="12.5"
                  fontFamily="system-ui, sans-serif"
                  fontWeight="600"
                >
                  Illustrative placeholder — not Grad-CAM output
                </text>
              </svg>
              <p className="px-4 py-3 border-t border-hairline text-xs text-ink-muted leading-relaxed">
                <strong className="text-ink">
                  Qualitative visualization — not a validated clinical explanation.
                </strong>{' '}
                In a future connected version, any Grad-CAM or saliency map displayed here
                would be strictly qualitative and non-diagnostic.
              </p>
            </div>
          </>
        )}

        {!isAnalyzing && !hasRealResult && !showSample && (
          <div className="rounded-xl border border-dashed border-hairline blueprint-grid p-5 flex flex-col gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-ink">
              <InfoCircleIcon size={17} className="text-aubergine shrink-0" />
              <span>Explainability unavailable</span>
            </div>
            <p className="text-xs sm:text-sm text-ink-muted leading-relaxed">
              Visual explainability (such as Grad-CAM) is unavailable until a trained
              model and backend service are connected and return a real explanation
              artifact.
            </p>
            <p className="text-xs text-ink-muted/90 leading-relaxed pt-1 border-t border-hairline/70">
              When supported in future work, overlays will be labeled as qualitative
              visualizations and are not validated clinical explanations.
            </p>
          </div>
        )}
      </div>
    </section>
  )
}
