import { API_STATUS } from '../services/analysisService'
import { AlertTriangleIcon, BrandMarkIcon, RefreshIcon } from './Icons'

function getStatusBadgeConfig(apiStatus) {
  switch (apiStatus) {
    case API_STATUS.CONNECTED:
      return {
        label: 'API: Connected',
        classes: 'bg-emerald-500/15 border-emerald-400/40 text-emerald-200',
        dotClasses: 'bg-emerald-400',
      }
    case API_STATUS.MODEL_NOT_LOADED:
      return {
        label: 'API: Model not loaded',
        classes: 'bg-amber-500/15 border-amber-400/40 text-amber-200',
        dotClasses: 'bg-amber-400',
      }
    case API_STATUS.CHECKING:
      return {
        label: 'API: Checking…',
        classes: 'bg-amber-500/15 border-amber-400/40 text-amber-200',
        dotClasses: 'bg-amber-400 animate-pulse',
      }
    case API_STATUS.UNAVAILABLE:
      return {
        label: 'API: Unavailable',
        classes: 'bg-rose-500/15 border-rose-400/40 text-rose-200',
        dotClasses: 'bg-rose-400',
      }
    case API_STATUS.NOT_CONNECTED:
    default:
      return {
        label: 'API: Not connected',
        classes: 'bg-slate-800 border-slate-600 text-slate-300',
        dotClasses: 'bg-slate-400',
      }
  }
}

export default function Header({
  apiStatus,
  apiConfigured,
  apiBackbone,
  onRetryHealth,
}) {
  const statusConfig = getStatusBadgeConfig(apiStatus)

  return (
    <>
      <header className="bg-command text-white border-b border-command-border">
        <div className="max-w-[1360px] mx-auto px-4 sm:px-6 lg:px-8 py-3.5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3.5">
            <div className="h-11 w-11 rounded-xl bg-gradient-to-br from-sky-500/25 to-indigo-500/25 border border-sky-400/35 text-sky-300 flex items-center justify-center shrink-0 shadow-xs">
              <BrandMarkIcon size={22} />
            </div>
            <div className="flex flex-col gap-0.5">
              <div className="flex flex-wrap items-center gap-2.5">
                <h1 className="text-base sm:text-lg font-semibold tracking-tight text-white">
                  Multimodal Medical AI Decision Support System
                </h1>
                <span className="inline-flex items-center px-2 py-0.5 rounded-md text-[11px] font-mono font-semibold uppercase tracking-wider bg-sky-400/15 border border-sky-400/30 text-sky-200">
                  Research prototype
                </span>
              </div>
              <p className="text-xs text-slate-300">
                Chest Radiograph + Clinical Metadata Research Workbench
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2" aria-label="System status">
            {apiStatus === API_STATUS.CONNECTED && apiBackbone && (
              <span className="inline-flex items-center px-2.5 py-1.5 rounded-lg text-[11px] font-mono font-semibold bg-slate-800/90 border border-slate-700 text-sky-200">
                Backbone: {apiBackbone}
              </span>
            )}

            <span
              className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-semibold border whitespace-nowrap ${statusConfig.classes}`}
              role="status"
              aria-live="polite"
            >
              <span
                className={`h-2 w-2 rounded-full shrink-0 ${statusConfig.dotClasses}`}
                aria-hidden="true"
              />
              {statusConfig.label}
            </span>

            {apiConfigured && apiStatus !== API_STATUS.CHECKING && (
              <button
                type="button"
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold text-slate-200 bg-slate-800/90 border border-slate-600 hover:bg-slate-700 hover:text-white transition-colors"
                onClick={onRetryHealth}
                aria-label="Recheck API connection"
              >
                <RefreshIcon size={13} />
                Recheck
              </button>
            )}
          </div>
        </div>
      </header>

      <div
        className="bg-amberbg border-b border-amberborder text-amberink"
        role="region"
        aria-label="Research prototype safety notice"
      >
        <div className="max-w-[1360px] mx-auto px-4 sm:px-6 lg:px-8 py-2 flex items-start sm:items-center gap-2.5 text-xs sm:text-sm font-semibold">
          <AlertTriangleIcon size={16} className="shrink-0 mt-0.5 sm:mt-0" />
          <p>Research prototype only — not for clinical diagnosis or treatment.</p>
        </div>
      </div>
    </>
  )
}
