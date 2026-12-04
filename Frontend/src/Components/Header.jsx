import { API_STATUS } from '../services/analysisService'
import { AlertTriangleIcon, BrandMarkIcon, RefreshIcon } from './Icons'

function getStatusBadgeConfig(apiStatus) {
  switch (apiStatus) {
    case API_STATUS.CONNECTED:
      return {
        label: 'API: Connected',
        classes: 'bg-celadon-soft border-celadon-border text-celadon',
        dotClasses: 'bg-celadon',
      }
    case API_STATUS.MODEL_NOT_LOADED:
      return {
        label: 'API: Model not loaded',
        classes: 'bg-ochre-soft border-ochre-border text-ochre',
        dotClasses: 'bg-ochre',
      }
    case API_STATUS.CHECKING:
      return {
        label: 'API: Checking…',
        classes: 'bg-ochre-soft border-ochre-border text-ochre',
        dotClasses: 'bg-ochre animate-pulse',
      }
    case API_STATUS.UNAVAILABLE:
      return {
        label: 'API: Unavailable',
        classes: 'bg-rosewood-soft border-rosewood-border text-rosewood',
        dotClasses: 'bg-rosewood',
      }
    case API_STATUS.NOT_CONNECTED:
    default:
      return {
        label: 'API: Not connected',
        classes: 'bg-linen border-hairline text-ink-muted',
        dotClasses: 'bg-ink-muted',
      }
  }
}

export default function Header({ apiStatus, apiConfigured, onRetryHealth }) {
  const statusConfig = getStatusBadgeConfig(apiStatus)

  return (
    <>
      <header className="bg-ivory border-b border-hairline">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-start sm:items-center gap-3.5">
            <div className="h-11 w-11 rounded-xl bg-aubergine text-white flex items-center justify-center shrink-0 shadow-xs">
              <BrandMarkIcon size={22} />
            </div>
            <div className="flex flex-col gap-0.5">
              <div className="flex flex-wrap items-center gap-2.5">
                <h1 className="text-base sm:text-lg font-semibold tracking-tight text-ink">
                  Multimodal Medical AI Decision Support System
                </h1>
                <span className="inline-flex items-center px-2.5 py-0.5 rounded-md text-[11px] font-semibold uppercase tracking-wider bg-aubergine-soft border border-aubergine-border text-aubergine">
                  Research prototype
                </span>
              </div>
              <p className="text-xs sm:text-sm text-ink-muted">
                Chest radiograph + non-identifying study metadata workspace
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5" aria-label="System status">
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
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold text-ink bg-white border border-hairline hover:bg-linen transition-colors"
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
        className="bg-ochre-soft border-b border-ochre-border text-ochre"
        role="region"
        aria-label="Research prototype safety notice"
      >
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-2.5 flex items-start sm:items-center gap-2.5 text-xs sm:text-sm font-semibold">
          <AlertTriangleIcon size={17} className="shrink-0 mt-0.5 sm:mt-0" />
          <p>Research prototype only — not for clinical diagnosis or treatment.</p>
        </div>
      </div>
    </>
  )
}
