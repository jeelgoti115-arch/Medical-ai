import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  API_STATUS,
  analyzeImageRequest,
  checkBackendHealth,
  isBackendConfigured,
} from '../services/analysisService'
import { loadImageDimensions, validateImageFile } from '../utils/imageValidation'
import ExplainabilityPanel from './ExplainabilityPanel'
import Header from './Header'
import ImageUploadCard from './ImageUploadCard'
import MethodologyFooter from './MethodologyFooter'
import ResultsPanel from './ResultsPanel'

const INITIAL_METADATA = {
  age: '',
  sex: 'Unknown',
  viewPosition: 'Unknown',
  projection: 'Unknown',
}

export default function App() {
  const apiConfigured = isBackendConfigured()

  const [apiStatus, setApiStatus] = useState(
    apiConfigured ? API_STATUS.CHECKING : API_STATUS.NOT_CONNECTED,
  )
  const [apiDetail, setApiDetail] = useState(
    apiConfigured
      ? 'Checking configured backend endpoint…'
      : 'No backend API endpoint is configured.',
  )
  const [apiBackbone, setApiBackbone] = useState(null)
  const [trainingSummary, setTrainingSummary] = useState(null)

  const [selectedImage, setSelectedImage] = useState(null)
  const [validationError, setValidationError] = useState(null)
  const [metadata, setMetadata] = useState(INITIAL_METADATA)

  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [analysisError, setAnalysisError] = useState('')
  const [analysisResult, setAnalysisResult] = useState(null)
  const [samplePreviewActive, setSamplePreviewActive] = useState(false)

  const selectionSeqRef = useRef(0)
  const activePreviewUrlRef = useRef(null)
  const analysisAbortRef = useRef(null)
  const healthAbortRef = useRef(null)

  const metadataError = useMemo(() => {
    if (metadata.age === '') return ''
    const parsed = Number(metadata.age)
    if (!Number.isFinite(parsed) || parsed < 0 || parsed > 120) {
      return 'Age must be a number between 0 and 120 years.'
    }
    return ''
  }, [metadata.age])

  const runHealthCheck = useCallback(() => {
    healthAbortRef.current?.abort()

    if (!apiConfigured) {
      setApiStatus(API_STATUS.NOT_CONNECTED)
      setApiDetail('No backend API endpoint is configured.')
      setApiBackbone(null)
      setTrainingSummary(null)
      return
    }

    const controller = new AbortController()
    healthAbortRef.current = controller
    setApiStatus(API_STATUS.CHECKING)
    setApiDetail('Checking configured backend endpoint…')

    checkBackendHealth({ signal: controller.signal })
      .then((result) => {
        if (!controller.signal.aborted) {
          setApiStatus(result.status)
          setApiDetail(result.detail)
          setApiBackbone(result.backbone || null)
          setTrainingSummary(result.trainingSummary || null)
        }
      })
      .catch((err) => {
        if (err?.name !== 'AbortError' && !controller.signal.aborted) {
          setApiStatus(API_STATUS.UNAVAILABLE)
          setApiDetail('Could not reach the configured backend API.')
          setApiBackbone(null)
          setTrainingSummary(null)
        }
      })
  }, [apiConfigured])

  useEffect(() => {
    if (!apiConfigured) return undefined

    const controller = new AbortController()
    healthAbortRef.current = controller

    checkBackendHealth({ signal: controller.signal })
      .then((result) => {
        if (!controller.signal.aborted) {
          setApiStatus(result.status)
          setApiDetail(result.detail)
          setApiBackbone(result.backbone || null)
          setTrainingSummary(result.trainingSummary || null)
        }
      })
      .catch((err) => {
        if (err?.name !== 'AbortError' && !controller.signal.aborted) {
          setApiStatus(API_STATUS.UNAVAILABLE)
          setApiDetail('Could not reach the configured backend API.')
          setApiBackbone(null)
          setTrainingSummary(null)
        }
      })

    return () => {
      controller.abort()
    }
  }, [apiConfigured])

  useEffect(() => {
    return () => {
      healthAbortRef.current?.abort()
      analysisAbortRef.current?.abort()
      if (activePreviewUrlRef.current) {
        URL.revokeObjectURL(activePreviewUrlRef.current)
        activePreviewUrlRef.current = null
      }
    }
  }, [])

  const handleSelectFile = useCallback(
    async (file) => {
      const seq = ++selectionSeqRef.current
      const validation = validateImageFile(file)

      if (!validation.valid) {
        setValidationError({
          title: validation.title,
          message: selectedImage
            ? `${validation.message} Your previously loaded image remains selected.`
            : validation.message,
        })
        return
      }

      const objectUrl = URL.createObjectURL(file)

      try {
        const dimensions = await loadImageDimensions(objectUrl)
        if (seq !== selectionSeqRef.current) {
          URL.revokeObjectURL(objectUrl)
          return
        }

        if (activePreviewUrlRef.current) {
          URL.revokeObjectURL(activePreviewUrlRef.current)
        }
        activePreviewUrlRef.current = objectUrl

        setSelectedImage({
          file,
          previewUrl: objectUrl,
          dimensions,
        })
        setValidationError(null)
        setAnalysisError('')
        setAnalysisResult(null)
      } catch (err) {
        URL.revokeObjectURL(objectUrl)
        if (seq === selectionSeqRef.current) {
          setValidationError({
            title: 'Unreadable image file',
            message: selectedImage
              ? `${err.message} Your previously loaded image remains selected.`
              : err.message,
          })
        }
      }
    },
    [selectedImage],
  )

  const handleRemoveImage = useCallback(() => {
    if (isAnalyzing) return
    selectionSeqRef.current += 1
    if (activePreviewUrlRef.current) {
      URL.revokeObjectURL(activePreviewUrlRef.current)
      activePreviewUrlRef.current = null
    }
    setSelectedImage(null)
    setValidationError(null)
    setAnalysisError('')
    setAnalysisResult(null)
  }, [isAnalyzing])

  const handleClearError = useCallback(() => {
    setValidationError(null)
  }, [])

  const handleMetadataChange = useCallback((field, value) => {
    setMetadata((prev) => {
      const next = { ...prev, [field]: value }
      if (field === 'viewPosition' && value === 'Lateral') {
        next.projection = 'Unknown'
      }
      return next
    })
    setAnalysisError('')
  }, [])

  const handleResetMetadata = useCallback(() => {
    if (isAnalyzing) return
    setMetadata(INITIAL_METADATA)
    setAnalysisError('')
  }, [isAnalyzing])

  const handleResetSession = useCallback(() => {
    if (isAnalyzing) return
    selectionSeqRef.current += 1
    if (activePreviewUrlRef.current) {
      URL.revokeObjectURL(activePreviewUrlRef.current)
      activePreviewUrlRef.current = null
    }
    setSelectedImage(null)
    setValidationError(null)
    setMetadata(INITIAL_METADATA)
    setAnalysisError('')
    setAnalysisResult(null)
    setSamplePreviewActive(false)
  }, [isAnalyzing])

  const handleAnalyze = useCallback(async () => {
    if (
      isAnalyzing ||
      !selectedImage ||
      metadataError ||
      apiStatus !== API_STATUS.CONNECTED
    ) {
      return
    }

    analysisAbortRef.current?.abort()
    const controller = new AbortController()
    analysisAbortRef.current = controller

    setIsAnalyzing(true)
    setAnalysisError('')
    setSamplePreviewActive(false)

    try {
      const result = await analyzeImageRequest(selectedImage.file, metadata, {
        signal: controller.signal,
      })
      if (!controller.signal.aborted) {
        setAnalysisResult(result)
      }
    } catch (err) {
      if (err?.name !== 'AbortError') {
        setAnalysisError(
          err?.message || 'Unable to complete multimodal analysis request.',
        )
        setAnalysisResult(null)
      }
    } finally {
      if (!controller.signal.aborted) {
        setIsAnalyzing(false)
      }
    }
  }, [apiStatus, isAnalyzing, metadata, metadataError, selectedImage])

  const handleToggleSamplePreview = useCallback(() => {
    setSamplePreviewActive((prev) => !prev)
  }, [])

  const hasCustomMetadata =
    metadata.age !== '' ||
    metadata.sex !== 'Unknown' ||
    metadata.viewPosition !== 'Unknown' ||
    metadata.projection !== 'Unknown'

  const hasSessionState = Boolean(
    selectedImage || validationError || hasCustomMetadata || analysisResult || analysisError,
  )

  const steps = [
    {
      num: '01',
      label: 'Radiograph Input',
      state: selectedImage ? 'done' : 'active',
    },
    {
      num: '02',
      label: 'Study Metadata',
      state: analysisResult
        ? 'done'
        : selectedImage || hasCustomMetadata
          ? 'active'
          : 'pending',
    },
    {
      num: '03',
      label: 'Model Scores & Grad-CAM',
      state: analysisResult
        ? 'done'
        : isAnalyzing
          ? 'active'
          : 'pending',
    },
  ]

  return (
    <div className="min-h-screen flex flex-col">
      <a
        href="#main-workspace"
        className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:px-4 focus:py-2 focus:rounded-lg focus:bg-cobalt focus:text-white focus:text-sm focus:font-semibold"
      >
        Skip to workspace
      </a>

      <Header
        apiStatus={apiStatus}
        apiConfigured={apiConfigured}
        apiBackbone={apiBackbone}
        onRetryHealth={runHealthCheck}
      />

      {/* Sub-header Case Progress Bar */}
      <div className="bg-panel border-b border-line">
        <div className="max-w-[1360px] mx-auto px-4 sm:px-6 lg:px-8 py-3.5 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div className="flex flex-col gap-0.5">
            <h2 className="text-base sm:text-lg font-semibold tracking-tight text-ink">
              Multimodal Radiograph Console
            </h2>
            <p className="text-xs sm:text-sm text-ink-soft">
              Pair a chest X-ray image with anonymous study metadata to inspect raw model
              scores and qualitative Grad-CAM attribution.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <ol
              aria-label="Workflow progress"
              className="flex flex-wrap items-center gap-2 text-xs"
            >
              {steps.map((step) => {
                const stepStyle =
                  step.state === 'done'
                    ? 'bg-mint-soft border-mint-border text-mint'
                    : step.state === 'active'
                      ? 'bg-cobalt-soft border-cobalt-border text-cobalt'
                      : 'bg-workspace border-line text-ink-soft'

                const numStyle =
                  step.state === 'done'
                    ? 'bg-mint text-white'
                    : step.state === 'active'
                      ? 'bg-cobalt text-white'
                      : 'bg-recessed text-ink-soft'

                return (
                  <li
                    key={step.num}
                    className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-lg border font-semibold ${stepStyle}`}
                  >
                    <span
                      className={`px-1.5 py-0.5 rounded text-[10px] font-mono font-bold ${numStyle}`}
                    >
                      {step.num}
                    </span>
                    <span>{step.label}</span>
                  </li>
                )
              })}
            </ol>

            {hasSessionState && (
              <button
                type="button"
                disabled={isAnalyzing}
                onClick={handleResetSession}
                className="px-3 py-1.5 rounded-lg text-xs font-semibold border border-line bg-white text-ink-soft hover:bg-workspace hover:text-ink disabled:opacity-50 transition-colors"
              >
                Reset session
              </button>
            )}
          </div>
        </div>
      </div>

      <main
        id="main-workspace"
        className="flex-1 w-full max-w-[1360px] mx-auto px-4 sm:px-6 lg:px-8 py-6 grid grid-cols-1 lg:grid-cols-12 gap-6 items-start"
      >
        <div className="lg:col-span-5">
          <ImageUploadCard
            selectedImage={selectedImage}
            validationError={validationError}
            metadata={metadata}
            metadataError={metadataError}
            apiStatus={apiStatus}
            isAnalyzing={isAnalyzing}
            onSelectFile={handleSelectFile}
            onRemoveImage={handleRemoveImage}
            onClearError={handleClearError}
            onMetadataChange={handleMetadataChange}
            onResetMetadata={handleResetMetadata}
            onAnalyze={handleAnalyze}
          />
        </div>

        <div className="lg:col-span-7 flex flex-col gap-6">
          <ResultsPanel
            selectedImage={selectedImage}
            metadata={metadata}
            apiStatus={apiStatus}
            apiDetail={apiDetail}
            apiConfigured={apiConfigured}
            trainingSummary={trainingSummary}
            isAnalyzing={isAnalyzing}
            analysisError={analysisError}
            analysisResult={analysisResult}
            samplePreviewActive={samplePreviewActive}
            onToggleSamplePreview={handleToggleSamplePreview}
            onRetryAnalysis={handleAnalyze}
            onRetryHealth={runHealthCheck}
          />

          <ExplainabilityPanel
            selectedImage={selectedImage}
            isAnalyzing={isAnalyzing}
            explanation={analysisResult?.explanation || null}
            samplePreviewActive={samplePreviewActive}
            hasRealResult={Boolean(analysisResult)}
          />
        </div>
      </main>

      <MethodologyFooter />
    </div>
  )
}
