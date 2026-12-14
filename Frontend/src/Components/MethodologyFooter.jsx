export default function MethodologyFooter() {
  const notes = [
    {
      index: '01',
      title: 'Research & education only',
      copy: 'Intended solely for academic interface and ML workflow exploration. Not a medical device; must not be used for clinical diagnosis, triage, or treatment decisions.',
    },
    {
      index: '02',
      title: 'Multimodal MVP scope',
      copy: 'Pairs PNG/JPG chest radiographs with non-identifying tabular study metadata (Age, Sex, Frontal/Lateral view, AP/PA projection) matching the CheXpert schema. DICOM and free-text notes are excluded.',
    },
    {
      index: '03',
      title: 'Scores & privacy boundaries',
      copy: 'Outputs are raw model scores unless calibrated probabilities are explicitly validated. Do not upload images containing visible patient identifiers or enter names, IDs, or dates of birth.',
    },
  ]

  return (
    <footer
      className="bg-panel border-t border-line mt-auto"
      aria-labelledby="methodology-heading"
    >
      <div className="max-w-[1360px] mx-auto px-4 sm:px-6 lg:px-8 py-7 flex flex-col gap-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2
            id="methodology-heading"
            className="text-xs font-mono font-semibold uppercase tracking-wider text-cobalt"
          >
            Methodology, scope &amp; known limitations
          </h2>
          <span className="text-xs text-ink-soft">
            Academic prototype · Image + Tabular metadata
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {notes.map((item) => (
            <article
              key={item.index}
              className="rounded-xl bg-workspace/70 border border-line p-4 flex flex-col gap-1.5"
            >
              <div className="flex items-center gap-2">
                <span className="font-mono text-[11px] font-bold px-1.5 py-0.5 rounded bg-cobalt-soft text-cobalt">
                  {item.index}
                </span>
                <h3 className="text-sm font-semibold text-ink">{item.title}</h3>
              </div>
              <p className="text-xs sm:text-sm text-ink-soft leading-relaxed">
                {item.copy}
              </p>
            </article>
          ))}
        </div>

        <p className="text-xs text-ink-soft pt-3 border-t border-line">
          Multimodal Medical AI Decision Support System · Research prototype · No patient
          names, IDs, or dates of birth are collected or stored.
        </p>
      </div>
    </footer>
  )
}
