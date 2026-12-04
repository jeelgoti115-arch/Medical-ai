export default function MethodologyFooter() {
  const notes = [
    {
      index: '01',
      title: 'Research & education only',
      copy: 'This prototype is intended solely for academic interface and ML workflow exploration. It is not a medical device and must not be used for clinical diagnosis, triage, or treatment decisions.',
    },
    {
      index: '02',
      title: 'Multimodal MVP scope',
      copy: 'Pairs PNG/JPG chest radiographs with non-identifying tabular study metadata (Age, Sex, Frontal/Lateral view, AP/PA projection) matching the CheXpert dataset schema. DICOM and free-text notes are not supported.',
    },
    {
      index: '03',
      title: 'Scores & privacy boundaries',
      copy: 'Outputs are reported as raw model scores unless calibrated probabilities are explicitly validated. Do not upload images containing visible patient identifiers or enter names, IDs, or dates of birth.',
    },
  ]

  return (
    <footer
      className="bg-ivory border-t border-hairline mt-auto"
      aria-labelledby="methodology-heading"
    >
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 flex flex-col gap-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2
            id="methodology-heading"
            className="text-xs font-mono font-semibold uppercase tracking-wider text-aubergine"
          >
            Methodology, scope &amp; known limitations
          </h2>
          <span className="text-xs text-ink-muted">
            Academic prototype · Image + Tabular metadata
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {notes.map((item) => (
            <article
              key={item.index}
              className="rounded-xl bg-white border border-hairline p-4 flex flex-col gap-2"
            >
              <div className="flex items-center gap-2">
                <span className="font-mono text-[11px] font-semibold px-1.5 py-0.5 rounded bg-aubergine-soft text-aubergine">
                  {item.index}
                </span>
                <h3 className="text-sm font-semibold text-ink">{item.title}</h3>
              </div>
              <p className="text-xs sm:text-sm text-ink-muted leading-relaxed">
                {item.copy}
              </p>
            </article>
          ))}
        </div>

        <p className="text-xs text-ink-muted pt-3 border-t border-hairline">
          Multimodal Medical AI Decision Support System · Research prototype · No patient
          names, IDs, or dates of birth are collected or stored.
        </p>
      </div>
    </footer>
  )
}
