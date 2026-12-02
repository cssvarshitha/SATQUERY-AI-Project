import { Icon } from './Icons'

/* The answer, for a reader rather than an auditor.
 *
 * Everything here comes from `result.plain`, which the backend builds from the
 * facts it measured. This component adds no data of its own; it only decides
 * what gets emphasis and how much air each part is given.
 *
 * The layout follows one rule: the reading order is fixed, and each step gets
 * enough room that a person can stop after any one of them and still have an
 * answer. Question → what we understood → what we found. The specialist detail
 * lives elsewhere on the page, deliberately below the fold. */

function Block({ children, className = '' }) {
  return <div className={`px-7 py-7 lg:px-9 ${className}`}>{children}</div>
}

function SectionLabel({ icon: I, children, tone = 'text-ink-400' }) {
  return (
    <div className={`mb-4 flex items-center gap-2.5 ${tone}`}>
      {I && <I size={14} />}
      <h3 className="text-micro font-bold uppercase tracking-[0.14em]">{children}</h3>
    </div>
  )
}

function Points({ items, marker = 'bg-orbit-500', size = 'text-base' }) {
  if (!items?.length) return null
  return (
    <ul className="flex flex-col gap-3.5">
      {items.map((p, i) => (
        <li key={i} className="flex items-start gap-3.5">
          <span className={`mt-[0.62em] h-1.5 w-1.5 shrink-0 rounded-full ${marker}`} />
          <span className={`min-w-0 leading-relaxed text-ink-700 ${size}`}>{p}</span>
        </li>
      ))}
    </ul>
  )
}

/* ------------------------------------------------------- 1. the question */
export function QueryEcho({ query, confidence, durationMs }) {
  if (!query) return null
  return (
    <section className="panel overflow-hidden">
      <Block className="!py-6">
        <SectionLabel icon={Icon.help}>Your question</SectionLabel>
        <p className="font-display text-h4 leading-snug text-ink-900">“{query}”</p>
        {(confidence != null || durationMs != null) && (
          <div className="mt-4 flex flex-wrap items-center gap-2.5">
            {confidence != null && (
              <span className="chip-neutral">
                <Icon.shield size={11} /> {Math.round(confidence * 100)}% confidence
              </span>
            )}
            {durationMs != null && (
              <span className="chip-neutral">
                <Icon.clock size={11} /> answered in {(durationMs / 1000).toFixed(1)}s
              </span>
            )}
          </div>
        )}
      </Block>
    </section>
  )
}

/* ------------------------------------- 2. what the system understood */
export function Understanding({ plain }) {
  if (!plain?.understood?.length && !plain?.what_we_did?.length) return null
  return (
    <section className="panel overflow-hidden">
      <div className="grid divide-y divide-paper-200 md:grid-cols-2 md:divide-x md:divide-y-0">
        {plain.understood?.length > 0 && (
          <Block>
            <SectionLabel icon={Icon.spark} tone="text-orbit-600">
              What SatQuery AI understood
            </SectionLabel>
            <Points items={plain.understood} marker="bg-orbit-500" />
            <p className="mt-5 border-t border-paper-200 pt-4 text-small leading-relaxed text-ink-400">
              Read this first. If any of it is wrong, the numbers below answer a
              different question from the one you meant.
            </p>
          </Block>
        )}
        {plain.what_we_did?.length > 0 && (
          <Block>
            <SectionLabel icon={Icon.cpu} tone="text-signal-violet">
              What it did
            </SectionLabel>
            <Points items={plain.what_we_did} marker="bg-signal-violet" />
          </Block>
        )}
      </div>
    </section>
  )
}

/* ------------------------------------------------- 3. the findings */
export function KeyFindings({ plain, status }) {
  if (!plain) return null
  const findings = plain.key_findings || []
  const ok = status === 'ok'

  return (
    <section className="panel overflow-hidden">
      <Block className="!pb-6">
        <SectionLabel icon={Icon.spark} tone={ok ? 'text-signal-green' : 'text-signal-amber'}>
          The answer
        </SectionLabel>
        <p className="font-display text-h3 font-semibold leading-snug text-ink-900">
          {plain.headline}
        </p>
      </Block>

      {findings.length > 0 && (
        <div className="border-t border-paper-200">
          <Block>
            <SectionLabel icon={Icon.chart}>Key points</SectionLabel>
            <Points items={findings} marker="bg-signal-green" size="text-lead" />
          </Block>
        </div>
      )}

      {plain.how_we_know && (
        <div className="border-t border-paper-200 bg-paper-50">
          <Block className="!py-5">
            <div className="flex items-start gap-3.5">
              <span className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-white text-ink-500 ring-1 ring-paper-300">
                <Icon.eye size={14} />
              </span>
              <div className="min-w-0">
                <div className="text-micro font-bold uppercase tracking-[0.14em] text-ink-400">
                  How it worked this out
                </div>
                <p className="mt-1.5 text-base leading-relaxed text-ink-600">
                  {plain.how_we_know}
                </p>
              </div>
            </div>
          </Block>
        </div>
      )}

      {plain.limits?.length > 0 && (
        <div className="border-t border-signal-amber/25 bg-signal-amber/[0.05]">
          <Block className="!py-5">
            <SectionLabel icon={Icon.alert} tone="text-signal-amber">
              What this cannot tell you
            </SectionLabel>
            <Points items={plain.limits} marker="bg-signal-amber" size="text-base" />
          </Block>
        </div>
      )}
    </section>
  )
}

/* ------------------------------------------ 6. technical details */
export function TechnicalDetails({ plain, open, onToggle, children, counts }) {
  const lines = plain?.technical_details || []
  if (!lines.length && !children) return null
  return (
    <section className="panel overflow-hidden">
      <button
        onClick={onToggle}
        aria-expanded={open}
        className="flex w-full items-center gap-4 px-7 py-6 text-left transition-colors hover:bg-paper-50 lg:px-9"
      >
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-paper-200 text-ink-500">
          <Icon.list size={16} />
        </span>
        <span className="min-w-0 flex-1">
          <span className="block text-base font-semibold text-ink-800">
            Technical details
          </span>
          <span className="mt-1 block text-small text-ink-400">
            {open ? 'Hide' : 'Show'} the thresholds, bands, audit trail and every
            pipeline step
            {counts ? ` · ${counts}` : ''}
          </span>
        </span>
        <Icon.chevron
          size={17}
          className={`shrink-0 text-ink-300 transition-transform ${open ? 'rotate-90' : ''}`}
        />
      </button>

      {open && (
        <div className="animate-fadeIn border-t border-paper-200">
          {lines.length > 0 && (
            <Block className="bg-paper-50 !py-6">
              <ul className="flex flex-col gap-2.5">
                {lines.map((t, i) => (
                  <li
                    key={i}
                    className="mono break-words border-l-2 border-paper-300 pl-4 text-tiny leading-relaxed text-ink-500"
                  >
                    {t}
                  </li>
                ))}
              </ul>
            </Block>
          )}
          {children}
        </div>
      )}
    </section>
  )
}
