import { useMemo, useRef, useState } from 'react'
import MapView from './MapView'
import { Icon } from './Icons'

/* The before-and-after answer.
 *
 * Everything rendered here comes from `result.comparison`, which the backend
 * assembles out of measured facts — this component formats, it never derives.
 * That matters for the table in particular: a "difference" column computed in
 * the browser would be a second, unverified source of numbers sitting next to
 * the audited ones.
 *
 * The four views of the imagery answer four different questions, which is why
 * they are tabs rather than one clever widget:
 *
 *   Swipe        — did this specific place change? (drag the divider over it)
 *   Side by side — what did the whole scene look like on each date?
 *   Change layer — where did it change? (the measured mask, not a judgement)
 *   Map          — where on Earth is this? (georeferenced pairs only)
 */

const DIRECTION_STYLE = {
  increase: { chip: 'text-signal-green', arrow: '▲', label: 'increase' },
  decrease: { chip: 'text-signal-red', arrow: '▼', label: 'decrease' },
  unchanged: { chip: 'text-ink-400', arrow: '–', label: 'no change' },
  'n/a': { chip: 'text-ink-400', arrow: '', label: '' },
}

function Scenario({ title, tone, date, points }) {
  return (
    <section
      className={`rounded-card border p-5 ${
        tone === 'before'
          ? 'border-signal-amber/30 bg-signal-amber/[0.05]'
          : 'border-orbit-200 bg-orbit-50/60'
      }`}
    >
      <div className="flex items-center gap-2">
        <span
          className={`text-micro font-semibold uppercase tracking-[0.13em] ${
            tone === 'before' ? 'text-signal-amber' : 'text-orbit-600'
          }`}
        >
          {title}
        </span>
        {date && <span className="mono text-micro text-ink-400">{date}</span>}
      </div>
      <ul className="mt-3 flex flex-col gap-1.5">
        {points.map((p, i) => (
          <li key={i} className="text-small leading-relaxed text-ink-700">
            {p}
          </li>
        ))}
      </ul>
    </section>
  )
}

/* A CSS swipe over the two rendered scenes.
 *
 * Both images are the same grid — the backend co-registers the pair onto a
 * common raster before anything is measured — so stacking them and clipping
 * the top one shows the same ground on both sides of the divider. If that were
 * not true the swipe would be a lie, which is exactly why the alignment is
 * done server-side rather than papered over here. */
function Swipe({ beforeUrl, afterUrl, beforeLabel, afterLabel }) {
  const [pos, setPos] = useState(50)
  const holder = useRef(null)

  const move = (clientX) => {
    const box = holder.current?.getBoundingClientRect()
    if (!box || !box.width) return
    setPos(Math.min(100, Math.max(0, ((clientX - box.left) / box.width) * 100)))
  }

  return (
    <div className="flex flex-col gap-3">
      <div
        ref={holder}
        onMouseMove={(e) => e.buttons === 1 && move(e.clientX)}
        onMouseDown={(e) => move(e.clientX)}
        onTouchMove={(e) => move(e.touches[0].clientX)}
        className="relative select-none overflow-hidden rounded-card border border-paper-300 bg-night-950"
        style={{ cursor: 'ew-resize' }}
      >
        <img src={beforeUrl} alt={beforeLabel} className="block w-full" draggable={false} />
        <img
          src={afterUrl}
          alt={afterLabel}
          draggable={false}
          className="absolute inset-0 block h-full w-full"
          style={{ clipPath: `inset(0 0 0 ${pos}%)` }}
        />
        <div
          className="pointer-events-none absolute inset-y-0 w-0.5 bg-white shadow-[0_0_0_1px_rgba(0,0,0,.35)]"
          style={{ left: `${pos}%` }}
        >
          <span className="absolute left-1/2 top-1/2 flex h-8 w-8 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-paper-300 bg-white text-ink-600 shadow-float">
            <Icon.layers size={14} />
          </span>
        </div>
        <span className="pointer-events-none absolute bottom-2 left-2 rounded bg-black/60 px-2 py-1 text-micro font-semibold text-white">
          Before
        </span>
        <span className="pointer-events-none absolute bottom-2 right-2 rounded bg-black/60 px-2 py-1 text-micro font-semibold text-white">
          After
        </span>
      </div>
      <input
        type="range"
        min="0"
        max="100"
        value={pos}
        onChange={(e) => setPos(Number(e.target.value))}
        aria-label="Before / after swipe position"
        className="h-1 w-full cursor-pointer appearance-none rounded-full bg-paper-300 accent-orbit-600"
      />
      <p className="text-center text-micro text-ink-400">
        Drag across the image — left of the divider is {beforeLabel}, right is {afterLabel}.
      </p>
    </div>
  )
}

function Fade({ beforeUrl, afterUrl }) {
  const [mix, setMix] = useState(100)
  return (
    <div className="flex flex-col gap-3">
      <div className="relative overflow-hidden rounded-card border border-paper-300 bg-night-950">
        <img src={beforeUrl} alt="Before" className="block w-full" draggable={false} />
        <img
          src={afterUrl}
          alt="After"
          draggable={false}
          className="absolute inset-0 block h-full w-full"
          style={{ opacity: mix / 100 }}
        />
      </div>
      <input
        type="range"
        min="0"
        max="100"
        value={mix}
        onChange={(e) => setMix(Number(e.target.value))}
        aria-label="Blend between before and after"
        className="h-1 w-full cursor-pointer appearance-none rounded-full bg-paper-300 accent-orbit-600"
      />
      <p className="text-center text-micro text-ink-400">
        Fade between the two dates — {100 - mix}% before, {mix}% after.
      </p>
    </div>
  )
}

export default function ComparisonPanel({ comparison, result }) {
  const [view, setView] = useState('swipe')

  const artifactsById = useMemo(() => {
    const m = new Map()
    for (const a of result?.artifacts || []) m.set(a.id, a)
    return m
  }, [result])

  const beforeArt = artifactsById.get(comparison.before_artifact_id)
  const afterArt = artifactsById.get(comparison.after_artifact_id)
  const changeArt = artifactsById.get(comparison.change_artifact_id)
  const magArt = artifactsById.get(comparison.magnitude_artifact_id)

  const hasPictures = Boolean(beforeArt?.url && afterArt?.url)

  const views = [
    hasPictures && { key: 'swipe', label: 'Swipe', icon: Icon.layers },
    hasPictures && { key: 'side', label: 'Side by side', icon: Icon.image },
    hasPictures && { key: 'fade', label: 'Overlay', icon: Icon.eye },
    changeArt?.url && { key: 'change', label: 'Changed areas', icon: Icon.spark },
    comparison.georeferenced && { key: 'map', label: 'On the map', icon: Icon.map },
  ].filter(Boolean)

  return (
    <div className="flex flex-col gap-7">
      {/* ---------------------------------------------- what was compared */}
      <section className="panel px-6 py-5">
        <div className="flex flex-wrap items-center gap-2.5">
          {comparison.focus && (
            <span className="chip-brand">
              <Icon.spark size={11} /> {comparison.focus}
            </span>
          )}
          <span className="chip-neutral">
            <Icon.layers size={11} /> Before / after comparison
          </span>
          {comparison.georeferenced ? (
            <span className="chip chip-ok">
              <Icon.check size={11} /> Co-registered on the map
            </span>
          ) : (
            <span className="chip-neutral">
              <Icon.info size={11} /> Pixel space — no map projection
            </span>
          )}
        </div>
        {comparison.order_basis && (
          <p className="mt-3 text-small leading-relaxed text-ink-500">
            <span className="font-semibold text-ink-700">
              {comparison.before_label}
            </span>{' '}
            was taken as the earlier scene and{' '}
            <span className="font-semibold text-ink-700">{comparison.after_label}</span> as
            the later one, from {comparison.order_basis}. If that is the wrong way round,
            swap them above and run it again — every change below would be reversed.
          </p>
        )}
      </section>

      {/* ---------------------------------------------- the two scenarios */}
      <div className="grid gap-5 lg:grid-cols-2">
        <Scenario
          title="Before scenario"
          tone="before"
          date={comparison.before_date}
          points={comparison.before_scenario}
        />
        <Scenario
          title="After scenario"
          tone="after"
          date={comparison.after_date}
          points={comparison.after_scenario}
        />
      </div>

      {/* ---------------------------------------------- what changed */}
      <section className="panel overflow-hidden">
        <div className="panel-head">
          <span className="panel-title">Detected differences</span>
        </div>
        <ul className="flex flex-col gap-2.5 px-6 py-5">
          {comparison.differences.map((d, i) => (
            <li key={i} className="flex items-start gap-2.5 text-base leading-relaxed text-ink-700">
              <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-orbit-500" />
              {d}
            </li>
          ))}
        </ul>
      </section>

      {/* ---------------------------------------------- the table */}
      {comparison.table.length > 0 && (
        <section className="panel overflow-hidden">
          <div className="panel-head">
            <span className="panel-title">Before vs after, by aspect</span>
            <span className="mono text-ink-400">{comparison.table.length} aspects</span>
          </div>
          <div className="table-wrap">
            <table className="dtable">
              <thead>
                <tr>
                  <th>Aspect / area</th>
                  <th>Before</th>
                  <th>After</th>
                  <th>Difference</th>
                </tr>
              </thead>
              <tbody>
                {comparison.table.map((row, i) => {
                  const d = DIRECTION_STYLE[row.direction] || DIRECTION_STYLE['n/a']
                  return (
                    <tr key={i}>
                      <td className="font-medium text-ink-800">{row.aspect}</td>
                      <td className="whitespace-nowrap num">{row.before}</td>
                      <td className="whitespace-nowrap num">{row.after}</td>
                      <td className={`whitespace-nowrap num ${d.chip}`}>
                        <span className="mr-1.5" aria-hidden="true">
                          {d.arrow}
                        </span>
                        {row.difference}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          <p className="border-t border-paper-200 px-6 py-3.5 text-tiny leading-relaxed text-ink-400">
            Every figure here was measured from the co-registered pixels of the two scenes
            and is traceable to a fact in the audit table below. Rows are ordered by what
            your question was about.
          </p>
        </section>
      )}

      {/* ---------------------------------------------- the pictures */}
      {views.length > 0 && (
        <section className="panel overflow-hidden">
          <div className="flex gap-1 overflow-x-auto border-b border-paper-300 px-5">
            {views.map((v) => (
              <button
                key={v.key}
                onClick={() => setView(v.key)}
                className={`tab ${view === v.key ? 'tab-active' : ''}`}
              >
                <span className="flex items-center gap-2">
                  <v.icon size={14} />
                  {v.label}
                </span>
              </button>
            ))}
          </div>
          <div className="bg-paper-50 p-6 lg:p-8">
            {view === 'swipe' && hasPictures && (
              <Swipe
                beforeUrl={beforeArt.url}
                afterUrl={afterArt.url}
                beforeLabel={comparison.before_label}
                afterLabel={comparison.after_label}
              />
            )}

            {view === 'fade' && hasPictures && (
              <Fade beforeUrl={beforeArt.url} afterUrl={afterArt.url} />
            )}

            {view === 'side' && hasPictures && (
              <div className="grid gap-5 sm:grid-cols-2">
                {[
                  [beforeArt, 'Before', comparison.before_date],
                  [afterArt, 'After', comparison.after_date],
                ].map(([art, label, date]) => (
                  <figure key={label} className="flex flex-col gap-2">
                    <img
                      src={art.url}
                      alt={art.title}
                      className="w-full rounded-card border border-paper-300 bg-night-950"
                    />
                    <figcaption className="text-small text-ink-500">
                      <span className="font-semibold text-ink-800">{label}</span>
                      {date ? ` · ${date}` : ''} — {art.title}
                    </figcaption>
                  </figure>
                ))}
              </div>
            )}

            {view === 'change' && changeArt?.url && (
              <div className="flex flex-col gap-5">
                <div className="grid gap-5 sm:grid-cols-2">
                  <figure className="flex flex-col gap-2">
                    <img
                      src={changeArt.url}
                      alt={changeArt.title}
                      className="w-full rounded-card border border-paper-300 bg-night-950"
                    />
                    <figcaption className="text-small text-ink-500">
                      {changeArt.description || changeArt.title}
                    </figcaption>
                  </figure>
                  {magArt?.url && (
                    <figure className="flex flex-col gap-2">
                      <img
                        src={magArt.url}
                        alt={magArt.title}
                        className="w-full rounded-card border border-paper-300 bg-night-950"
                      />
                      <figcaption className="text-small text-ink-500">
                        {magArt.description || magArt.title}
                      </figcaption>
                    </figure>
                  )}
                </div>
                {changeArt.legend?.length > 0 && (
                  <div className="flex flex-wrap gap-3">
                    {changeArt.legend.map((l, i) => (
                      <span key={i} className="flex items-center gap-2 text-small text-ink-600">
                        <span
                          className="h-3 w-3 rounded-sm border border-paper-400"
                          style={{ background: l.color }}
                        />
                        {l.label}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            )}

            {view === 'map' && comparison.georeferenced && (
              <MapView
                artifacts={result.artifacts}
                bbox={comparison.bbox}
                height={520}
              />
            )}
          </div>
        </section>
      )}

      {/* ---------------------------------------------- caveats */}
      {comparison.caveats?.length > 0 && (
        <section className="rounded-card border border-signal-amber/30 bg-signal-amber/[0.05] px-6 py-5">
          <div className="text-micro font-semibold uppercase tracking-[0.13em] text-signal-amber">
            What this comparison cannot tell you
          </div>
          <ul className="mt-3 flex flex-col gap-2">
            {comparison.caveats.map((c, i) => (
              <li key={i} className="text-small leading-relaxed text-ink-600">
                {c}
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  )
}
