import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, downloadReportPdf, streamQuery } from '../lib/api'
import { useAuth } from '../lib/auth.jsx'
import { downloadJSON } from '../lib/format'
import { Icon } from '../components/Icons'
import { Logo } from '../components/Brand'
import Globe from '../components/Globe'
import Pipeline from '../components/Pipeline'
import QuerySummary from '../components/QuerySummary'
import ReferenceDrawer from '../components/ReferenceDrawer'
import SuggestedQueries from '../components/SuggestedQueries'
import ComparisonPanel from '../components/ComparisonPanel'
import {
  ChartsPanel,
  Empty,
  GroundingPanel,
  MapPanel,
  TablesPanel,
  TracePanel,
  VisualGroundingPanel,
} from '../components/Panels'
import {
  KeyFindings,
  QueryEcho,
  TechnicalDetails,
  Understanding,
} from '../components/PlainResult'

/* The workspace.
 *
 * One question drives the layout: what is the user doing right now?
 *
 *   Nothing yet  → the question box owns the screen. Everything reference-ish
 *                  (registry, sensor catalogue, place list, status detail) is
 *                  one click away in a drawer instead of stacked down the side.
 *   Running      → the pipeline, honestly timed, and nothing else.
 *   Finished     → a fixed reading order: how the query was read → what was
 *                  done → what was found → the map → the supporting detail.
 *
 * Nothing was dropped in the reorganisation. Every panel that existed still
 * exists; the difference is that they are no longer all on screen at once. */

/* Two tab groups, split by who is reading.
 *
 * The charts and the data table answer "what did it find" and stay in the main
 * flow. The grounding audit and the execution trace answer "can I check this",
 * which is a different question asked by a different person at a different
 * time, so they live inside Technical details. Mixing them was what made the
 * old single tab strip feel like a control panel rather than an answer. */
const VISUAL_TABS = [
  { key: 'charts', label: 'Charts', icon: Icon.chart },
  { key: 'tables', label: 'Data table', icon: Icon.table },
]

const AUDIT_TABS = [
  { key: 'summary', label: 'Full summary', icon: Icon.list },
  { key: 'tables', label: 'Every measurement', icon: Icon.table },
  { key: 'grounding', label: 'Verification', icon: Icon.shield },
  { key: 'trace', label: 'Pipeline trace', icon: Icon.cpu },
]

/* -------------------------------------------------------------- user menu */
function UserMenu() {
  const { user, logout } = useAuth()
  const [open, setOpen] = useState(false)
  const ref = useRef(null)

  useEffect(() => {
    if (!open) return
    const onDown = (e) => {
      if (!ref.current?.contains(e.target)) setOpen(false)
    }
    const onKey = (e) => e.key === 'Escape' && setOpen(false)
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  const name = user?.display_name || user?.username || 'Analyst'
  const initials = name
    .split(/\s+/)
    .slice(0, 2)
    .map((w) => w[0]?.toUpperCase())
    .join('')

  return (
    <div className="relative" ref={ref}>
      <button
        onClick={() => setOpen((v) => !v)}
        className="flex items-center gap-2.5 rounded-pill border border-paper-300 bg-white py-1 pl-1 pr-3.5 transition-colors hover:border-ink-200 hover:bg-paper-100"
        aria-haspopup="menu"
        aria-expanded={open}
      >
        <span className="flex h-8 w-8 items-center justify-center rounded-full bg-orbit-600 text-tiny font-bold text-white">
          {initials || 'A'}
        </span>
        <span className="hidden max-w-[9rem] truncate text-small font-semibold text-ink-700 sm:block">
          {name}
        </span>
        <Icon.chevron
          size={13}
          className={`hidden text-ink-400 transition-transform sm:block ${open ? 'rotate-90' : ''}`}
        />
      </button>

      {open && (
        <div
          role="menu"
          className="animate-fadeIn absolute right-0 z-50 mt-2 w-64 overflow-hidden rounded-card border border-paper-300 bg-white shadow-float"
        >
          <div className="border-b border-paper-200 px-5 py-4">
            <div className="text-small font-semibold text-ink-900">{name}</div>
            <div className="mono mt-1 text-ink-400">{user?.username}</div>
            {user?.organisation && (
              <div className="mt-1.5 text-tiny text-ink-500">{user.organisation}</div>
            )}
          </div>
          <Link
            to="/"
            className="flex items-center gap-2.5 px-5 py-3.5 text-small text-ink-600 transition-colors hover:bg-paper-100 hover:text-ink-900"
          >
            <Icon.grid size={14} /> Back to homepage
          </Link>
          <a
            href="/docs"
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-2.5 px-5 py-3.5 text-small text-ink-600 transition-colors hover:bg-paper-100 hover:text-ink-900"
          >
            <Icon.link size={14} /> API documentation
          </a>
          <button
            onClick={logout}
            className="flex w-full items-center gap-2.5 border-t border-paper-200 px-5 py-3.5 text-left text-small font-semibold text-signal-red transition-colors hover:bg-signal-red/[0.06]"
          >
            <Icon.x size={14} /> Sign out
          </button>
        </div>
      )}
    </div>
  )
}

/* --------------------------------------------------------- reading section */
function Step({ n, title, sub, children, id }) {
  return (
    <section id={id} className="scroll-mt-24">
      <div className="mb-4 flex items-baseline gap-3.5">
        <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-ink-900 font-mono text-tiny font-bold text-white">
          {n}
        </span>
        <div className="min-w-0">
          <h2 className="text-h4 text-ink-900">{title}</h2>
          {sub && <p className="mt-1 text-base text-ink-400">{sub}</p>}
        </div>
      </div>
      {children}
    </section>
  )
}

/* ------------------------------------------------------------------ page */
export default function Console() {
  const { user } = useAuth()

  const [query, setQuery] = useState('')
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [notice, setNotice] = useState(null)
  const [tab, setTab] = useState('charts')
  const [auditTab, setAuditTab] = useState('summary')
  const [detailOpen, setDetailOpen] = useState(false)
  const [pdfBusy, setPdfBusy] = useState(false)
  const [pdfError, setPdfError] = useState(null)
  const [stages, setStages] = useState({})
  const [liveTools, setLiveTools] = useState([])
  const [history, setHistory] = useState([])

  const [health, setHealth] = useState(null)
  const [samples, setSamples] = useState([])
  const [registry, setRegistry] = useState(null)
  const [catalog, setCatalog] = useState(null)
  const [scenes, setScenes] = useState([])
  const [activeScene, setActiveScene] = useState(null)
  /* Attached imagery.
   *
   * A list rather than a single slot, because two images is a first-class
   * request (before + after) rather than an edge case, and because a rejected
   * file has to stay visible beside the accepted ones — telling someone "your
   * upload failed" without saying which of the three files failed is not an
   * error message, it is a puzzle. Each entry carries its own validation
   * verdict; `valid: false` entries are shown and never sent for analysis. */
  const [attached, setAttached] = useState([])
  /* Which of the two images is the earlier one. The backend infers this from
   * acquisition dates, then filenames, then upload order — but when it has to
   * fall back to upload order it says so, and this is the control that lets
   * the user correct it. Getting it backwards inverts every reported change. */
  const [orderSwapped, setOrderSwapped] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [uploadError, setUploadError] = useState(null)
  const [menuOpen, setMenuOpen] = useState(false)
  const [drawerOpen, setDrawerOpen] = useState(false)

  // Where the globe is looking. Resolved live while typing so the planet
  // turns towards the area before any analysis starts.
  const [located, setLocated] = useState(null)

  /* The valid attachments, in the order the analysis will use them. */
  const usable = useMemo(() => {
    const list = attached.filter((a) => a.valid)
    return orderSwapped && list.length >= 2 ? [list[1], list[0], ...list.slice(2)] : list
  }, [attached, orderSwapped])
  const isPair = usable.length >= 2
  const rejected = useMemo(() => attached.filter((a) => !a.valid), [attached])

  const abortRef = useRef(null)
  const inputRef = useRef(null)
  const resultsRef = useRef(null)
  const menuRef = useRef(null)
  const fileInputRef = useRef(null)

  /* ---- bootstrap ---- */
  useEffect(() => {
    ;(async () => {
      const settle = async (fn, set) => {
        try {
          set(await fn())
        } catch {
          /* a missing panel must not block the console */
        }
      }
      await Promise.all([
        settle(api.health, setHealth),
        settle(async () => (await api.samples()).samples, setSamples),
        settle(api.registry, setRegistry),
        settle(api.catalog, setCatalog),
        settle(async () => (await api.scenes()).scenes, setScenes),
      ])
    })()
  }, [])

  /* ---- resolve the place while the question is being typed ----
     Debounced, cancellable, and it uses the same resolver the pipeline uses,
     so the globe can never point somewhere the analysis disagrees with. */
  useEffect(() => {
    const text = query.trim()
    if (text.length < 3 || result) return undefined
    let cancelled = false
    const t = setTimeout(async () => {
      try {
        const r = await api.locate(text)
        if (!cancelled) setLocated(r.resolved ? r : null)
      } catch {
        /* the globe simply keeps spinning */
      }
    }, 550)
    return () => {
      cancelled = true
      clearTimeout(t)
    }
  }, [query, result])

  const refreshScenes = useCallback(async () => {
    try {
      setScenes((await api.scenes()).scenes)
    } catch {
      /* non-fatal */
    }
  }, [])

  /* ---- run a query ---- */
  const run = useCallback(
    async (text, sceneOverride) => {
      const q = (text ?? query).trim()
      // `sceneOverride === null` is an explicit "use archive imagery", which is
      // different from "not specified" — so it is honoured rather than filled
      // in from the current attachments.
      const explicit = sceneOverride !== undefined
      const ids = explicit
        ? [sceneOverride].filter(Boolean)
        : usable.map((a) => a.sceneId)
      if (busy) return
      // A scene on its own is a complete request; the backend substitutes the
      // "describe this" question so nobody has to type one. Two scenes on
      // their own are a request to compare them.
      if (!q && !ids.length) return
      if (text !== undefined && typeof text === 'string') setQuery(q)
      setBusy(true)
      setError(null)
      setNotice(null)
      setResult(null)
      setDetailOpen(false)
      setStages({ parse: { started: true } })
      setLiveTools([])

      abortRef.current?.abort()
      const ctrl = new AbortController()
      abortRef.current = ctrl

      const body = { query: q }
      if (ids.length === 1) {
        body.scene_id = ids[0]
      } else if (ids.length > 1) {
        // Both the list and the explicit pinning are sent. The list preserves
        // the order shown in the UI; the pinning states it outright so the
        // backend never has to guess from upload order.
        body.scene_ids = ids
        body.before_scene_id = ids[0]
        body.after_scene_id = ids[1]
      }

      try {
        const { result: res } = await streamQuery(
          body,
          (msg) => {
            if (msg.event === 'notice') {
              setNotice(msg.message)
              return
            }
            if (msg.event === 'stage') {
              setStages((s) => ({
                ...s,
                [msg.stage]: { status: msg.status, ms: msg.detail?.duration_ms },
              }))
              // As soon as the plan exists we know the real AOI, so the globe
              // stops guessing from the raw text and uses the resolved box.
              if (msg.stage === 'parse' && msg.plan?.bbox) {
                const [w, s2, e, n] = msg.plan.bbox
                setLocated({
                  resolved: true,
                  place: {
                    name: msg.plan.aoi_name || 'Area of interest',
                    center: [(w + e) / 2, (s2 + n) / 2],
                    bbox: msg.plan.bbox,
                  },
                  event: msg.plan.event,
                })
              }
            }
            if (msg.event === 'tool') {
              setStages((s) => ({ ...s, execute: { status: 'active' } }))
              setLiveTools((t) => [
                ...t,
                {
                  tool: msg.tool,
                  status: msg.status,
                  ms: msg.detail?.duration_ms,
                  message: msg.detail?.message,
                },
              ])
            }
            if (msg.event === 'error') setError(msg.message)
          },
          ctrl.signal
        )

        if (res) {
          setResult(res)
          setStages((s) => ({ ...s, execute: { status: 'ok' } }))
          setLiveTools(
            (res.execution_trace || [])
              .filter(
                (c) =>
                  ![
                    'nlu_parser',
                    'plan_validator',
                    'data_acquisition',
                    'tool_selector',
                    'grounding_verifier',
                  ].includes(c.tool)
              )
              .map((c) => ({
                tool: c.tool,
                status: c.status,
                ms: c.duration_ms,
                message: c.message,
              }))
          )
          setHistory((h) =>
            [{ q: res.query, status: res.status, at: Date.now() }, ...h].slice(0, 12)
          )
          setTab(
            res.artifacts?.some((a) => a.kind === 'chart' || a.kind === 'histogram')
              ? 'charts'
              : 'tables'
          )
          setAuditTab('summary')
        }
      } catch (err) {
        if (err.name !== 'AbortError') setError(err.message || String(err))
      } finally {
        setBusy(false)
      }
    },
    [query, busy, usable]
  )

  useEffect(() => {
    const onKey = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
        e.preventDefault()
        inputRef.current?.focus()
        inputRef.current?.select()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  useEffect(() => {
    if (!menuOpen) return
    const onDown = (e) => {
      if (!menuRef.current?.contains(e.target)) setMenuOpen(false)
    }
    const onKey = (e) => e.key === 'Escape' && setMenuOpen(false)
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [menuOpen])

  // Bring the answer into view once it lands, so a long result does not open
  // below the fold with no sign that anything happened.
  useEffect(() => {
    if (result) resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }, [result])

  /* Turn one backend upload row into an attachment entry. */
  function toAttachment(row, fallbackName) {
    const s = row.scene
    const meta = s?.metadata || {}
    return {
      sceneId: s?.scene_id,
      filename: s?.name || row.filename || fallbackName,
      thumbnail: row.thumbnail,
      width: s?.width,
      height: s?.height,
      geo: s?.spatial_reference === 'georeferenced',
      crs: meta.crs,
      valid: Boolean(row.ok),
      validation: row.validation,
      error: row.error,
    }
  }

  async function handleUploadFiles(fileList) {
    const files = Array.from(fileList || []).filter(Boolean)
    if (!files.length) return
    setUploading(true)
    setUploadError(null)
    try {
      let rows
      if (files.length === 1) {
        // The single-file endpoint is unchanged and still the one a lone
        // upload goes through, so nothing about the existing path moves.
        const res = await api.upload(files[0])
        rows = [{ ...res, ok: res.validation ? res.validation.valid : true }]
      } else {
        rows = (await api.uploadMany(files)).results
      }
      await refreshScenes()

      const next = rows.map((r, i) => toAttachment(r, files[i]?.name))
      setAttached((prev) => {
        const merged = [...prev]
        for (const a of next) {
          if (!a.sceneId) continue
          if (!merged.some((m) => m.sceneId === a.sceneId)) merged.push(a)
        }
        return merged.slice(0, 6)
      })
      const firstValid = next.find((a) => a.valid)
      if (firstValid) setActiveScene(firstValid.sceneId)

      const bad = rows.filter((r) => !r.ok)
      if (bad.length && bad.length === rows.length) {
        setUploadError(
          bad.length === 1
            ? bad[0].error
            : `None of the ${bad.length} files are usable satellite imagery. See each one below.`
        )
      }
    } catch (err) {
      setUploadError(err.message || 'The upload failed.')
    } finally {
      setUploading(false)
    }
  }

  function handleSelectScene(s) {
    setActiveScene(s.scene_id)
    setAttached((prev) =>
      prev.some((a) => a.sceneId === s.scene_id)
        ? prev
        : [
            ...prev,
            {
              sceneId: s.scene_id,
              filename: s.filename || s.name,
              thumbnail: null,
              width: s.width,
              height: s.height,
              geo: !!s.bbox,
              // A scene already on disk was validated when it was ingested;
              // the controller re-checks it before any tool runs either way.
              valid: s.validation ? s.validation.valid !== false : true,
              validation: s.validation,
            },
          ]
    )
    setMenuOpen(false)
  }

  function handleRemoveOne(sceneId) {
    setAttached((prev) => {
      const next = prev.filter((a) => a.sceneId !== sceneId)
      if (activeScene === sceneId) {
        const v = next.find((a) => a.valid)
        setActiveScene(v ? v.sceneId : null)
      }
      if (next.filter((a) => a.valid).length < 2) setOrderSwapped(false)
      return next
    })
    setUploadError(null)
  }

  function handleRemoveAttachment() {
    setAttached([])
    setActiveScene(null)
    setOrderSwapped(false)
    setUploadError(null)
  }

  function reset() {
    setResult(null)
    setError(null)
    setNotice(null)
    setStages({})
    setLiveTools([])
    setQuery('')
    handleRemoveAttachment()
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const status = result?.status
  const plain = result?.plain || null
  const firstName = (user?.display_name || user?.username || '').split(/\s+/)[0]

  const hasUploadedImage = Boolean(
    attached.length ||
      activeScene ||
      (result?.provenance && result.provenance.some((p) => p.origin === 'user_upload'))
  )

  /* The before/after card, when the run produced one. */
  const comparison = status === 'ok' ? result?.comparison || null : null

  // Visual grounding artifact = annotated image from open_vocabulary_grounder
  const visualGroundingArtifact = useMemo(
    () => (result?.artifacts || []).find((a) => a.kind === 'visual_grounding') || null,
    [result]
  )

  const showVisualGrounding = Boolean(visualGroundingArtifact && status === 'ok')
  const showMap = !hasUploadedImage && !showVisualGrounding && status === 'ok'

  const mapArtifacts = useMemo(
    () =>
      (result?.artifacts || []).filter(
        (a) => a.kind === 'image_overlay' || a.kind === 'boxes'
      ),
    [result]
  )
  const detailCounts = useMemo(() => {
    const a = result?.artifacts || []
    return {
      charts: a.filter((x) => x.kind === 'chart' || x.kind === 'histogram').length,
      tables: a.filter((x) => x.kind === 'table').length,
      summary: result?.summary?.length ?? 0,
      grounding: result?.grounding?.claims_checked ?? 0,
      trace: result?.execution_trace?.length ?? 0,
    }
  }, [result])

  /* The numbering has to survive sections that are legitimately absent - a
     text-only query has no uploaded image, and a statistics-only result has no
     charts - so it is counted rather than hard-coded. */
  const detailStepNumber = useMemo(() => {
    let n = 3
    if (comparison) n += 1
    if (showVisualGrounding || showMap) n += 1
    if (status === 'ok' && (detailCounts.charts > 0 || detailCounts.tables > 0)) n += 1
    return n + 1
  }, [comparison, showVisualGrounding, showMap, status, detailCounts])

  /* The picture/chart steps shift down by one when a comparison card is
     present, so the numbering stays continuous rather than repeating "4". */
  const pictureStep = comparison ? 5 : 4
  const chartStep = pictureStep + (showVisualGrounding || showMap ? 1 : 0)

  const handleDownloadPdf = useCallback(async () => {
    if (!result || pdfBusy) return
    setPdfBusy(true)
    setPdfError(null)
    try {
      await downloadReportPdf(result)
    } catch (err) {
      setPdfError(
        (err?.message || 'The PDF could not be built.') +
          ' You can still download the raw data below.'
      )
    } finally {
      setPdfBusy(false)
    }
  }, [result, pdfBusy])

  // The globe follows the place only when the analysis will actually go there.
  // With a scene attached the pixels are the subject, so pointing the planet at
  // a word from the sentence would be a confident answer to the wrong question.
  const focus = usable.length ? null : located?.place?.center || null

  return (
    <div className="min-h-screen bg-paper-100 bg-paper-wash">
      {/* ============================ header ============================ */}
      <header className="sticky top-0 z-30 border-b border-paper-300 bg-white/85 backdrop-blur">
        <div className="mx-auto flex max-w-[1320px] items-center gap-4 px-6 py-3.5 lg:px-10">
          <Link to="/" className="flex min-w-0 items-center gap-3 rounded-lg">
            <Logo size={34} />
            <span className="min-w-0 leading-none">
              <span className="block truncate font-display text-h5 font-bold tracking-tight text-ink-900">
                SatQuery&nbsp;AI
              </span>
              <span className="mt-1 hidden truncate text-micro font-medium text-ink-400 sm:block">
                Satellite Intelligence Workspace
              </span>
            </span>
          </Link>

          <div className="ml-auto flex items-center gap-2.5">
            <span
              className={`chip hidden md:inline-flex ${health ? 'chip-ok' : 'chip-bad'}`}
              title={health ? 'Backend reachable' : 'Backend unreachable'}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  health ? 'animate-pulseSoft bg-signal-green' : 'bg-signal-red'
                }`}
              />
              {health ? 'Systems nominal' : 'Backend offline'}
            </span>
            <button
              onClick={() => setDrawerOpen(true)}
              className="btn-secondary !py-2"
              title="Model registry, sensors and system status"
            >
              <Icon.cpu size={14} />
              <span className="hidden sm:inline">Reference</span>
            </button>
            <UserMenu />
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1320px] px-6 pb-24 lg:px-10">
        {/* ======================= 1. the question ======================= */}
        <section className="relative overflow-hidden pt-12 lg:pt-16">
          {/* The globe. Atmosphere until a place is recognised, at which point
              it becomes the confirmation that the location was understood.
              Deliberately faint and edge-faded: it must never compete with the
              question box for attention, and it sits behind the content in the
              stacking order so it can never intercept a click. Hidden below
              xl, where there is no room for it beside the text. */}
          <div
            className="pointer-events-none absolute -right-20 top-4 hidden opacity-[0.38] xl:block"
            style={{
              maskImage: 'radial-gradient(circle at 50% 50%, #000 55%, transparent 78%)',
              WebkitMaskImage: 'radial-gradient(circle at 50% 50%, #000 55%, transparent 78%)',
            }}
            aria-hidden="true"
          >
            <Globe size={400} focus={focus} />
          </div>

          <div className="relative max-w-3xl">
            <p className="eyebrow">
              <span className="h-1 w-1 rounded-full bg-orbit-500" />
              {firstName ? `Welcome back, ${firstName}` : 'Ready when you are'}
            </p>
            <h1 className="text-h2 leading-tight lg:text-[2.4rem] lg:leading-[3rem]">
              What do you want to know from satellite data?
            </h1>
            <p className="lede mt-5">
              Ask in plain language — a full question or just a few words — or attach satellite
              imagery to analyse. Every figure that comes back is measured from real pixels.
            </p>
          </div>

          {/* ---- unified ChatGPT-style input area ---- */}
          <div className="relative mt-8 max-w-4xl">
            <div className="panel p-5 sm:p-6 lg:p-7 shadow-card">
              {/* Image attachment / upload status inside input panel */}
              {uploading && (
                <div className="animate-fadeIn mb-4 inline-flex items-center gap-3 rounded-xl border border-orbit-200 bg-orbit-50/80 px-4 py-2.5 text-small text-orbit-800">
                  <span className="h-4 w-4 animate-spin rounded-full border-2 border-orbit-600/30 border-t-orbit-600" />
                  <span className="font-medium">Uploading & inspecting satellite imagery…</span>
                </div>
              )}

              {/* Every attached file, valid or not.
                  A rejected image stays on screen with the reason it was
                  rejected: removing it silently would leave someone wondering
                  where their file went, and the whole point of the check is
                  that the user finds out *why* it cannot be analysed. */}
              {attached.length > 0 && !uploading && (
                <div className="animate-fadeIn mb-4 flex flex-col gap-2">
                  {attached.map((a) => {
                    const role = a.valid ? usable.findIndex((u) => u.sceneId === a.sceneId) : -1
                    return (
                      <div
                        key={a.sceneId}
                        className={`flex flex-wrap items-center gap-3 rounded-xl border p-2.5 pr-4 shadow-xs ${
                          a.valid
                            ? 'border-paper-300 bg-paper-50'
                            : 'border-signal-red/30 bg-signal-red/[0.05]'
                        }`}
                      >
                        {a.thumbnail ? (
                          <img
                            src={a.thumbnail}
                            alt=""
                            className={`h-12 w-12 shrink-0 rounded-lg border border-paper-300 object-cover shadow-xs ${
                              a.valid ? '' : 'opacity-45 grayscale'
                            }`}
                          />
                        ) : (
                          <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg bg-orbit-100 text-orbit-600">
                            <Icon.image size={22} />
                          </div>
                        )}

                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            {isPair && role === 0 && (
                              <span className="rounded-pill bg-signal-amber/15 px-2 py-0.5 text-micro font-semibold uppercase tracking-wide text-signal-amber">
                                Before
                              </span>
                            )}
                            {isPair && role === 1 && (
                              <span className="rounded-pill bg-orbit-100 px-2 py-0.5 text-micro font-semibold uppercase tracking-wide text-orbit-700">
                                After
                              </span>
                            )}
                            <span className="truncate text-small font-semibold text-ink-900">
                              {a.filename}
                            </span>
                            {a.valid ? (
                              <span className="text-small font-semibold text-signal-green">✓</span>
                            ) : (
                              <span className="text-small font-semibold text-signal-red">✕</span>
                            )}
                          </div>
                          {a.valid ? (
                            <div className="mono mt-0.5 flex flex-wrap items-center gap-2 text-micro text-ink-500">
                              <span>Scene: {a.sceneId}</span>
                              {a.width && (
                                <span>
                                  · {a.width}×{a.height} px
                                </span>
                              )}
                              <span>· {a.geo ? 'Georeferenced' : 'Pixel space'}</span>
                            </div>
                          ) : (
                            <div className="mt-1 text-micro leading-relaxed text-signal-red">
                              {a.error ||
                                'This file is not valid satellite or geospatial imagery.'}
                            </div>
                          )}
                        </div>

                        <button
                          type="button"
                          onClick={() => handleRemoveOne(a.sceneId)}
                          className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-ink-400 transition-colors hover:bg-paper-200 hover:text-ink-800"
                          title={`Remove ${a.filename}`}
                        >
                          <Icon.x size={15} />
                        </button>
                      </div>
                    )
                  })}

                  {/* Before/after ordering. Shown only when it can matter. */}
                  {isPair && (
                    <div className="flex flex-wrap items-center gap-3 rounded-xl border border-orbit-200 bg-orbit-50/70 px-4 py-2.5 text-small text-orbit-800">
                      <Icon.layers size={14} className="shrink-0" />
                      <span>
                        <span className="font-semibold">{usable[0].filename}</span> is the
                        before image and{' '}
                        <span className="font-semibold">{usable[1].filename}</span> is the
                        after image.
                      </span>
                      <button
                        type="button"
                        onClick={() => setOrderSwapped((v) => !v)}
                        className="ml-auto flex items-center gap-1.5 font-semibold underline underline-offset-2 hover:text-orbit-900"
                      >
                        <Icon.refresh size={13} /> Swap them
                      </button>
                    </div>
                  )}

                  {usable.length > 2 && (
                    <p className="text-micro text-ink-400">
                      A comparison uses two images — the first two above. Remove one to
                      change which.
                    </p>
                  )}
                </div>
              )}

              {uploadError && (
                <div className="animate-fadeIn mb-4 flex items-center justify-between gap-2 rounded-xl border border-signal-red/30 bg-signal-red/[0.06] px-4 py-2.5 text-small text-signal-red">
                  <div className="flex items-center gap-2">
                    <Icon.alert size={15} className="shrink-0" />
                    <span>{uploadError}</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setUploadError(null)}
                    className="text-signal-red hover:opacity-75"
                  >
                    <Icon.x size={14} />
                  </button>
                </div>
              )}

              {/* Input container with [+] button, textarea, and submit button */}
              <div className="rounded-xl border border-paper-400 bg-white p-2.5 transition-colors focus-within:border-orbit-500 focus-within:ring-2 focus-within:ring-orbit-500/10">
                <div className="flex items-start gap-2.5">
                  {/* Left "+" Button with popover */}
                  <div className="relative shrink-0" ref={menuRef}>
                    <button
                      type="button"
                      onClick={() => setMenuOpen((v) => !v)}
                      className="mt-1 flex h-9 w-9 items-center justify-center rounded-full border border-paper-300 bg-paper-100 text-ink-600 transition-colors hover:border-ink-200 hover:bg-paper-200 hover:text-ink-900 active:scale-95"
                      title="Attach image or file"
                      aria-label="Attach image or file"
                      aria-haspopup="menu"
                      aria-expanded={menuOpen}
                    >
                      <Icon.plus size={17} />
                    </button>

                    {menuOpen && (
                      <div
                        role="menu"
                        className="animate-fadeIn absolute bottom-full left-0 z-50 mb-2 w-72 overflow-hidden rounded-card border border-paper-300 bg-white shadow-float"
                      >
                        <div className="p-1.5">
                          <button
                            type="button"
                            onClick={() => {
                              fileInputRef.current?.click()
                              setMenuOpen(false)
                            }}
                            className="flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left text-small font-medium text-ink-800 transition-colors hover:bg-paper-100"
                          >
                            <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-orbit-50 text-orbit-600">
                              <Icon.upload size={16} />
                            </span>
                            <div className="min-w-0">
                              <div className="font-semibold text-ink-900">
                                Upload image(s)
                              </div>
                              <div className="mono text-micro text-ink-400">
                                GeoTIFF, TIFF, PNG, JPG · pick two to compare
                              </div>
                            </div>
                          </button>
                        </div>

                        {scenes.length > 0 && (
                          <div className="border-t border-paper-200 bg-paper-50 p-2">
                            <div className="px-2 py-1 text-micro font-semibold uppercase tracking-wider text-ink-400">
                              Or select a loaded scene
                            </div>
                            <div className="max-h-40 overflow-y-auto">
                              {scenes.slice(0, 6).map((s) => (
                                <button
                                  key={s.scene_id + s.filename}
                                  type="button"
                                  onClick={() => handleSelectScene(s)}
                                  className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-small text-ink-700 hover:bg-paper-200 hover:text-ink-900"
                                >
                                  <Icon.layers size={13} className="shrink-0 text-ink-400" />
                                  <span className="truncate">{s.filename}</span>
                                </button>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".tif,.tiff,.geotiff,.png,.jpg,.jpeg,.bmp,.webp"
                    multiple
                    onChange={(e) => {
                      handleUploadFiles(e.target.files)
                      e.target.value = ''
                      setMenuOpen(false)
                    }}
                    className="hidden"
                  />

                  {/* Question textarea */}
                  <div className="relative min-w-0 flex-1">
                    <textarea
                      id="satq-query"
                      ref={inputRef}
                      rows={attached.length ? 2 : 3}
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' && !e.shiftKey) {
                          e.preventDefault()
                          run()
                        }
                      }}
                      placeholder={
                        isPair
                          ? 'Ask about the pair (e.g. "Give me the before and after scenario of this area after the flood")...'
                          : attached.length
                            ? 'Ask a question about this image (e.g. "Identify the farmlands in this image")...'
                            : 'Kerala floods 2025\nor: What changed around Chennai between January and October 2025?'
                      }
                      className="w-full resize-none border-0 bg-transparent px-1 py-1.5 text-lead leading-relaxed text-ink-900 placeholder:text-ink-300 focus:outline-none focus:ring-0"
                    />
                  </div>

                  <kbd className="pointer-events-none mt-2 hidden shrink-0 rounded border border-paper-400 bg-paper-100 px-1.5 py-0.5 font-mono text-micro text-ink-400 sm:block">
                    ⌘K
                  </kbd>
                </div>
              </div>

              {/* What the system has already worked out about the query.
                  The place name is deliberately suppressed while an image is
                  attached. For an uploaded scene the pipeline ignores any place
                  parsed from the text and uses the file's own georeferencing —
                  "where are the water bodies" once geocoded "bodies" to a real
                  dam and the chip then claimed the analysis was about somewhere
                  it had never looked. The phenomenon chip stays, because that
                  genuinely does select which analysis runs. */}
              <div className="mt-4 flex min-h-[2rem] flex-wrap items-center gap-2.5">
                {usable.length ? (
                  <>
                    {isPair && (
                      <span className="chip-brand">
                        <Icon.layers size={11} /> Before / after comparison
                      </span>
                    )}
                    {located?.event && (
                      <span className="chip-neutral">
                        <Icon.spark size={11} /> {located.event}
                      </span>
                    )}
                    <span className="text-small text-ink-400">
                      {isPair
                        ? query.trim()
                          ? 'Both images will be analysed and compared.'
                          : 'Hit Analyse to compare them, or ask what you want to know about the change.'
                        : query.trim()
                          ? 'This will be answered from your uploaded image.'
                          : 'Type your question above, or hit Analyse to inspect this image.'}
                    </span>
                  </>
                ) : located?.place ? (
                  <>
                    <span className="chip-brand">
                      <Icon.map size={12} /> {located.place.name}
                    </span>
                    {located.event && (
                      <span className="chip-neutral">
                        <Icon.spark size={11} /> {located.event}
                      </span>
                    )}
                    <span className="text-small text-ink-400">
                      recognised in your question
                    </span>
                  </>
                ) : (
                  <span className="text-small text-ink-300">
                    Name a place, an event and a year — “Kerala floods 2025” is enough.
                  </span>
                )}
              </div>

              {usable.length > 0 && (
                <div className="mt-4 flex flex-wrap items-center gap-2 rounded-card border border-orbit-200 bg-orbit-50 px-4 py-3 text-small text-orbit-700">
                  <Icon.eye size={14} />
                  This question will be answered against{' '}
                  {usable.length === 1 ? 'scene' : `${usable.length} scenes`}
                  {usable.slice(0, 2).map((a) => (
                    <span key={a.sceneId} className="mono rounded bg-white px-2 py-0.5">
                      {a.sceneId}
                    </span>
                  ))}
                  <button
                    onClick={handleRemoveAttachment}
                    className="ml-auto font-semibold underline underline-offset-2 hover:text-orbit-800"
                  >
                    use archive imagery instead
                  </button>
                </div>
              )}

              <div className="mt-5 flex flex-wrap items-center gap-3">
                <button
                  onClick={() => run()}
                  disabled={busy || (!query.trim() && !usable.length)}
                  className="btn-primary btn-lg"
                >
                  {busy ? (
                    <>
                      <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/30 border-t-white" />
                      Analysing…
                    </>
                  ) : (
                    <>
                      <Icon.send size={16} /> Analyse
                    </>
                  )}
                </button>
                {result && (
                  <button onClick={reset} className="btn-secondary btn-lg">
                    <Icon.refresh size={15} /> New query
                  </button>
                )}
                <span className="ml-auto hidden text-small text-ink-400 sm:block">
                  Enter to run · Shift+Enter for a new line
                </span>
              </div>

              {history.length > 0 && !busy && (
                <div className="mt-6 flex flex-wrap items-center gap-2 border-t border-paper-200 pt-5">
                  <span className="text-micro font-semibold uppercase tracking-[0.13em] text-ink-400">
                    Recent
                  </span>
                  {history.slice(0, 4).map((h, i) => (
                    <button
                      key={i}
                      onClick={() => {
                        handleRemoveAttachment()
                        run(h.q, null)
                      }}
                      className="max-w-[20rem] truncate rounded-pill bg-paper-200 px-3.5 py-1.5 text-small text-ink-500 transition-colors hover:bg-paper-300 hover:text-ink-800"
                    >
                      {h.q}
                    </button>
                  ))}
                </div>
              )}
            </div>

            <div className="mt-5">
              <SuggestedQueries
                samples={samples}
                busy={busy}
                onRun={(q) => {
                  handleRemoveAttachment()
                  run(q, null)
                }}
              />
            </div>
          </div>
        </section>

        {/* ======================= status / errors ======================= */}
        <div ref={resultsRef} className="scroll-mt-24" />

        {(busy || result) && (
          <div className="mt-12">
            <Pipeline stages={stages} running={busy} tools={liveTools} />
          </div>
        )}

        {notice && (
          <div className="mt-6 flex items-start gap-3 rounded-card border border-paper-300 bg-white px-5 py-4 text-base text-ink-500">
            <Icon.info size={16} className="mt-0.5 shrink-0 text-ink-400" /> {notice}
          </div>
        )}

        {error && (
          <div className="mt-6 flex items-start gap-3.5 rounded-card border border-signal-red/30 bg-signal-red/[0.06] px-5 py-5">
            <Icon.alert size={18} className="mt-0.5 shrink-0 text-signal-red" />
            <div>
              <div className="text-h5 font-semibold text-signal-red">Request failed</div>
              <div className="mt-1.5 text-base text-ink-600">{error}</div>
              <div className="mt-2 text-small text-ink-400">
                If this says the backend is unreachable, start it with{' '}
                <span className="mono rounded bg-paper-200 px-1.5 py-0.5">
                  uvicorn app.main:app --port 8000
                </span>
              </div>
            </div>
          </div>
        )}

        {busy && !result && (
          <div className="mt-8 flex flex-col gap-6">
            <div className="skeleton h-40" />
            <div className="skeleton h-[420px]" />
          </div>
        )}

        {/* ============================ results ============================
            One fixed reading order, each step given room to breathe:

              your question -> what the system understood -> what it found
              -> the picture -> the charts and tables -> technical details
              -> download

            Nothing was removed in the reorganisation. The specialist panels
            that used to sit beside the answer are all still here; they live
            under "Technical details" now, so the first screen a person sees is
            one they can actually read. */}
        {result && (
          <div className="animate-floatUp mt-14 flex flex-col gap-14">
            {/* ---- 1. your question ---- */}
            <Step n="1" title="Your question" sub="Exactly what you asked, echoed back">
              <QueryEcho
                query={result.plain?.question || result.query}
                confidence={result.confidence}
                durationMs={result.total_duration_ms}
              />
            </Step>

            {/* ---- 2. what SatQuery AI understood ---- */}
            <Step
              n="2"
              title="What SatQuery AI understood"
              sub="Check this before you trust the numbers"
            >
              <Understanding plain={plain} />
            </Step>

            {/* ---- 3. simple key findings ---- */}
            <Step
              n="3"
              title="What it found"
              sub="Every number here was measured from real pixels"
            >
              <KeyFindings plain={plain} status={status} />
            </Step>

            {/* ---- 4. before and after ---- */}
            {comparison && (
              <Step
                n="4"
                title="Before and after"
                sub="The two scenes side by side, and every difference measured between them"
              >
                <ComparisonPanel comparison={comparison} result={result} />
              </Step>
            )}

            {/* ---- the picture ---- */}
            {showVisualGrounding && (
              <Step
                n={String(pictureStep)}
                title="Your image, with the answer marked on it"
                sub="The highlighted pixels are the ones that were actually measured"
              >
                <VisualGroundingPanel artifact={visualGroundingArtifact} result={result} />
              </Step>
            )}

            {showMap && (
              <Step
                n={String(pictureStep)}
                title="Map"
                sub={
                  mapArtifacts.length
                    ? 'Every layer here is a rendered measurement, placed on its real extent'
                    : 'This analysis produced statistics rather than a map layer'
                }
              >
                {mapArtifacts.length ? (
                  <MapPanel result={result} />
                ) : (
                  <Empty icon={Icon.map} title="No map for this query">
                    The charts and tables below hold the result.
                  </Empty>
                )}
              </Step>
            )}

            {/* ---- 5. charts and data ---- */}
            {status === 'ok' && (detailCounts.charts > 0 || detailCounts.tables > 0) && (
              <Step
                n={String(chartStep)}
                title="Charts and detailed analysis"
                sub="The same findings, broken down"
              >
                <section className="panel overflow-hidden">
                  <div className="flex gap-1 overflow-x-auto border-b border-paper-300 px-5">
                    {VISUAL_TABS.filter((t) => detailCounts[t.key] > 0).map((t) => (
                      <button
                        key={t.key}
                        onClick={() => setTab(t.key)}
                        className={`tab ${tab === t.key ? 'tab-active' : ''}`}
                      >
                        <span className="flex items-center gap-2">
                          <t.icon size={14} />
                          {t.label}
                          <span
                            className={`rounded px-1.5 py-px font-mono text-micro ${
                              tab === t.key
                                ? 'bg-orbit-100 text-orbit-700'
                                : 'bg-paper-200 text-ink-400'
                            }`}
                          >
                            {detailCounts[t.key]}
                          </span>
                        </span>
                      </button>
                    ))}
                  </div>
                  <div className="bg-paper-50 p-6 lg:p-8">
                    {tab === 'charts' && <ChartsPanel result={result} />}
                    {tab === 'tables' && <TablesPanel result={result} />}
                  </div>
                </section>
              </Step>
            )}

            {/* ---- 6. everything specialist, folded away ---- */}
            <Step
              n={detailStepNumber}
              title="Technical details"
              sub="For checking the work — not needed to read the result above"
            >
              <TechnicalDetails
                plain={plain}
                open={detailOpen}
                onToggle={() => setDetailOpen((v) => !v)}
                counts={`${result.facts?.length ?? 0} measured facts · ${
                  detailCounts.trace
                } pipeline steps`}
              >
                <div className="flex gap-1 overflow-x-auto border-b border-t border-paper-300 bg-white px-5">
                  {AUDIT_TABS.map((t) => (
                    <button
                      key={t.key}
                      onClick={() => setAuditTab(t.key)}
                      className={`tab ${auditTab === t.key ? 'tab-active' : ''}`}
                    >
                      <span className="flex items-center gap-2">
                        <t.icon size={14} />
                        {t.label}
                        {detailCounts[t.key] > 0 && (
                          <span
                            className={`rounded px-1.5 py-px font-mono text-micro ${
                              auditTab === t.key
                                ? 'bg-orbit-100 text-orbit-700'
                                : 'bg-paper-200 text-ink-400'
                            }`}
                          >
                            {detailCounts[t.key]}
                          </span>
                        )}
                      </span>
                    </button>
                  ))}
                </div>
                <div className="bg-paper-50 p-6 lg:p-8">
                  {auditTab === 'summary' && <QuerySummary summary={result.summary} />}
                  {auditTab === 'tables' && <TablesPanel result={result} />}
                  {auditTab === 'grounding' && <GroundingPanel result={result} />}
                  {auditTab === 'trace' && <TracePanel result={result} />}
                </div>
              </TechnicalDetails>
            </Step>

            {/* ---- 7. take it away ---- */}
            <Step
              n={detailStepNumber + 1}
              title="Download the report"
              sub="A formatted PDF of everything above, ready to print or share"
            >
              <section className="panel overflow-hidden">
                <div className="flex flex-col gap-6 px-7 py-7 sm:flex-row sm:items-center lg:px-9">
                  <span className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl bg-orbit-600 text-white">
                    <Icon.download size={22} />
                  </span>
                  <div className="min-w-0 flex-1">
                    <div className="text-h5 font-semibold text-ink-900">
                      PDF analysis report
                    </div>
                    <p className="mt-1.5 max-w-prose text-base leading-relaxed text-ink-500">
                      Your question, what the system understood, the key findings in
                      plain English, your image with the answer marked on it, and the
                      measurements behind it — with the technical annex at the back.
                    </p>
                    {pdfError && (
                      <p className="mt-2.5 text-small text-signal-red">{pdfError}</p>
                    )}
                  </div>
                  <div className="flex shrink-0 flex-wrap gap-3">
                    <button
                      onClick={handleDownloadPdf}
                      disabled={pdfBusy}
                      className="btn-primary btn-lg"
                    >
                      {pdfBusy ? (
                        <>
                          <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/30 border-t-white" />
                          Building PDF…
                        </>
                      ) : (
                        <>
                          <Icon.download size={16} /> Download PDF report
                        </>
                      )}
                    </button>
                    <button
                      onClick={() =>
                        downloadJSON(result, `satquery_${result.request_id}.json`)
                      }
                      className="btn-secondary btn-lg"
                      title="The machine-readable evidence record: plan, trace, facts, provenance"
                    >
                      <Icon.db size={15} /> Raw data (JSON)
                    </button>
                  </div>
                </div>
              </section>
            </Step>

            {status !== 'ok' && (
              <Empty
                icon={
                  status === 'needs_clarification'
                    ? Icon.help
                    : status === 'invalid_image'
                      ? Icon.image
                      : Icon.alert
                }
                title={
                  status === 'needs_clarification'
                    ? 'The system needs one more detail'
                    : status === 'invalid_image'
                      ? 'That image is not satellite imagery'
                      : 'The archive had nothing usable'
                }
              >
                {status === 'needs_clarification'
                  ? 'Rather than guessing an area and reporting a number for the wrong place, it stopped and asked.'
                  : status === 'invalid_image'
                    ? 'The file was checked against the characteristics of satellite, aerial and other overhead imagery and did not match, so nothing was analysed. Producing a water share and an affected area from a photograph would have looked exactly like a real result — that is why the check runs before any tool does.'
                    : 'The archive was queried and had nothing usable. No value was estimated or substituted — that refusal is the correct behaviour, and the trace shows exactly which dates were checked.'}
              </Empty>
            )}

            <div className="flex flex-wrap justify-center gap-4 border-t border-paper-300 pt-10">
              <button onClick={reset} className="btn-primary btn-lg">
                <Icon.refresh size={16} /> Ask something else
              </button>
            </div>
          </div>
        )}

      </main>

      <ReferenceDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        registry={registry}
        catalog={catalog}
        health={health}
        busy={busy}
        onRun={(q) => {
          handleRemoveAttachment()
          run(q, null)
        }}
      />
    </div>
  )
}
