import { useCallback, useEffect, useRef, useState } from "react";
import { BookOpen, Brain, Cpu, Download, FileText, Play, Printer, Trash2, Upload, X } from "lucide-react";
import { api, type Findings, type Info, type Result, type Study } from "./api";
import { downloadText, toPdf, toPrint, type ReportDoc } from "./report";
import { Viewer, type SliceView } from "./Viewer";

const ACCENT = "#1b8fb3";
const TURNS = [
  { key: "hemisphere", label: "Hemisphere", hint: "Which side is the lesion on?" },
  { key: "compartments", label: "Compartments", hint: "Which tumour compartments are visible?" },
  { key: "finding", label: "Finding", hint: "Radiology-style finding, conditioned on the two answers above" },
] as const;
const DISCLAIMER = "Research software. Not a medical device; not for diagnosis or treatment decisions.";

/** Guess the MRI sequence from a file name (BraTS-style suffixes and common words). */
function guessSequence(name: string): string | null {
  const n = name.toLowerCase();
  if (/(t2f|flair)/.test(n)) return "t2f";
  if (/(t1c|t1ce|t1gd|post|contrast|gad)/.test(n)) return "t1c";
  if (/(t2w|t2)/.test(n)) return "t2w";
  if (/(t1n|t1w|t1)/.test(n)) return "t1n";
  return null;
}

/** The side named by the hemisphere answer, if it names exactly one. */
function predictedSide(text: string | undefined): "left" | "right" | "bilateral" | null {
  const t = (text || "").toLowerCase();
  if (/bilateral|both hemispheres/.test(t)) return "bilateral";
  const left = /\bleft\b/.test(t), right = /\bright\b/.test(t);
  return left === right ? null : left ? "left" : "right";
}

type Phase = "idle" | "uploading" | "running" | "done" | "error";

export function App() {
  const [info, setInfo] = useState<Info | null>(null);
  const [study, setStudy] = useState<Study | null>(null);
  const [sequence, setSequence] = useState("t1c");
  const [seed, setSeed] = useState(42);
  const [phase, setPhase] = useState<Phase>("idle");
  const [status, setStatus] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [answers, setAnswers] = useState<string[]>([]);
  const [result, setResult] = useState<Result | null>(null);
  const [view, setView] = useState<SliceView>("axial");
  const [radiological, setRadiological] = useState(true);
  const [jump, setJump] = useState<{ z: number; nonce: number } | null>(null);
  const [location, setLocation] = useState("");
  const [elapsed, setElapsed] = useState(0);
  const [drag, setDrag] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    api.info().then((i) => {
      setInfo(i);
      setSeed(i.default_seed);
    }, (e: Error) => setError(e.message));
  }, []);

  useEffect(() => {
    if (phase !== "running") return;
    const start = Date.now();
    const timer = setInterval(() => setElapsed(Math.round((Date.now() - start) / 1000)), 1000);
    return () => clearInterval(timer);
  }, [phase]);

  const reset = () => {
    setAnswers([]);
    setResult(null);
    setError(null);
    setStatus("");
  };

  const choose = useCallback(async (file: File | undefined) => {
    if (!file) return;
    reset();
    setPhase("uploading");
    try {
      if (study) api.remove(study.id);
      const s = await api.upload(file);
      setStudy(s);
      const guess = guessSequence(file.name);
      if (guess) setSequence(guess);
      setPhase("idle");
    } catch (e) {
      setStudy(null);
      setError((e as Error).message);
      setPhase("error");
    }
  }, [study]);

  const run = async () => {
    if (!study) return;
    reset();
    setPhase("running");
    setElapsed(0);
    try {
      await api.predict(study.id, sequence, seed, (e) => {
        if (e.type === "status") setStatus(e.message);
        else if (e.type === "turn") setAnswers((a) => { const next = [...a]; next[e.index] = e.text; return next; });
        else if (e.type === "done") { setResult(e); setPhase("done"); }
        else if (e.type === "error") { setError(e.error); setPhase("error"); }
      });
    } catch (e) {
      setError((e as Error).message);
      setPhase("error");
    }
  };

  const discard = () => {
    if (study) api.remove(study.id);
    setStudy(null);
    reset();
    setPhase("idle");
  };

  const jumpToPlane = (z: number) => study && setJump({ z: (z + 0.5) / study.canonical_shape[2], nonce: Date.now() });
  const seqLabel = info?.sequences.find((s) => s.key === sequence)?.label ?? sequence;
  const side = predictedSide(answers[0]);
  const busy = phase === "running" || phase === "uploading";

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand"><Brain size={18} /> Lesion<span>Speak</span></div>
        <span className="topbar-sub">Grounded brain-MRI findings from a LoRA-adapted LLaVA-v1.5-7B</span>
        <span className="spacer" />
        {info && (
          <a className="paper" href={info.citation.doi} target="_blank" rel="noreferrer" title={info.citation.text}>
            <BookOpen size={13} /> Smart Health 42 (2026) 100734
          </a>
        )}
        {info && <span className={`badge ${info.device === "cpu" ? "badge-warn" : "badge-accent"}`}><Cpu size={12} /> {info.device === "cpu" ? "CPU · float32" : `${info.device} · bfloat16`}</span>}
      </header>

      <main className="layout">
        {/* ---------- left: input ---------- */}
        <aside className="col">
          <section className="card">
            <h3>1 · MRI study</h3>
            {!study ? (
              <div
                className={`dropzone ${drag ? "drag" : ""}`}
                onClick={() => fileInput.current?.click()}
                onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
                onDragLeave={() => setDrag(false)}
                onDrop={(e) => { e.preventDefault(); setDrag(false); choose(e.dataTransfer.files[0]); }}
              >
                <Upload size={22} />
                <strong>{phase === "uploading" ? "Reading volume…" : "Drop one 3D NIfTI here"}</strong>
                <span className="muted small">.nii or .nii.gz · one sequence (T1, T1c, T2 or FLAIR)</span>
                <input ref={fileInput} type="file" accept=".nii,.nii.gz,.gz" hidden onChange={(e) => choose(e.target.files?.[0])} />
              </div>
            ) : (
              <div className="study">
                <div className="study-head">
                  <FileText size={15} />
                  <span className="mono ellipsis" title={study.filename}>{study.filename}</span>
                  <button className="icon-btn" onClick={discard} disabled={busy} title="Remove this upload from the server"><Trash2 size={13} /></button>
                </div>
                <dl className="kv">
                  <dt>Matrix</dt><dd className="mono">{study.shape.join(" × ")}</dd>
                  <dt>Voxel</dt><dd className="mono">{study.spacing_mm.join(" × ")} mm</dd>
                  <dt>Orientation</dt><dd className="mono">{study.orientation}</dd>
                  <dt>Axial planes</dt><dd className="mono">{study.planes.join(", ")}</dd>
                </dl>
              </div>
            )}
            {info && <p className="tiny muted">Uploads stay on this machine and are deleted after {info.retention_minutes} min or when the app stops.</p>}
          </section>

          <section className="card">
            <h3>2 · Sequence</h3>
            <p className="tiny muted">The model is told which sequence it is reading. Check the guess from the file name.</p>
            <div className="seg">
              {info?.sequences.map((s) => (
                <button key={s.key} className={sequence === s.key ? "on" : ""} onClick={() => setSequence(s.key)} disabled={busy} title={s.label}>
                  {{ t1n: "T1", t1c: "T1c", t2w: "T2", t2f: "FLAIR" }[s.key] ?? s.key}
                </button>
              ))}
            </div>
          </section>

          <section className="card">
            <h3>3 · Checkpoint</h3>
            <p className="tiny muted">Aux-LA-VT (LoRA on language model and vision tower), one per training seed, as published.</p>
            <div className="seeds">
              {info?.seeds.map((s) => (
                <label key={s.seed} className={`seed ${seed === s.seed ? "on" : ""}`}>
                  <input type="radio" name="seed" checked={seed === s.seed} onChange={() => setSeed(s.seed)} disabled={busy} />
                  <span>Seed {s.seed}</span>
                  {s.url && <a href={s.url} target="_blank" rel="noreferrer" className="tiny mono" onClick={(e) => e.stopPropagation()}>{s.repo_id}</a>}
                </label>
              ))}
            </div>
          </section>

          <button className="btn btn-primary btn-run" disabled={!study || busy} onClick={run}>
            <Play size={15} /> {phase === "running" ? `Running… ${elapsed}s` : "Generate finding"}
          </button>
          {info?.device === "cpu" && <p className="tiny warn-text">CPU fallback: expect several minutes per study, and small wording differences from the GPU (bfloat16) results in the paper.</p>}
          {error && <div className="alert"><X size={14} /> {error}</div>}
        </aside>

        {/* ---------- centre: images ---------- */}
        <section className="col col-centre">
          <div className="card viewer-card">
            <div className="toolbar">
              <h3>Volume</h3>
              <div className="seg seg-sm">
                {(["axial", "coronal", "sagittal", "multiplanar"] as SliceView[]).map((v) => (
                  <button key={v} className={view === v ? "on" : ""} onClick={() => setView(v)}>{{ axial: "Ax", coronal: "Cor", sagittal: "Sag", multiplanar: "MPR" }[v]}</button>
                ))}
              </div>
              <span className="spacer" />
              <label className="toggle"><input type="checkbox" checked={radiological} onChange={(e) => setRadiological(e.target.checked)} /> Radiological</label>
            </div>
            {study ? (
              <Viewer url={api.volume(study.id)} view={view} radiological={radiological} jump={jump} onLocation={setLocation} />
            ) : (
              <div className="viewport empty"><Brain size={42} /><span>Upload an MRI to view it here</span></div>
            )}
            <div className="statusline mono tiny">{location || "Scroll to move through slices · drag to adjust contrast"}</div>
          </div>

          {study && (
            <div className="card montage-card">
              <div className="toolbar">
                <h3>Model input</h3>
                <span className="tiny muted">2×2 axial montage, superior → inferior, radiological (patient left on image right), 336 × 336 px</span>
              </div>
              <div className="montage-row">
                <div className="montage">
                  <img src={api.montage(study.id)} alt="Montage of the four axial slices given to the model" />
                  {side && side !== "bilateral" && [0, 1, 2, 3].map((i) => (
                    <div key={i} className={`tint tint-${side}`} style={{ left: `${(i % 2) * 50 + (side === "left" ? 25 : 0)}%`, top: `${Math.floor(i / 2) * 50}%` }} />
                  ))}
                  {[0, 1, 2, 3].map((i) => <span key={i} className="tile-n" style={{ left: `${(i % 2) * 50}%`, top: `${Math.floor(i / 2) * 50}%` }}>{i + 1}</span>)}
                </div>
                <div className="planes">
                  <h4>Axial planes</h4>
                  {study.planes.map((z, i) => (
                    <button key={i} className="chip" onClick={() => jumpToPlane(z)} title="Show this plane in the viewer">
                      <b>{i + 1}</b> z = {z}
                    </button>
                  ))}
                  <p className="tiny muted">Chosen by the study renderer from the brain extent along z ({study.extent.join("–")}).</p>
                  {side && <p className="tiny"><span className={`swatch tint-${side}`} /> Shaded: {side === "bilateral" ? "both hemispheres" : `patient ${side}`} (hemisphere answer)</p>}
                </div>
              </div>
            </div>
          )}
        </section>

        {/* ---------- right: model output ---------- */}
        <aside className="col">
          <section className="card">
            <div className="toolbar">
              <h3>Staged reading</h3>
              {result && <span className="badge badge-ok">{result.seconds}s · seed {result.seed}</span>}
            </div>
            <ol className="turns">
              {TURNS.map((t, i) => {
                const text = answers[i];
                const active = phase === "running" && !text && answers.length === i;
                return (
                  <li key={t.key} className={`turn ${text ? "done" : active ? "active" : ""}`}>
                    <div className="turn-head"><span className="turn-n">{i + 1}</span><strong>{t.label}</strong>{active && <span className="pulse" />}</div>
                    {text ? <p className={i === 2 ? "finding" : ""}>{text}</p> : <p className="muted small">{active ? status || "Generating…" : t.hint}</p>}
                  </li>
                );
              })}
            </ol>
            {result?.token_cap_reached && <p className="tiny warn-text">One answer reached the 256-token cap and may be cut off.</p>}
          </section>

          {result && <FindingsCard findings={result.findings} side={side} />}
          {result && study && <ReportExport doc={buildReport(study, result, seqLabel)} />}
        </aside>
      </main>

      <footer className="footer tiny">
        <span>{DISCLAIMER}</span>
        <span className="spacer" />
        {info && <span className="muted">{info.citation.text}</span>}
      </footer>
    </div>
  );
}

const FIELD_LABELS: [keyof Findings, string][] = [
  ["side", "Side"], ["location", "Location"], ["size_mm", "Size"], ["signal", "Signal"], ["enhancement", "Enhancement"],
  ["edema", "Oedema"], ["mass_effect", "Mass effect"], ["midline_shift", "Midline shift"], ["margins", "Margins"],
];

function formatField(key: keyof Findings, f: Findings): string {
  const v = f[key];
  if (v == null || (Array.isArray(v) && !v.length)) return "";
  if (key === "size_mm") return `${(v as number[]).map((n) => Math.round(n * 10) / 10).join(" × ")} mm`;
  return Array.isArray(v) ? v.join(", ") : String(v);
}

function FindingsCard({ findings, side }: { findings: Findings; side: string | null }) {
  const findingSide = findings.side.length === 1 ? findings.side[0] : null;
  const agree = side && findingSide ? side === findingSide : null;
  return (
    <section className="card">
      <div className="toolbar">
        <h3>Structured reading</h3>
        {agree !== null && <span className={`badge ${agree ? "badge-ok" : "badge-warn"}`} title="Does the finding name the same side as the hemisphere answer?">{agree ? "Side consistent" : "Side differs from turn 1"}</span>}
      </div>
      <dl className="kv kv-wide">
        {FIELD_LABELS.map(([key, label]) => {
          const value = formatField(key, findings);
          return [<dt key={`${key}-k`}>{label}</dt>, <dd key={`${key}-v`} className={value ? "" : "muted"}>{value || "not stated"}</dd>];
        })}
      </dl>
      <p className="tiny muted">Keyword extraction from the generated text, for orientation only. It is not part of the paper's evaluation.</p>
    </section>
  );
}

function ReportExport({ doc }: { doc: ReportDoc }) {
  const [pdfBusy, setPdfBusy] = useState(false);
  return (
    <section className="card">
      <h3>Report</h3>
      <div className="export">
        <button className="btn btn-sm" onClick={() => downloadText(doc)}><FileText size={13} /> TXT</button>
        <button className="btn btn-sm" disabled={pdfBusy} onClick={async () => { setPdfBusy(true); try { await toPdf(doc); } finally { setPdfBusy(false); } }}><Download size={13} /> PDF</button>
        <button className="btn btn-sm" onClick={() => toPrint(doc)}><Printer size={13} /> Print</button>
      </div>
    </section>
  );
}

function buildReport(study: Study, result: Result, seqLabel: string): ReportDoc {
  const rows = FIELD_LABELS.map(([key, label]) => [label, formatField(key, result.findings) || "not stated"] as [string, string]);
  return {
    title: "LesionSpeak finding",
    subtitle: `${study.filename} · ${seqLabel} · Aux-LA-VT seed ${result.seed}`,
    accent: ACCENT,
    fileName: `lesionspeak_${study.filename.replace(/\.nii(\.gz)?$/i, "")}_seed${result.seed}`,
    sections: [
      {
        heading: "Study",
        rows: [
          ["File", study.filename], ["Sequence", seqLabel], ["Matrix", study.shape.join(" x ")],
          ["Voxel size", `${study.spacing_mm.join(" x ")} mm`], ["Orientation", study.orientation], ["Axial planes", study.planes.join(", ")],
        ],
      },
      { heading: "Model input", images: [{ url: api.montage(study.id), caption: "2x2 axial montage given to the model (superior to inferior, radiological convention)" }] },
      { heading: "Staged answers", rows: [["Hemisphere", result.hemisphere], ["Compartments", result.compartments]] },
      { heading: "Finding", text: result.finding },
      { heading: "Structured reading", rows, note: "Keyword extraction from the generated finding, for orientation only; not part of the paper's evaluation." },
      {
        heading: "Model",
        rows: [
          ["Checkpoint", `LesionSpeak Aux-LA-VT, training seed ${result.seed}`], ["Base model", "LLaVA-v1.5-7B"],
          ["Decoding", "Greedy, 256 new tokens per turn"], ["Run time", `${result.seconds} s`],
          ["Reference", "Smart Health 42 (2026) 100734, doi:10.1016/j.smhl.2026.100734"],
        ],
      },
    ],
    disclaimer: DISCLAIMER,
  };
}
