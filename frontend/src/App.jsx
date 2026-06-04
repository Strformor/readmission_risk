import { useEffect, useMemo, useState } from "react";
import { api } from "./api.js";
import { BAND, RiskDial, bandOf } from "./viz.jsx";

/* Specialist role -> human-readable label (backend roles). */
const ROLE_NICE = {
  medication: "Medication",
  scheduling: "Scheduling / Follow-up",
  education: "Patient Education",
  care_management: "Care Management",
};
const fmtTool = (t) => (t || "").replace(/_/g, " ");

/* Recipient each specialist hands off to (mirrors SPECIALIST_RECIPIENT). */
const RECIPIENT_NICE = {
  medication: "pharmacist",
  scheduling: "scheduling coordinator",
  education: "patient educator",
  care_management: "case manager",
};

/* ---------------- trace styling ---------------- */
function traceClass(m) {
  const w = (m.split(/[\s:]/)[0] || "").toLowerCase();
  if (w === "supervisor") return "tr-supervisor";
  if (w === "arbitrate") return "tr-arbitrate";
  if (w === "critique") return m.includes("insufficient") ? "tr-critique" : "tr-critique";
  if (w === "execute") return "tr-execute";
  if (w === "finalize") return "tr-finalize";
  if (w === "notify") return "tr-finalize";
  if (w === "review") return "tr-review";
  return "tr-spec";
}
function traceParts(m) {
  const role = m.split(/[\s:]/)[0] || "";
  const body = m.slice(role.length).replace(/^[\s:>\-]+/, "");
  return { role, body };
}

/* ============================================================ LOGIN */
function Login({ theme, setTheme, onSignIn }) {
  return (
    <div className={"rc-login" + (theme === "light" ? " theme-light" : "")}>
      <div className="rc-theme-toggle">
        <button className={theme === "dark" ? "on" : ""} onClick={() => setTheme("dark")}>☾ Night</button>
        <button className={theme === "light" ? "on" : ""} onClick={() => setTheme("light")}>☀ Day</button>
      </div>
      <section className="rc-brand-panel">
        <div className="rc-bp-glow" />
        <div className="rc-bp-glow two" />
        <div className="rc-bp-brand"><span className="rc-bp-logo">⊕</span> Recase <small>Readmission Intelligence</small></div>
        <div className="rc-bp-mid">
          <div className="rc-bp-eyebrow">Clinical decision support</div>
          <h1 className="rc-bp-head">Every high-risk discharge, reviewed before it leaves your floor.</h1>
          <p className="rc-bp-sub">Recase scores 30-day readmission risk, drafts a care plan with a
            supervised agent team, and routes it to you for sign-off — with the full reasoning
            trace attached.</p>
        </div>
        <div className="rc-bp-stats">
          <div className="rc-bp-stat"><b className="s-blue">0.81</b><span>AUROC, validated</span></div>
          <div className="rc-bp-stat"><b className="s-green">4</b><span>specialist agents</span></div>
          <div className="rc-bp-stat"><b>HITL</b><span>clinician sign-off</span></div>
        </div>
      </section>
      <section className="rc-form-panel">
        <form className="rc-form-card" onSubmit={(e) => { e.preventDefault(); onSignIn(); }}>
          <h2 className="rc-fc-title">Sign in</h2>
          <p className="rc-fc-sub">Use your hospital credentials to continue.</p>
          <button type="button" className="rc-fc-sso" onClick={onSignIn}><span className="rc-key" /> Continue with hospital SSO</button>
          <div className="rc-fc-divider">OR</div>
          <div className="rc-fc-field">
            <label>Work email</label>
            <input className="rc-fc-input" type="email" placeholder="a.reyes@stmary.health" defaultValue="a.reyes@stmary.health" />
          </div>
          <div className="rc-fc-field">
            <div className="rc-fc-label-row"><label>Password</label><a className="rc-fc-forgot" href="#" onClick={(e) => e.preventDefault()}>Forgot?</a></div>
            <input className="rc-fc-input" type="password" placeholder="••••••••••" defaultValue="demo-access" />
          </div>
          <label className="rc-fc-remember"><input type="checkbox" /> Trust this workstation for 12 hours</label>
          <button type="submit" className="rc-fc-submit">Sign in to Recase</button>
          <div className="rc-fc-secure"><span className="rc-lock">🔒</span> HIPAA-compliant · session audited · auto-locks after 15 min idle</div>
          <p className="rc-fc-foot">Demo build — credentials are pre-filled and not checked.</p>
        </form>
      </section>
    </div>
  );
}

/* ============================================================ WORKLIST */
function QueueRow({ p, active, onClick }) {
  const b = BAND[p.band] || BAND.low;
  return (
    <button onClick={onClick} className={"d3-row" + (active ? " is-active" : "")}>
      <span className="d3-row-bar" style={{ background: b.color }} />
      <span className="d3-row-main">
        <span className="d3-row-nameline">
          <span className="d3-row-name">Encounter {p.pid}</span>
          {p.flag && <span className={"d3-row-flag flag-" + p.flag}>{p.flag === "review" ? "REVIEW" : "NEW"}</span>}
        </span>
        <span className="d3-row-sub">#{p.rid} · {p.age} {p.sex}</span>
      </span>
      <span className="d3-row-score" style={{ color: b.color }}>
        {p.risk == null ? "··" : (p.risk * 100).toFixed(0)}<i>%</i>
      </span>
    </button>
  );
}

function RailMini({ patients, selRid, onSel, onExpand }) {
  return (
    <div className="d3-rail d3-rail-left">
      <button className="d3-rail-exp" onClick={onExpand} title="Expand worklist">»</button>
      <div className="d3-rail-chips">
        {patients.map((p) => {
          const b = BAND[p.band] || BAND.low;
          return (
            <button key={p.rid} className={"d3-chip" + (p.rid === selRid ? " on" : "")} onClick={() => onSel(p.rid)}
              title={`Encounter ${p.pid} · ${p.risk == null ? "?" : (p.risk * 100).toFixed(0)}%`} style={{ "--c": b.color }}>
              <span>{p.risk == null ? "·" : (p.risk * 100).toFixed(0)}</span>
              {p.flag === "review" && <span className="d3-chip-flag" />}
            </button>
          );
        })}
      </div>
    </div>
  );
}

/* ============================================================ ACTION CARD */
function ActionCard({ a, idx, state, onSet, readOnly }) {
  return (
    <div className={"d3-ac st-" + state}>
      <div className="d3-ac-num">{idx + 1}</div>
      <div className="d3-ac-body">
        <div className="d3-ac-head">
          <span className="d3-ac-role">{ROLE_NICE[a.role] || a.role}</span>
          {a.value != null && <span className="d3-ac-val">value {Number(a.value).toFixed(2)}</span>}
        </div>
        <div className="d3-ac-tool">{fmtTool(a.tool)}</div>
        <div className="d3-ac-reason">{a.reason}</div>
      </div>
      {!readOnly ? (
        <div className="d3-ac-controls">
          <button className={"d3-tog approve" + (state === "approved" ? " on" : "")} onClick={() => onSet(state === "approved" ? "pending" : "approved")} title="Approve">✓</button>
          <button className={"d3-tog reject" + (state === "rejected" ? " on" : "")} onClick={() => onSet(state === "rejected" ? "pending" : "rejected")} title="Reject">✕</button>
        </div>
      ) : (
        <div className="d3-ac-controls"><span className="d3-ac-committed">✓</span></div>
      )}
    </div>
  );
}

/* ============================================================ WHAT-IF */
function WfStepper({ label, value, onDec, onInc, min = 0 }) {
  return (
    <div className="d3-wf-row">
      <span className="d3-wf-label">{label}</span>
      <div className="d3-stepper">
        <button onClick={onDec} disabled={value <= min}>−</button>
        <span className="d3-stepper-val">{value}</span>
        <button onClick={onInc}>+</button>
      </div>
    </div>
  );
}
function WfSeg({ label, value, options, onSet }) {
  return (
    <div className="d3-wf-row">
      <span className="d3-wf-label">{label}</span>
      <div className="d3-wf-seg">
        {options.map((o) => (
          <button key={o} className={value === o ? "on" : ""} onClick={() => onSet(o)}>{o}</button>
        ))}
      </div>
    </div>
  );
}

const FILTERS = [
  { id: "all", label: "All" },
  { id: "review", label: "Needs review" },
  { id: "high", label: "High risk" },
];

/* ============================================================ DASHBOARD */
function Dashboard({ theme, setTheme, onLock, health, reports }) {
  const [patients, setPatients] = useState([]);
  const [selRid, setSelRid] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [states, setStates] = useState([]);          // per-action: pending|approved|rejected
  const [committing, setCommitting] = useState(false);
  const [rejectMode, setRejectMode] = useState(false);
  const [comment, setComment] = useState("");

  const [leftOpen, setLeftOpen] = useState(() => localStorage.getItem("recase_left") !== "0");
  const [rightOpen, setRightOpen] = useState(() => localStorage.getItem("recase_right") !== "0");
  const [filter, setFilter] = useState("all");
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("evidence");       // evidence | whatif
  const [openTrace, setOpenTrace] = useState(true);
  const [riskViz, setRiskViz] = useState("dial");     // dial | number
  const [density, setDensity] = useState("comfortable");
  const [showDisplay, setShowDisplay] = useState(false);

  // what-if
  const [wfEnc, setWfEnc] = useState(null);
  const [wf, setWf] = useState(null);
  const [wfResult, setWfResult] = useState(null);
  const [wfBusy, setWfBusy] = useState(false);

  useEffect(() => { localStorage.setItem("recase_left", leftOpen ? "1" : "0"); }, [leftOpen]);
  useEffect(() => { localStorage.setItem("recase_right", rightOpen ? "1" : "0"); }, [rightOpen]);

  // Load worklist, then score each encounter for a real risk band.
  useEffect(() => {
    let alive = true;
    api.patients(12).then(async (rows) => {
      const base = rows.map((p) => ({
        rid: p.rid, pid: p.patient_nbr, age: p.age, sex: p.gender, dx: p.diag_1,
        los: p.time_in_hospital, inpatient: p.number_inpatient, er: p.number_emergency,
        meds: p.num_medications, insulin: p.insulin, a1c: p.A1Cresult,
        risk: null, band: "low", flag: null,
      }));
      if (alive) setPatients(base);
      const scored = await Promise.all(base.map(async (p) => {
        try {
          const s = await api.score(p.rid);
          return { ...p, risk: s.risk_probability, band: s.risk_band,
                   flag: s.risk_band === "high" ? "review" : null };
        } catch { return p; }
      }));
      if (alive) setPatients(scored);
    }).catch((e) => setError(String(e)));
    return () => { alive = false; };
  }, []);

  const sel = patients.find((p) => p.rid === selRid) || null;

  function initStates(res) {
    const acts = res.selected_actions || [];
    // A completed (auto-approved / committed) plan shows actions as approved.
    setStates(acts.map(() => (res.status === "complete" ? "approved" : "pending")));
  }

  async function selectPatient(rid) {
    if (loading) return;
    setSelRid(rid);
    setLoading(true); setError(null); setResult(null); setStates([]);
    setRejectMode(false); setComment(""); setMode("evidence");
    setWfEnc(null); setWf(null); setWfResult(null);
    try {
      const res = await api.coordinate(rid, { humanReview: true });
      setResult(res); initStates(res);
    } catch (e) { setError(String(e)); }
    finally { setLoading(false); }
  }

  const setAt = (i, v) => setStates((s) => s.map((x, j) => (j === i ? v : x)));
  const approvedCount = states.filter((s) => s === "approved").length;
  const rejectedCount = states.filter((s) => s === "rejected").length;
  const decided = states.filter((s) => s !== "pending").length;
  const total = states.length;
  const pending = result && result.status === "pending_review";

  async function resume(decision) {
    if (!result?.thread_id) return;
    setCommitting(true); setError(null);
    try {
      const res = await api.coordinateReview(result.thread_id, decision);
      setResult(res); initStates(res); setRejectMode(false); setComment("");
    } catch (e) { setError(String(e)); }
    finally { setCommitting(false); }
  }

  function signAndCommit() {
    if (!total) return;
    if (approvedCount === 0) { setRejectMode(true); return; }   // need a reason to send back
    if (rejectedCount === 0) { resume({ status: "approved" }); return; }
    // partial: keep only approved actions
    const keep = (result.selected_actions || []).filter((_, i) => states[i] === "approved");
    resume({ status: "modified", actions: keep, comment: comment || undefined });
  }

  function sendBack() {
    resume({ status: "rejected", comment: comment || "Plan rejected by clinician." });
  }

  /* ---- what-if (real /score) ---- */
  async function enterWhatIf() {
    setMode("whatif");
    if (wfEnc) return;
    try {
      const enc = await api.encounter(sel.rid);
      setWfEnc(enc);
      setWf({
        number_inpatient: enc.number_inpatient ?? 0, number_emergency: enc.number_emergency ?? 0,
        num_medications: enc.num_medications ?? 0, time_in_hospital: enc.time_in_hospital ?? 1,
        A1Cresult: enc.A1Cresult ?? "None", insulin: enc.insulin ?? "No",
      });
      setWfResult(null);
    } catch (e) { setError(String(e)); }
  }
  const setWfK = (k, v) => setWf((s) => ({ ...s, [k]: v }));
  async function rescore() {
    if (!wfEnc || !wf) return;
    setWfBusy(true);
    try {
      const merged = { ...wfEnc, ...wf, A1Cresult: wf.A1Cresult === "None" ? null : wf.A1Cresult };
      const s = await api.scoreData(merged);
      setWfResult({ risk: s.risk_probability, band: s.risk_band });
    } catch (e) { setError(String(e)); }
    finally { setWfBusy(false); }
  }
  function resetWf() {
    if (!wfEnc) return;
    setWf({
      number_inpatient: wfEnc.number_inpatient ?? 0, number_emergency: wfEnc.number_emergency ?? 0,
      num_medications: wfEnc.num_medications ?? 0, time_in_hospital: wfEnc.time_in_hospital ?? 1,
      A1Cresult: wfEnc.A1Cresult ?? "None", insulin: wfEnc.insulin ?? "No",
    });
    setWfResult(null);
  }

  const filtered = useMemo(() => patients.filter((pt) => {
    if (filter === "review" && pt.flag !== "review") return false;
    if (filter === "high" && pt.band !== "high") return false;
    if (query && !(String(pt.pid).includes(query) || String(pt.rid).includes(query))) return false;
    return true;
  }), [patients, filter, query]);

  const b = sel ? (BAND[sel.band] || BAND.low) : BAND.low;
  const cols = `${leftOpen ? "300px" : "58px"} 1fr ${rightOpen ? "424px" : "46px"}`;
  const priorRejections = (result?.review_history || []).filter((h) => h.status === "rejected" && h.comment);

  const baseRisk = sel?.risk ?? result?.risk_probability ?? 0;
  const simRisk = wfResult?.risk ?? baseRisk;
  const simBand = wfResult?.band ?? bandOf(simRisk);
  const simDelta = simRisk - baseRisk;

  return (
    <div className={"d3 dens-" + density + (theme === "light" ? " theme-light" : "")}>
      <header className="d3-top">
        <div className="d3-brand"><span className="d3-logo">⊕</span> Recase <span className="d3-brand-sub">Readmission Review</span></div>
        <div className="d3-top-right">
          <span className="d3-pill"><i className="dot live" />{health ? (health.llm_mode === "offline" ? "offline (rule-based)" : health.llm_mode) : "…"}</span>
          {reports.map((name) => (
            <a key={name} className="d3-pill d3-pill-link" target="_blank" rel="noreferrer" href={api.reportUrl(name)}>{name.replace("drift_", "drift: ")}</a>
          ))}
          <button className="d3-pill d3-gear" onClick={() => setShowDisplay((v) => !v)} title="Display options">⚙ Display</button>
          <button className="d3-pill d3-gear" onClick={onLock} title="Lock session">Lock</button>
          <span className="d3-doc">Dr. A. Reyes</span>
        </div>
        {showDisplay && (
          <div className="d3-display-panel">
            <div className="d3-dp-row"><span>Appearance</span>
              <div className="d3-seg">
                <button className={theme === "dark" ? "on" : ""} onClick={() => setTheme("dark")}>☾ Night</button>
                <button className={theme === "light" ? "on" : ""} onClick={() => setTheme("light")}>☀ Day</button>
              </div>
            </div>
            <div className="d3-dp-row"><span>Risk viz</span>
              <div className="d3-seg">
                <button className={riskViz === "dial" ? "on" : ""} onClick={() => setRiskViz("dial")}>Dial</button>
                <button className={riskViz === "number" ? "on" : ""} onClick={() => setRiskViz("number")}>Number</button>
              </div>
            </div>
            <div className="d3-dp-row"><span>Density</span>
              <div className="d3-seg">
                <button className={density === "comfortable" ? "on" : ""} onClick={() => setDensity("comfortable")}>Comfortable</button>
                <button className={density === "compact" ? "on" : ""} onClick={() => setDensity("compact")}>Compact</button>
              </div>
            </div>
          </div>
        )}
      </header>

      <div className="d3-body" style={{ gridTemplateColumns: cols }}>
        {/* ── Worklist ── */}
        {leftOpen ? (
          <aside className="d3-queue">
            <div className="d3-pane-head">
              <span>Worklist <em>{filtered.length}</em></span>
              <button className="d3-collapse" onClick={() => setLeftOpen(false)} title="Minimize worklist">«</button>
            </div>
            <div className="d3-search">
              <span className="d3-search-ic">⌕</span>
              <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search encounter or row id" />
            </div>
            <div className="d3-filters">
              {FILTERS.map((f) => (
                <button key={f.id} className={"d3-fchip" + (filter === f.id ? " on" : "")} onClick={() => setFilter(f.id)}>{f.label}</button>
              ))}
            </div>
            <div className="d3-queue-cols"><span>Encounter</span><span>30d</span></div>
            <div className="d3-queue-list">
              {error && <div className="d3-empty err">{error}</div>}
              {filtered.length ? filtered.map((pt) => (
                <QueueRow key={pt.rid} p={pt} active={pt.rid === selRid} onClick={() => selectPatient(pt.rid)} />
              )) : <div className="d3-empty">No encounters match.</div>}
            </div>
          </aside>
        ) : (
          <RailMini patients={patients} selRid={selRid} onSel={selectPatient} onExpand={() => setLeftOpen(true)} />
        )}

        {/* ── Recommendation ── */}
        <main className="d3-rec">
          {!sel && <div className="d3-blank">Select an encounter to score and coordinate care.</div>}
          {sel && loading && <div className="d3-blank">Scoring encounter & running the agent team…</div>}
          {sel && !loading && result && (
            <>
              <div className="d3-rec-head">
                <div className="d3-rec-head-l">
                  <div className="d3-eyebrow">{pending ? "AI Recommendation · requires your sign-off" : "AI Recommendation · committed"}</div>
                  <h2 className="d3-rec-title">Care plan for <b>Encounter {sel.pid}</b></h2>
                  <div className="d3-phead-tags"><span>#{sel.rid}</span><span>{sel.age} · {sel.sex}</span><span>ICD-9 {sel.dx}</span>
                    {result.replan_count > 0 && <span>replanned {result.replan_count}×</span>}</div>
                </div>
                {total > 0 && (
                  <div className="d3-progress">
                    <div className="d3-progress-ring" style={{ "--pct": (decided / total) * 100 }}><span>{`${decided} / ${total}`}</span></div>
                    <span className="d3-progress-lbl">{pending ? "decided" : "committed"}</span>
                  </div>
                )}
              </div>

              {priorRejections.length > 0 && (
                <div className="d3-prior">
                  <span className="d3-mini-lbl">Prior clinician feedback — the agents revised against this</span>
                  {priorRejections.map((h, i) => <div className="d3-prior-note" key={i}>“{h.comment}”</div>)}
                </div>
              )}

              {!pending && (
                <div className={"d3-banner " + (result.final_plan?.clinician_review === "rejected" ? "warn" : "ok")}>
                  {result.final_plan
                    ? <>✓ Committed to chart — {result.action_log.length} FHIR action(s) written · clinician review: <b>{result.final_plan.clinician_review}</b></>
                    : <>Plan finalized.</>}
                </div>
              )}

              {result.final_plan?.summary && <p className="d3-summary">{result.final_plan.summary}</p>}
              {pending && !result.final_plan?.summary && <p className="d3-summary">{result.routing_rationale}</p>}

              <div className="d3-actions">
                {(result.selected_actions || []).map((a, i) => (
                  <ActionCard key={a.tool + i} a={a} idx={i} state={states[i] || "pending"} onSet={(v) => setAt(i, v)} readOnly={!pending} />
                ))}
                {(!result.selected_actions || result.selected_actions.length === 0) && (
                  <div className="d3-blank small">No actions proposed for this encounter.</div>
                )}
              </div>

              {result.dropped_actions?.length > 0 && (
                <div className="d3-dropped">
                  <span className="d3-mini-lbl">Dropped at arbitration (action budget)</span>
                  {result.dropped_actions.map((d, i) => (
                    <div className="d3-drop" key={i}><span className="d3-drop-x">−</span><b>{fmtTool(d.tool)}</b> {d.drop_reason}</div>
                  ))}
                </div>
              )}

              {!pending && result.notifications?.length > 0 && (
                <div className="d3-notify">
                  <span className="d3-mini-lbl">Recipients notified</span>
                  {result.notifications.map((n, i) => (
                    <div className="d3-notify-row" key={i}>✉ <b>{n.recipient_role.replace(/_/g, " ")}</b> &lt;{n.contact}&gt; — {n.actions.map(fmtTool).join(", ")}</div>
                  ))}
                </div>
              )}

              {pending && (
                <div className="d3-signoff">
                  {rejectMode ? (
                    <div className="d3-reject-box">
                      <label>Why are you sending this back? <span>(the agents read this on the next pass)</span></label>
                      <textarea value={comment} onChange={(e) => setComment(e.target.value)} placeholder="e.g. too aggressive for this patient; add pharmacist review first" rows={2} />
                      <div className="d3-reject-btns">
                        <button className="d3-sbtn ghost" onClick={() => setRejectMode(false)} disabled={committing}>Cancel</button>
                        <button className="d3-sbtn danger" onClick={sendBack} disabled={committing}>{committing ? "Sending…" : "Reject & send back"}</button>
                      </div>
                    </div>
                  ) : (
                    <>
                      <div className="d3-signoff-status">
                        <b style={{ color: approvedCount ? "#3ddc97" : "var(--txt2)" }}>{approvedCount}</b> approved ·{" "}
                        <b style={{ color: rejectedCount ? "#ff5d6c" : "var(--txt2)" }}>{rejectedCount}</b> rejected ·{" "}
                        <b>{total - decided}</b> pending
                      </div>
                      <div className="d3-signoff-btns">
                        <button className="d3-sbtn ghost" onClick={() => setRejectMode(true)} disabled={committing}>Send back with feedback…</button>
                        <button className="d3-sbtn primary" onClick={signAndCommit} disabled={committing || decided < total}>
                          {committing ? "Committing…" : rejectedCount ? "Commit approved & drop rejected" : "Sign & commit to chart"}
                        </button>
                      </div>
                    </>
                  )}
                </div>
              )}
            </>
          )}
        </main>

        {/* ── Evidence / What-if ── */}
        {rightOpen ? (
          <aside className="d3-evid">
            <div className="d3-evid-bar">
              <div className="d3-evid-modes">
                <button className={mode === "evidence" ? "on" : ""} onClick={() => setMode("evidence")}>Evidence</button>
                <button className={mode === "whatif" ? "on" : ""} onClick={enterWhatIf} disabled={!sel}>What-if</button>
              </div>
              <button className="d3-collapse" onClick={() => setRightOpen(false)} title="Minimize panel">»</button>
            </div>

            {!sel && <div className="d3-blank small">No encounter selected.</div>}

            {sel && mode === "evidence" && result && (
              <>
                <div className="d3-evid-risk">
                  <div className="d3-evid-risk-l">
                    {riskViz === "dial"
                      ? <RiskDial value={result.risk_probability} band={result.risk_band} size={124} stroke={11} />
                      : <div className="d3-bignum" style={{ color: b.color }}>{(result.risk_probability * 100).toFixed(0)}<i>%</i><span>{b.label} risk</span></div>}
                  </div>
                  <div className="d3-evid-risk-r">
                    <span className="d3-mini-lbl">30-day readmission risk</span>
                    <div className="d3-risk-band" style={{ color: b.color }}>{b.label}</div>
                    <div className="d3-traj-sub">live model score · SHAP-explained below</div>
                  </div>
                </div>

                <div className="d3-evid-vitals">
                  {[["Inpatient", sel.inpatient], ["ER", sel.er], ["LOS", sel.los + "d"], ["Meds", sel.meds], ["Insulin", sel.insulin], ["A1C", sel.a1c || "—"]].map(([k, v]) => (
                    <div key={k} className="d3-ev"><span>{k}</span><b>{v}</b></div>
                  ))}
                </div>

                <div className="d3-evid-sec">
                  <div className="d3-evid-h">Why this risk · SHAP drivers</div>
                  {(result.shap_drivers || []).slice(0, 6).map((d, i) => {
                    const inc = d.direction === "increases";
                    const color = inc ? "#ff5d6c" : "#3ddc97";
                    const mag = Math.min(Math.abs(d.contribution) / 0.2, 1);
                    return (
                      <div className="d3-drv" key={i}>
                        <span className="d3-drv-name">{d.feature}</span>
                        <span className="d3-drv-bar"><span style={{ width: (mag * 100) + "%", background: color, marginLeft: inc ? "50%" : "auto", marginRight: inc ? "auto" : "50%" }} /></span>
                        <span className="d3-drv-val" style={{ color }}>{inc ? "+" : "−"}{Math.abs(d.contribution).toFixed(2)}</span>
                      </div>
                    );
                  })}
                </div>

                <div className="d3-evid-sec">
                  <button className="d3-evid-h toggle" onClick={() => setOpenTrace(!openTrace)}>Agent reasoning trace <span className="d3-chev">{openTrace ? "▾" : "▸"}</span></button>
                  {openTrace && (
                    <ol className="d3-trace">
                      {(result.trace || []).map((t, i) => {
                        const { role, body } = traceParts(t);
                        return <li key={i} className={traceClass(t)}><span className="d3-tr-role">{role}</span>{body}</li>;
                      })}
                    </ol>
                  )}
                </div>
              </>
            )}

            {sel && mode === "whatif" && (
              <div className="d3-wf">
                <div className="d3-wf-result">
                  <RiskDial value={simRisk} band={simBand} size={132} stroke={12} />
                  <div className="d3-wf-delta">
                    <div className="d3-wf-compare">
                      <span className="d3-wf-base">Baseline {(baseRisk * 100).toFixed(0)}%</span>
                      <span className="d3-wf-arrow">→</span>
                      <span className="d3-wf-sim" style={{ color: (BAND[simBand] || BAND.low).color }}>{(simRisk * 100).toFixed(0)}%</span>
                    </div>
                    <span className={"d3-wf-chip " + (simDelta <= -0.005 ? "down" : simDelta >= 0.005 ? "up" : "flat")}>
                      {simDelta >= 0.005 ? "▲ +" : simDelta <= -0.005 ? "▼ −" : "● "}{Math.abs(simDelta * 100).toFixed(0)} pts
                    </span>
                  </div>
                </div>
                {!wf ? <div className="d3-blank small">Loading encounter…</div> : (
                  <>
                    <div className="d3-wf-controls">
                      <WfStepper label="Prior inpatient visits" value={wf.number_inpatient} onDec={() => setWfK("number_inpatient", Math.max(0, wf.number_inpatient - 1))} onInc={() => setWfK("number_inpatient", wf.number_inpatient + 1)} />
                      <WfStepper label="Prior ER visits" value={wf.number_emergency} onDec={() => setWfK("number_emergency", Math.max(0, wf.number_emergency - 1))} onInc={() => setWfK("number_emergency", wf.number_emergency + 1)} />
                      <WfStepper label="Active medications" value={wf.num_medications} onDec={() => setWfK("num_medications", Math.max(0, wf.num_medications - 1))} onInc={() => setWfK("num_medications", wf.num_medications + 1)} />
                      <WfStepper label="Length of stay (days)" value={wf.time_in_hospital} onDec={() => setWfK("time_in_hospital", Math.max(1, wf.time_in_hospital - 1))} onInc={() => setWfK("time_in_hospital", wf.time_in_hospital + 1)} min={1} />
                      <WfSeg label="A1C result" value={wf.A1Cresult} options={["None", "Norm", ">7", ">8"]} onSet={(v) => setWfK("A1Cresult", v)} />
                      <WfSeg label="Insulin" value={wf.insulin} options={["No", "Down", "Steady", "Up"]} onSet={(v) => setWfK("insulin", v)} />
                    </div>
                    <div className="d3-wf-foot">
                      <div className="d3-wf-foot-btns">
                        <button className="d3-wf-reset" onClick={resetWf}>Reset to actual</button>
                        <button className="d3-sbtn primary sm" onClick={rescore} disabled={wfBusy}>{wfBusy ? "Scoring…" : "Re-score (live model)"}</button>
                      </div>
                      <span className="d3-wf-note">Hypothetical — re-runs the real model. Does not modify the chart.</span>
                    </div>
                  </>
                )}
              </div>
            )}
          </aside>
        ) : (
          <div className="d3-rail d3-rail-right" onClick={() => setRightOpen(true)} title="Expand panel">
            <button className="d3-rail-exp" onClick={() => setRightOpen(true)}>«</button>
            <span className="d3-rail-vtext">Evidence &amp; audit</span>
          </div>
        )}
      </div>
    </div>
  );
}

/* ============================================================ APP */
export default function App() {
  const [theme, setThemeState] = useState(() => localStorage.getItem("recase_theme") || "dark");
  const [authed, setAuthed] = useState(false);
  const [health, setHealth] = useState(null);
  const [reports, setReports] = useState([]);

  const setTheme = (t) => { setThemeState(t); try { localStorage.setItem("recase_theme", t); } catch {} };

  useEffect(() => {
    document.body.classList.toggle("theme-light", theme === "light");
  }, [theme]);

  useEffect(() => {
    api.health().then(setHealth).catch(() => {});
    api.monitoring().then((r) => setReports(r.reports || [])).catch(() => {});
  }, []);

  if (!authed) return <Login theme={theme} setTheme={setTheme} onSignIn={() => setAuthed(true)} />;
  return <Dashboard theme={theme} setTheme={setTheme} onLock={() => setAuthed(false)}
                    health={health} reports={reports} />;
}
