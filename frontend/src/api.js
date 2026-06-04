// In dev, calls go to /api/* and Vite proxies them to the backend. In a built
// deployment, set VITE_API_BASE (e.g. the docker-compose api URL).
const BASE = import.meta.env.VITE_API_BASE ?? "/api";

async function getJSON(path) {
  const r = await fetch(`${BASE}${path}`);
  if (!r.ok) throw new Error(`${path} -> ${r.status}`);
  return r.json();
}

async function postJSON(path, body) {
  const r = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`${path} -> ${r.status}`);
  return r.json();
}

export const api = {
  health: () => getJSON("/health"),
  patients: (n = 12) => getJSON(`/patients?n=${n}`),
  encounter: (rid) => getJSON(`/encounter/${rid}`),
  score: (rid) => postJSON("/score", { rid }),
  scoreData: (data) => postJSON("/score", { data }),
  // human_review=true pauses high/medium-risk plans at the clinician gate.
  coordinate: (rid, { humanReview = false } = {}) =>
    postJSON(`/coordinate?human_review=${humanReview}`, { rid }),
  coordinateData: (data, { humanReview = false } = {}) =>
    postJSON(`/coordinate?human_review=${humanReview}`, { data }),
  // Resume a paused run with the clinician's decision
  // ({status:"approved"|"rejected"|"modified", comment?, actions?}).
  coordinateReview: (threadId, decision) =>
    postJSON(`/coordinate/${threadId}/review`, decision),
  interventions: (pid) => getJSON(`/interventions/${pid}`),
  monitoring: () => getJSON("/monitoring"),
  reportUrl: (name) => `${BASE}/monitoring/${name}`,
};
