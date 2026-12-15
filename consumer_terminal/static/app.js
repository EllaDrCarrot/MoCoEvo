'use strict';
const $ = id => document.getElementById(id);

let info = null;
let session = null;
let busy = false;
let playing = false;
let pilotRunning = false;
let pilotCancelled = false;
let visibilityEpoch = 0;
let clientTiming = null;
let inspectStep = null; // null = live latest state; integer 0..history.length = replay state
let showGhosts = false;
let compareCache = {};

// Interactive 3D camera angles (degrees)
let camYaw = 38;
let camPitch = 28;
let dragging = false;
let dragStartX = 0;
let dragStartY = 0;
let dragStartYaw = 38;
let dragStartPitch = 28;

document.addEventListener('visibilitychange', () => visibilityEpoch++);

const ms = v => (v === null || v === undefined ? '—' : `${Number(v).toFixed(2)} ms`);
const vec = x => (x ? x.join(' × ') : '—');
const posStr = x => (x ? `(${x.join(', ')})` : '—');
const escapeHTML = x => String(x).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const FAMILY_LABELS = {
  cut_1: 'Cut-1',
  cut_2: 'Cut-2',
  pct_discrete: 'PCT-Discrete',
  rs: 'RS',
};

// Crisp academic palette for packed cuboids (top, right, left shaded faces + stroke)
const BOX_PALETTE = [
  ['#93c5fd', '#60a5fa', '#3b82f6', '#1e40af'], // Cobalt blue
  ['#6ee7b7', '#34d399', '#10b981', '#065f46'], // Emerald
  ['#c4b5fd', '#a78bfa', '#8b5cf6', '#4c1d95'], // Soft violet
  ['#7dd3fc', '#38bdf8', '#0284c7', '#075985'], // Sky cyan
  ['#a5b4fc', '#818cf8', '#6366f1', '#3730a3'], // Indigo
  ['#5eead4', '#2dd4bf', '#14b8a6', '#115e59'], // Teal
];
const LATEST_STYLE = ['#fde68a', '#fbbf24', '#f59e0b', '#9a3412']; // Warm amber highlight

async function api(path, body) {
  const response = await fetch(
    path,
    body === undefined
      ? { cache: 'no-store' }
      : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
  );
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || 'Local service request failed.');
  return value;
}

function setMessage(text, isError = false) {
  $('message').textContent = text;
  $('message').classList.toggle('error', isError);
}

function activeViewState() {
  if (!session) return { snapshot: null, stepRow: null, viewIndex: 0, totalSteps: 0, isReplay: false };
  const hist = session.history || [];
  const total = hist.length;
  if (inspectStep === null || inspectStep >= total) {
    return {
      snapshot: session.snapshot,
      stepRow: session.last_step,
      viewIndex: total,
      totalSteps: total,
      isReplay: false,
    };
  }
  if (inspectStep <= 0) {
    const firstItem = hist[0]?.item || session.snapshot?.current_item || null;
    return {
      snapshot: {
        bin_size: session.snapshot?.bin_size || [10, 10, 10],
        placed_items: [],
        step_index: 0,
        current_height: 0,
        current_item: firstItem,
        utilization: 0,
        done: false,
        termination_reason: null,
      },
      stepRow: null,
      viewIndex: 0,
      totalSteps: total,
      isReplay: true,
    };
  }
  const row = hist[inspectStep - 1];
  const nextItem = hist[inspectStep]?.item || null;
  const snap = { ...row.state_after, current_item: nextItem };
  return {
    snapshot: snap,
    stepRow: row,
    viewIndex: inspectStep,
    totalSteps: total,
    isReplay: true,
  };
}

function updateControls() {
  const histLen = session?.history?.length || 0;
  const viewIdx = inspectStep === null ? histLen : inspectStep;
  const canStep = !busy && !playing && !pilotRunning && !!session && !session.done && !session.closed;

  $('start').disabled = busy || pilotRunning || !info;
  $('compare-btn').disabled = busy || playing || pilotRunning || !info;
  $('policy-select').disabled = busy || pilotRunning || !info;
  $('case-select').disabled = busy || pilotRunning || !info;
  $('next').disabled = !canStep;
  $('auto').disabled = !canStep;
  $('run-end').disabled = !canStep;
  $('pause').disabled = !playing && !pilotRunning;
  $('export').disabled = busy || pilotRunning || !session;
  $('pilot').disabled = busy || pilotRunning || playing || !info;

  $('step-first').disabled = busy || !session || viewIdx <= 0;
  $('step-back').disabled = busy || !session || viewIdx <= 0;
  $('scrubber').disabled = busy || !session || histLen === 0;
  $('scrubber').max = String(histLen);
  $('scrubber').value = String(viewIdx);

  $('next').textContent = busy ? 'Computing…' : 'Place Next Item →';
  $('start').textContent = session ? 'Restart Session' : 'Start Session';
}

function project3D(x, y, z, binSize, yawDeg, pitchDeg) {
  const [W, D, H] = binSize;
  const cx = x - W / 2;
  const cy = y - D / 2;
  const cz = z - H / 2;
  const yr = (yawDeg * Math.PI) / 180;
  const pr = (pitchDeg * Math.PI) / 180;
  const cosY = Math.cos(yr), sinY = Math.sin(yr);
  const cosP = Math.cos(pr), sinP = Math.sin(pr);

  // Rotate around Z (yaw) then tilt (pitch)
  const rx = cx * cosY - cy * sinY;
  const ry = cx * sinY + cy * cosY;
  const rz = cz;

  const sx = rx;
  const sy = ry * sinP - rz * cosP;
  const depth = ry * cosP + rz * sinP; // larger = closer to camera? Let's keep depth increasing toward viewer
  const scale = 29.0 * (10 / Math.max(W, D, H));
  return [360 + sx * scale, 250 + sy * scale, depth];
}

function drawItemPreview(item) {
  const svg = $('item-preview');
  if (!item || !item.size) {
    svg.innerHTML = `<rect x="16" y="16" width="56" height="44" rx="8" fill="#e2e8f0" fill-opacity="0.5" stroke="#cbd5e1" stroke-dasharray="4 3"/>`;
    return;
  }
  const [w, d, h] = item.size;
  const m = Math.max(w, d, h, 1);
  const nw = (w / m) * 2.2, nd = (d / m) * 2.2, nh = (h / m) * 2.2;
  const proj = (x, y, z) => {
    const px = 44 + (x - y) * 12.5;
    const py = 54 + (x + y) * 6.5 - z * 13.5;
    return [px, py];
  };
  const pts = arr => arr.map(v => proj(...v).join(',')).join(' ');
  const top = pts([[0, 0, nh], [nw, 0, nh], [nw, nd, nh], [0, nd, nh]]);
  const right = pts([[nw, 0, 0], [nw, nd, 0], [nw, nd, nh], [nw, 0, nh]]);
  const left = pts([[0, nd, 0], [nw, nd, 0], [nw, nd, nh], [0, nd, nh]]);
  svg.innerHTML =
    `<polygon points="${left}" fill="#2563eb" stroke="#1e3a8a" stroke-width="1.1" stroke-linejoin="round"/>` +
    `<polygon points="${right}" fill="#60a5fa" stroke="#1e3a8a" stroke-width="1.1" stroke-linejoin="round"/>` +
    `<polygon points="${top}" fill="#bfdbfe" stroke="#1e3a8a" stroke-width="1.1" stroke-linejoin="round"/>`;
}

function drawScene(state, stepRow) {
  const binSize = state?.bin_size || [10, 10, 10];
  const [W, D, H] = binSize;
  const placements = state?.placed_items || [];
  const proj = (x, y, z) => project3D(x, y, z, binSize, camYaw, camPitch);
  const pt2 = v => {
    const p = proj(...v);
    return `${p[0].toFixed(1)},${p[1].toFixed(1)}`;
  };
  const poly = verts => verts.map(pt2).join(' ');
  const line = (a, b, color, width = 1, dashed = false) => {
    const pa = proj(...a), pb = proj(...b);
    return `<line x1="${pa[0].toFixed(1)}" y1="${pa[1].toFixed(1)}" x2="${pb[0].toFixed(1)}" y2="${pb[1].toFixed(1)}" stroke="${color}" stroke-width="${width}" ${dashed ? 'stroke-dasharray="4 4"' : ''}/>`;
  };

  let svg = '';
  // Floor polygon + 10x10 grid
  svg += `<polygon points="${poly([[0, 0, 0], [W, 0, 0], [W, D, 0], [0, D, 0]])}" fill="#e8eef5" stroke="#94a3b8" stroke-width="1.1"/>`;
  for (let i = 1; i < W; i++) svg += line([i, 0, 0], [i, D, 0], '#cbd5e1', 0.65);
  for (let j = 1; j < D; j++) svg += line([0, j, 0], [W, j, 0], '#cbd5e1', 0.65);

  // Determine camera view direction vector for visible face culling
  const yr = (camYaw * Math.PI) / 180;
  const pr = (camPitch * Math.PI) / 180;
  // Camera direction from origin toward eye in world coords
  const camVec = [Math.sin(yr) * Math.cos(pr), Math.cos(yr) * Math.cos(pr), Math.sin(pr)];

  // Back bin edges (behind items)
  const corners = [
    [0, 0, 0], [W, 0, 0], [W, D, 0], [0, D, 0],
    [0, 0, H], [W, 0, H], [W, D, H], [0, D, H],
  ];
  const allEdges = [
    [0, 1], [1, 2], [2, 3], [3, 0],
    [4, 5], [5, 6], [6, 7], [7, 4],
    [0, 4], [1, 5], [2, 6], [3, 7],
  ];
  const cornerDepth = corners.map(c => proj(...c)[2]);
  const minDepth = Math.min(...cornerDepth);
  allEdges.forEach(([i, j]) => {
    const isBack = cornerDepth[i] <= minDepth + 0.5 || cornerDepth[j] <= minDepth + 0.5;
    if (isBack) svg += line(corners[i], corners[j], '#94a3b8', 1.0, true);
  });

  // Exact painter's order for axis-aligned boxes relative to camera direction
  const sx = camVec[0] >= 0 ? 1 : -1;
  const sy = camVec[1] >= 0 ? 1 : -1;
  const sz = camVec[2] >= 0 ? 1 : -1;

  const lastId = placements.length ? placements[placements.length - 1].item_id : null;
  const items = placements.map((p, idx) => {
    const [x, y, z] = p.position;
    const [w, d, h] = p.oriented_size;
    return {
      p, idx, x, y, z, w, d, h,
      x0: x, x1: x + w, y0: y, y1: y + d, z0: z, z1: z + h,
      depth: proj(x + w / 2, y + d / 2, z + h / 2)[2],
    };
  });

  // Topological sort using exact axis-aligned separating planes (Kahn's algorithm)
  const n = items.length;
  const adj = Array.from({ length: n }, () => []);
  const indeg = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const a = items[i];
    for (let j = i + 1; j < n; j++) {
      const b = items[j];
      // Does a strictly precede b along camera ray?
      let aBehindB = false;
      let bBehindA = false;
      if (sx > 0) {
        if (a.x1 <= b.x0) aBehindB = true;
        else if (b.x1 <= a.x0) bBehindA = true;
      } else {
        if (b.x1 <= a.x0) aBehindB = true;
        else if (a.x1 <= b.x0) bBehindA = true;
      }
      if (!aBehindB && !bBehindA) {
        if (sy > 0) {
          if (a.y1 <= b.y0) aBehindB = true;
          else if (b.y1 <= a.y0) bBehindA = true;
        } else {
          if (b.y1 <= a.y0) aBehindB = true;
          else if (a.y1 <= b.y0) bBehindA = true;
        }
      }
      if (!aBehindB && !bBehindA) {
        if (sz > 0) {
          if (a.z1 <= b.z0) aBehindB = true;
          else if (b.z1 <= a.z0) bBehindA = true;
        } else {
          if (b.z1 <= a.z0) aBehindB = true;
          else if (a.z1 <= b.z0) bBehindA = true;
        }
      }
      if (aBehindB) { adj[i].push(j); indeg[j]++; }
      else if (bBehindA) { adj[j].push(i); indeg[i]++; }
    }
  }
  const queue = [];
  for (let i = 0; i < n; i++) if (indeg[i] === 0) queue.push(i);
  const sorted = [];
  while (queue.length) {
    queue.sort((i, j) => items[i].depth - items[j].depth);
    const u = queue.shift();
    sorted.push(items[u]);
    for (const v of adj[u]) {
      indeg[v]--;
      if (indeg[v] === 0) queue.push(v);
    }
  }
  if (sorted.length < n) {
    const used = new Set(sorted);
    items.filter(it => !used.has(it)).sort((a, b) => a.depth - b.depth).forEach(it => sorted.push(it));
  }

  for (const item of sorted) {
    const { p, x, y, z, w, d, h } = item;
    const isLatest = p.item_id === lastId;
    const pal = isLatest ? LATEST_STYLE : BOX_PALETTE[p.item_id % BOX_PALETTE.length];
    const stroke = pal[3];
    const sw = isLatest ? 1.35 : 0.85;

    const faces = [];
    // +Z (top)
    if (camVec[2] >= -0.05) {
      faces.push({ verts: [[x, y, z + h], [x + w, y, z + h], [x + w, y + d, z + h], [x, y + d, z + h]], fill: pal[0] });
    }
    // +X or -X
    if (camVec[0] >= 0) {
      faces.push({ verts: [[x + w, y, z], [x + w, y + d, z], [x + w, y + d, z + h], [x + w, y, z + h]], fill: pal[1] });
    } else {
      faces.push({ verts: [[x, y, z], [x, y + d, z], [x, y + d, z + h], [x, y, z + h]], fill: pal[1] });
    }
    // +Y or -Y
    if (camVec[1] >= 0) {
      faces.push({ verts: [[x, y + d, z], [x + w, y + d, z], [x + w, y + d, z + h], [x, y + d, z + h]], fill: pal[2] });
    } else {
      faces.push({ verts: [[x, y, z], [x + w, y, z], [x + w, y, z + h], [x, y, z + h]], fill: pal[2] });
    }

    svg += `<g><title>Item #${p.item_id}: ${vec(p.oriented_size)} at ${posStr(p.position)}</title>`;
    for (const f of faces) {
      svg += `<polygon points="${poly(f.verts)}" fill="${f.fill}" stroke="${stroke}" stroke-width="${sw}" stroke-linejoin="round"/>`;
    }
    svg += `</g>`;
  }

  // Optional Top-K Legal Candidate Wireframe Ghosts (runner-ups from S*)
  if (showGhosts && stepRow?.top_candidates?.length) {
    const runners = stepRow.top_candidates.filter(c => !c.is_selected).slice(0, 3);
    for (const c of runners) {
      const [x, y, z] = c.position;
      const [w, d, h] = c.oriented_size;
      const gCorners = [
        [x, y, z], [x + w, y, z], [x + w, y + d, z], [x, y + d, z],
        [x, y, z + h], [x + w, y, z + h], [x + w, y + d, z + h], [x, y + d, z + h],
      ];
      svg += `<polygon points="${poly([gCorners[4], gCorners[5], gCorners[6], gCorners[7]])}" fill="rgba(16,185,129,0.13)" stroke="#059669" stroke-width="1.15" stroke-dasharray="3 2"/>`;
      [[0, 4], [1, 5], [2, 6], [3, 7], [0, 1], [1, 2], [2, 3], [3, 0]].forEach(([a, b]) => {
        svg += line(gCorners[a], gCorners[b], '#059669', 0.9, true);
      });
    }
  }

  // Front bin wireframe edges
  allEdges.forEach(([i, j]) => {
    const isBack = cornerDepth[i] <= minDepth + 0.5 || cornerDepth[j] <= minDepth + 0.5;
    if (!isBack) svg += line(corners[i], corners[j], '#475569', 1.25, false);
  });

  // Axis annotations offset cleanly outside the bin wireframe
  const axisPts = [
    [[W + 0.65, 0, 0], `X=${W}`, 'start'],
    [[0, D + 0.75, 0], `Y=${D}`, 'end'],
    [[0, 0, H + 0.55], `Z=${H}`, 'middle'],
  ];
  for (const [pt, label, anchor] of axisPts) {
    const q = proj(...pt);
    svg += `<text x="${q[0].toFixed(1)}" y="${(q[1] + 4).toFixed(1)}" text-anchor="${anchor}" font-size="11" font-weight="700" fill="#475569">${label}</text>`;
  }

  $('scene').innerHTML = svg;
  $('scene').setAttribute(
    'aria-label',
    `3D container view with ${placements.length} placed items and ${((state?.utilization || 0) * 100).toFixed(2)}% utilization`
  );
}

function renderCandidateBars(stepRow) {
  const container = $('candidate-bars');
  const cands = stepRow?.top_candidates || [];
  if (!cands.length) {
    container.innerHTML = `<p class="empty-mini">${
      stepRow ? 'No scorer ranking recorded for this terminal step.' : 'Step forward to inspect real-time S* scores over legal candidates.'
    }</p>`;
    return;
  }
  const scores = cands.map(c => c.score);
  const maxS = Math.max(...scores);
  const minS = Math.min(...scores);
  const span = Math.max(maxS - minS, 1e-6);

  container.innerHTML = cands.map((c, idx) => {
    const norm = maxS === minS ? 100 : 22 + ((c.score - minS) / span) * 78;
    const tag = c.is_selected ? '★ ' : `#${idx + 1} `;
    return `
      <div class="cand-row ${c.is_selected ? 'cand-win' : ''}">
        <div class="cand-top">
          <span class="cand-label">${tag}${posStr(c.position)} [${c.oriented_size.join('×')}]</span>
          <span class="cand-score">${c.score.toFixed(3)}</span>
        </div>
        <div class="cand-track"><div class="cand-fill" style="width:${norm.toFixed(1)}%"></div></div>
      </div>`;
  }).join('');
}

function renderCompareBars(caseId) {
  const container = $('compare-bars');
  const data = compareCache[caseId];
  if (!data) {
    $('compare-status').textContent = 'On Demand';
    container.innerHTML = `<p class="empty-mini">Click &ldquo;Compare Local Policies&rdquo; to benchmark Classical OR, EoH, and MoCoEvo locally on this stream.</p>`;
    return;
  }
  $('compare-status').textContent = 'Real Local Run';
  const activePolicy = $('policy-select').value;
  const colorFor = cat => {
    if (cat === 'MoCoEvo') return '#0f766e';
    if (cat === 'Single-Module LLM') return '#2563eb';
    return '#64748b';
  };
  container.innerHTML = data.results.map(r => {
    const pct = (r.utilization * 100).toFixed(1);
    const active = r.policy_id === activePolicy ? 'cmp-active' : '';
    return `
      <div class="cmp-row ${active}" data-switch-policy="${escapeHTML(r.policy_id)}" title="Click to switch active policy to ${escapeHTML(r.name)}">
        <div class="cmp-top">
          <span class="cmp-name">${escapeHTML(r.short_name)}</span>
          <span class="cmp-val">${pct}%</span>
        </div>
        <div class="cmp-track"><div class="cmp-fill" style="width:${Math.min(100, r.utilization * 100).toFixed(1)}%;background:${colorFor(r.category)}"></div></div>
        <div class="cmp-sub">
          <span>${r.placed_count} items placed</span>
          <span>${r.avg_step_ms.toFixed(1)} ms/step</span>
        </div>
      </div>`;
  }).join('');

  container.querySelectorAll('.cmp-row').forEach(el => {
    el.addEventListener('click', async () => {
      const pid = el.getAttribute('data-switch-policy');
      if (pid && !busy && !playing) {
        $('policy-select').value = pid;
        updatePolicyMeta();
        await loadCase($('case-select').value, pid);
      }
    });
  });
}

function updatePolicyMeta() {
  if (!info) return;
  const pid = $('policy-select').value;
  const pol = info.policies.find(p => p.id === pid);
  if (!pol) return;
  $('policy-category').textContent = `${pol.category} · ${pol.backbone}`;
  $('policy-val560').textContent = pol.val560 ? `Val560: ${(pol.val560 * 100).toFixed(2)}%` : 'Local Policy';
}

function render() {
  const { snapshot: s, stepRow: last, viewIndex, totalSteps, isReplay } = activeViewState();
  const item = s?.current_item;
  const caseId = session?.case_id || $('case-select').value;
  const unseenMeta = info?.unseen_cases?.find(c => c.instance_id === caseId);
  const devMeta = info?.cases?.find(c => c.instance_id === caseId);
  const family = unseenMeta?.family || devMeta?.family || '';
  const famLabel = FAMILY_LABELS[family] || family.toUpperCase();

  // Header & badges
  if (session) {
    const numId = session.case_id.split('-').at(-1);
    $('scene-title').textContent = `${famLabel} · #${numId}`;
    $('scene-subtitle').textContent = `Active Policy: ${session.policy_name}`;
  } else {
    $('scene-title').textContent = 'Ready to Pack';
    $('scene-subtitle').textContent = 'Select a frozen local policy and item stream, then step or auto-pack offline.';
  }

  $('stream-badge').textContent = unseenMeta ? 'UNSEEN NON-800' : 'DEV96 VERIFIED';
  $('stream-badge').className = `pill ${unseenMeta ? 'pill-unseen' : 'pill-dev'}`;

  $('phase').textContent = isReplay
    ? `Replay Step ${viewIndex}`
    : session?.done
      ? 'Episode Complete'
      : playing
        ? 'Auto-Packing'
        : session
          ? 'Online Stepping'
          : 'Standby';

  // KPI strip
  $('utilization').innerHTML = `${((s?.utilization || 0) * 100).toFixed(2)}<small>%</small>`;
  $('placed').innerHTML = `${s?.placed_items?.length || 0}<small>items</small>`;
  const decMs = last?.timing?.decision_ms;
  $('decision-kpi').innerHTML = `${decMs === null || decMs === undefined ? '—' : decMs.toFixed(2)}<small>ms</small>`;
  $('legal-kpi').innerHTML = `${last ? last.legal_candidates : '—'}<small>valid</small>`;

  // Arrival item card
  drawItemPreview(item);
  $('item-size').textContent = item ? vec(item.size) : session?.done ? 'Stream Ended' : 'Waiting…';
  $('item-id').textContent = item
    ? `Item #${item.item_id} · Next to Place`
    : session?.done
      ? 'Inspect replay slider or compare policies'
      : 'Start session to receive Item #0';
  if (item && item.size) {
    const ivol = item.size[0] * item.size[1] * item.size[2];
    const bvol = (s?.bin_size || [10, 10, 10]).reduce((a, b) => a * b, 1);
    $('item-vol').textContent = `Volume: ${ivol} u³ (${((ivol / bvol) * 100).toFixed(1)}% of bin)`;
  } else {
    $('item-vol').textContent = 'Volume: —';
  }

  // When episode ended via empty_output, inspect the last placed step for inspector richness
  const displayStep = (last && !last.selected && session?.history?.length > 1)
    ? [...session.history].reverse().find(r => r.selected) || last
    : last;

  // Committed placement & latencies
  $('position').textContent = posStr(displayStep?.selected?.position);
  $('orientation').textContent = vec(displayStep?.selected?.oriented_size);
  $('candidates').textContent = displayStep ? `${displayStep.raw_candidates} → ${displayStep.legal_candidates}` : '—';
  if (displayStep?.timing) {
    const g = displayStep.timing.generator_call_ms;
    const sc = displayStep.timing.scorer_call_ms;
    $('step-latency').textContent = `${g != null ? g.toFixed(2) : '—'} / ${sc != null ? sc.toFixed(2) : '—'} ms`;
  } else {
    $('step-latency').textContent = '—';
  }

  // Candidate S* bar chart
  renderCandidateBars(displayStep);

  // Scrubber state
  $('scrubber-label').textContent = `Step ${viewIndex} / ${totalSteps}`;
  $('scrubber-mode').textContent = isReplay ? 'REPLAY' : 'LIVE';
  $('scrubber-mode').classList.toggle('replay', isReplay);

  // Draw 3D scene
  drawScene(s, last);

  // Telemetry panel
  $('metric-g').textContent = ms(last?.timing?.generator_call_ms);
  $('metric-s').textContent = last && last.timing?.scorer_invocations === 0 ? 'Skipped' : ms(last?.timing?.scorer_call_ms);
  $('metric-decision').textContent = ms(last?.timing?.decision_ms);
  $('metric-request').textContent = ms(clientTiming?.request_ms);
  $('metric-render').textContent = ms(clientTiming?.render_js_ms);
  $('metric-ui').textContent = clientTiming && !clientTiming.ui_valid ? 'Invalid (hidden)' : ms(clientTiming?.ui_response_ms);

  // Audit history table
  const rows = session?.history || [];
  $('history-count').textContent = `${rows.length} decision${rows.length === 1 ? '' : 's'}`;
  $('history').innerHTML = rows.length
    ? [...rows].reverse().map(r => {
        const isAct = r.step_index + 1 === viewIndex ? 'row-active' : '';
        const dms = r.timing?.decision_ms != null ? r.timing.decision_ms.toFixed(2) : '—';
        return `<tr class="${isAct}" data-step="${r.step_index + 1}">
          <td>${r.step_index + 1}</td>
          <td class="mono">${escapeHTML(vec(r.item.size))}</td>
          <td class="mono">${escapeHTML(posStr(r.selected?.position))}</td>
          <td class="mono">${escapeHTML(vec(r.selected?.oriented_size))}</td>
          <td class="mono">${r.legal_candidates}</td>
          <td class="mono">${dms}</td>
          <td class="${r.selected ? 'status-ok' : 'status-stop'}">${r.selected ? 'Placed' : 'Stopped'}</td>
        </tr>`;
      }).join('')
    : '<tr><td colspan="7" class="empty-row">Start a session to record deterministic step decisions.</td></tr>';

  $('history').querySelectorAll('tr[data-step]').forEach(tr => {
    tr.style.cursor = 'pointer';
    tr.addEventListener('click', () => {
      const idx = Number(tr.getAttribute('data-step'));
      inspectStep = idx >= rows.length ? null : idx;
      render();
    });
  });

  renderCompareBars(caseId);
  updateControls();
}

function doneMessage() {
  const reason = session.snapshot.termination_reason;
  const pct = ((session.snapshot.utilization || 0) * 100).toFixed(2);
  const count = session.snapshot.placed_items?.length || 0;
  if (reason === 'all_items_placed') {
    return `Episode complete: all ${count} items packed (${pct}% utilization).`;
  }
  if (['empty_output', 'all_candidates_invalid', 'no_feasible_candidate'].includes(reason)) {
    return `Episode terminated (${count} items placed, ${pct}% utilization): no legal placement for arriving item.`;
  }
  return `Episode stopped (${reason}): ${count} items placed (${pct}% utilization).`;
}

async function loadCase(caseId, policyId) {
  playing = false;
  busy = true;
  inspectStep = null;
  updateControls();
  setMessage('Initializing isolated local Python worker…');
  try {
    session = await api('/api/session', { case_id: caseId, policy_id: policyId || $('policy-select').value });
    clientTiming = null;
    setMessage('Local worker ready. Click "Place Next Item", "Auto Play", or "Finish All".');
    return true;
  } catch (e) {
    setMessage(e.message, true);
    return false;
  } finally {
    busy = false;
    render();
  }
}

function paintOpportunity() {
  if (document.visibilityState !== 'visible') return Promise.resolve(false);
  return new Promise(resolve => {
    let finished = false;
    const finish = value => { if (!finished) { finished = true; clearTimeout(timer); resolve(value); } };
    const timer = setTimeout(() => finish(false), 750);
    requestAnimationFrame(() => requestAnimationFrame(() => finish(true)));
  });
}

async function step() {
  if (busy || !session || session.done || session.closed) return false;
  inspectStep = null;
  const began = performance.now(), epoch = visibilityEpoch, visibility = document.visibilityState;
  busy = true;
  updateControls();
  setMessage('Executing frozen (G*, S*) policy locally…');
  try {
    const reqStart = performance.now();
    session = await api('/api/step', { session_id: session.session_id, revision: session.revision });
    const requestMs = performance.now() - reqStart;
    clientTiming = null;
    if (session.done) {
      playing = false;
      setMessage(doneMessage());
    } else {
      const sel = session.last_step?.selected;
      setMessage(sel
        ? `Placed Item #${sel.item_id} at ${posStr(sel.position)} with orientation ${vec(sel.oriented_size)}.`
        : 'Step completed.');
    }
    const renderStart = performance.now();
    render();
    const renderMs = performance.now() - renderStart;
    const frameReady = await paintOpportunity();
    const valid = frameReady && epoch === visibilityEpoch && visibility === 'visible' && document.visibilityState === 'visible';
    const uiMs = valid ? performance.now() - began : null;
    clientTiming = {
      revision: session.revision,
      request_ms: requestMs,
      render_js_ms: renderMs,
      ui_response_ms: uiMs,
      ui_valid: valid,
      visibility: `${visibility}/${document.visibilityState}`,
      invalid_reason: valid ? '' : frameReady ? 'visibility_changed_or_hidden' : 'frame_timeout_or_hidden',
    };
    $('metric-request').textContent = ms(requestMs);
    $('metric-render').textContent = ms(renderMs);
    $('metric-ui').textContent = valid ? ms(uiMs) : 'Invalid (hidden)';
    await api('/api/client-timing', { session_id: session.session_id, ...clientTiming });
    return true;
  } catch (e) {
    playing = false;
    pilotCancelled = true;
    setMessage(e.message, true);
    try { session = await api('/api/state'); } catch (_) {}
    return false;
  } finally {
    busy = false;
    updateControls();
  }
}

async function runToEnd(maxSteps = null) {
  if (busy || !session || session.done || session.closed) return false;
  inspectStep = null;
  busy = true;
  updateControls();
  setMessage(maxSteps ? `Running ${maxSteps} deterministic steps locally…` : 'Running full episode deterministically offline…');
  try {
    const payload = { session_id: session.session_id, revision: session.revision };
    if (maxSteps !== null) payload.max_steps = maxSteps;
    session = await api('/api/run-to-end', payload);
    if (session.done) {
      setMessage(doneMessage());
    } else {
      const sel = session.last_step?.selected;
      setMessage(sel
        ? `Advanced to step ${session.history.length}: placed Item #${sel.item_id} at ${posStr(sel.position)}.`
        : `Advanced to step ${session.history.length}.`);
    }
    return true;
  } catch (e) {
    setMessage(e.message, true);
    return false;
  } finally {
    busy = false;
    render();
  }
}

async function runComparison(caseId) {
  if (busy || !caseId) return;
  busy = true;
  $('compare-status').textContent = 'Running…';
  updateControls();
  setMessage('Benchmarking 4 local policies offline (0 LLM calls)…');
  try {
    const res = await api('/api/compare', {
      case_id: caseId,
      policy_ids: ['heightmap_contact', 'eoh_deepseek', 'mocoevo_ds_s12', 'mocoevo_gpt'],
    });
    compareCache[caseId] = res;
    setMessage('Local policy comparison complete. Click any bar to switch the 3D view.');
  } catch (e) {
    setMessage(e.message, true);
  } finally {
    busy = false;
    render();
  }
}

function showLatencyReport(report) {
  $('pilot-status').textContent = `Latest pilot: ${report.case_count} cases / ${report.decision_count} decisions (${report.valid_ui_count} valid UI). Median decision: ${ms(report.statistics_ms.decision_ms.median)}, UI proxy: ${ms(report.statistics_ms.ui_response_ms.median)}.`;
}

// Event wiring
$('start').addEventListener('click', () => loadCase($('case-select').value, $('policy-select').value));
$('compare-btn').addEventListener('click', () => runComparison($('case-select').value));
$('next').addEventListener('click', step);
$('run-end').addEventListener('click', () => runToEnd(null));

$('auto').addEventListener('click', async () => {
  playing = true;
  inspectStep = null;
  render();
  while (playing && session && !session.done && !session.closed) {
    await step();
    if (playing) await new Promise(r => setTimeout(r, 260));
  }
  render();
});

$('pause').addEventListener('click', () => {
  playing = false;
  pilotCancelled = true;
  updateControls();
  setMessage(busy ? 'Pausing after current step finishes…' : 'Paused. Continue step-by-step or scrub replay.');
});

$('step-first').addEventListener('click', () => { inspectStep = 0; render(); });
$('step-back').addEventListener('click', () => {
  const total = session?.history?.length || 0;
  const cur = inspectStep === null ? total : inspectStep;
  inspectStep = Math.max(0, cur - 1);
  render();
});
$('scrubber').addEventListener('input', e => {
  const val = Number(e.target.value);
  const total = session?.history?.length || 0;
  inspectStep = val >= total ? null : val;
  render();
});

$('policy-select').addEventListener('change', () => {
  updatePolicyMeta();
  if (session) setMessage('Policy changed. Click "Restart Session" to evaluate with the new frozen (G*, S*).');
  renderCompareBars($('case-select').value);
});

$('case-select').addEventListener('change', () => {
  if (session) setMessage('Stream changed. Click "Restart Session" to load the selected instance.');
  renderCompareBars($('case-select').value);
});

$('ghost-toggle').addEventListener('click', () => {
  showGhosts = !showGhosts;
  $('ghost-toggle').textContent = showGhosts ? 'Ghosts: On' : 'Ghosts: Off';
  $('ghost-toggle').classList.toggle('active', showGhosts);
  render();
});

document.querySelectorAll('.cam-btn[data-cam]').forEach(btn => {
  btn.addEventListener('click', () => {
    const mode = btn.getAttribute('data-cam');
    if (mode === 'iso') { camYaw = 38; camPitch = 28; }
    else if (mode === 'side') { camYaw = 16; camPitch = 14; }
    else if (mode === 'top') { camYaw = 45; camPitch = 68; }
    document.querySelectorAll('.cam-btn[data-cam]').forEach(b => b.classList.toggle('active', b === btn));
    render();
  });
});

// Interactive 3D Orbit Drag on SVG
$('scene').addEventListener('pointerdown', e => {
  dragging = true;
  dragStartX = e.clientX;
  dragStartY = e.clientY;
  dragStartYaw = camYaw;
  dragStartPitch = camPitch;
  $('scene').setPointerCapture(e.pointerId);
});
$('scene').addEventListener('pointermove', e => {
  if (!dragging) return;
  camYaw = dragStartYaw + (e.clientX - dragStartX) * 0.55;
  camPitch = Math.max(8, Math.min(82, dragStartPitch + (e.clientY - dragStartY) * 0.45));
  document.querySelectorAll('.cam-btn[data-cam]').forEach(b => b.classList.remove('active'));
  const { snapshot, stepRow } = activeViewState();
  drawScene(snapshot, stepRow);
});
$('scene').addEventListener('pointerup', () => { dragging = false; });
$('scene').addEventListener('pointercancel', () => { dragging = false; });

$('export').addEventListener('click', async () => {
  if (!session) return;
  try {
    const record = await api(`/api/export?session_id=${encodeURIComponent(session.session_id)}`);
    const blob = new Blob([JSON.stringify(record, null, 2)], { type: 'application/json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `mocoevo-session-${session.session_id.slice(0, 8)}.json`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
    setMessage('Exported deterministic session replay JSON.');
  } catch (e) {
    setMessage(e.message, true);
  }
});

$('pilot').addEventListener('click', async () => {
  if (busy || playing || pilotRunning) return;
  pilotRunning = true;
  pilotCancelled = false;
  updateControls();
  const ids = [];
  try {
    const plan = await api('/api/pilot-plan');
    $('policy-select').value = 'default';
    updatePolicyMeta();
    for (const [idx, c] of plan.cases.entries()) {
      if (pilotCancelled) break;
      $('pilot-status').textContent = `Running pilot ${idx + 1}/4 (${c.family.toUpperCase()}) — keep tab foregrounded.`;
      $('case-select').value = c.instance_id;
      if (!await loadCase(c.instance_id, 'default')) throw new Error('Pilot session failed to start.');
      while (!pilotCancelled && !session.done) {
        if (!await step()) break;
      }
      if (pilotCancelled) break;
      ids.push(session.session_id);
    }
    if (ids.length !== 4) {
      $('pilot-status').textContent = 'Pilot stopped early; partial sessions preserved without summary report.';
      return;
    }
    const report = await api('/api/pilot-report', {
      session_ids: ids,
      client: {
        user_agent: navigator.userAgent,
        viewport: `${innerWidth}×${innerHeight}`,
        device_pixel_ratio: devicePixelRatio,
        hardware_concurrency: navigator.hardwareConcurrency,
      },
    });
    showLatencyReport(report);
    setMessage('4-family local latency pilot complete; artifacts saved locally.');
  } catch (e) {
    $('pilot-status').textContent = `Pilot failed: ${e.message}`;
    setMessage(e.message, true);
  } finally {
    pilotRunning = false;
    render();
  }
});

// Bootstrap
(async () => {
  const params = new URLSearchParams(window.location.search);
  if (params.get('view') === 'hero') document.body.classList.add('view-hero');
  if (params.has('yaw')) camYaw = Number(params.get('yaw')) || 38;
  if (params.has('pitch')) camPitch = Number(params.get('pitch')) || 28;
  if (params.get('ghosts') === '1') {
    showGhosts = true;
    $('ghost-toggle').textContent = 'Ghosts: On';
    $('ghost-toggle').classList.add('active');
  }

  drawScene();
  drawItemPreview(null);

  try {
    info = await api('/api/info');

    // Populate Policies grouped by category
    const catOrder = ['MoCoEvo', 'Single-Module LLM', 'Classical OR'];
    for (const cat of catOrder) {
      const groupPolicies = info.policies.filter(p => p.category === cat);
      if (!groupPolicies.length) continue;
      const grp = document.createElement('optgroup');
      grp.label = cat;
      for (const p of groupPolicies) {
        const opt = document.createElement('option');
        opt.value = p.id;
        opt.textContent = p.name;
        grp.append(opt);
      }
      $('policy-select').append(grp);
    }
    $('policy-select').value = params.get('policy') || info.policies[0]?.id || 'default';
    updatePolicyMeta();

    // Populate Cases: Unseen Non-800 Showcase first, then Dev96
    if (info.unseen_cases?.length) {
      const grp = document.createElement('optgroup');
      grp.label = 'Unseen Non-800 Hard Cases (Zero-Leakage)';
      for (const c of info.unseen_cases) {
        const opt = document.createElement('option');
        opt.value = c.instance_id;
        opt.textContent = c.label || `${FAMILY_LABELS[c.family] || c.family} · ${c.instance_id.split('-').at(-1)}`;
        grp.append(opt);
      }
      $('case-select').append(grp);
    }
    for (const fam of Object.keys(FAMILY_LABELS)) {
      const famCases = info.cases.filter(c => c.family === fam);
      if (!famCases.length) continue;
      const grp = document.createElement('optgroup');
      grp.label = `Dev96 Verification · ${FAMILY_LABELS[fam]}`;
      for (const c of famCases) {
        const opt = document.createElement('option');
        opt.value = c.instance_id;
        opt.textContent = `${FAMILY_LABELS[fam]} · #${c.instance_id.split('-').at(-1)}`;
        grp.append(opt);
      }
      $('case-select').append(grp);
    }

    const reqCase = params.get('case');
    if (reqCase) $('case-select').value = reqCase;

    const check = await api('/api/check');
    $('check-link').textContent = check.status === 'passed'
      ? `${check.passed}/${check.case_count} Bit-Exact Verified ↗`
      : 'Parity Audit Log ↗';

    const reports = await api('/api/measurements');
    if (reports.latency) showLatencyReport(reports.latency);
    if (reports.memory) {
      $('memory-status').textContent = `Win32 memory audit: ${reports.memory.case_count} cases (${reports.memory.sample_count} samples), max combined WS ${(reports.memory.observed_max_bytes.sum_working_set_bytes / 1048576).toFixed(2)} MiB.`;
    }

    // Auto-run via URL params for deterministic reproducible showcase / screenshots
    const reqRun = params.get('run');
    const reqCompare = params.get('compare') === '1';
    if (reqCase || reqRun) {
      const cid = $('case-select').value;
      const pid = $('policy-select').value;
      if (reqCompare) await runComparison(cid);
      const ok = await loadCase(cid, pid);
      if (ok && reqRun) {
        if (reqRun === 'end') {
          await runToEnd(null);
        } else {
          const n = parseInt(reqRun, 10);
          if (n > 0) await runToEnd(n);
        }
      }
    } else {
      session = await api('/api/state');
      if (session) {
        $('case-select').value = session.case_id;
        if (session.policy_id) $('policy-select').value = session.policy_id;
        updatePolicyMeta();
        setMessage(session.done ? doneMessage() : 'Resumed active local session.');
      }
      render();
    }
    document.body.dataset.ready = '1';
  } catch (e) {
    setMessage(`Initialization failed: ${e.message}`, true);
    document.body.dataset.ready = 'error';
  }
})();
