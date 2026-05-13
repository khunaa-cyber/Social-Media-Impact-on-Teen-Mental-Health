/* ══════════════════════════════════════════
   Student Stress Detection — Frontend JS v3
   ══════════════════════════════════════════ */

const GAUGE_LEN  = 269.7;
const TOTAL_STEPS = 3;
let currentStep  = 0;

// ── Range badge sync ─────────────────────────────────────────────
function syncBadge(input, badgeId, fmt) {
  document.getElementById(badgeId).textContent = fmt(parseFloat(input.value));
  const min = +input.min, max = +input.max, val = +input.value;
  const pct = ((val - min) / (max - min)) * 100;
  input.style.background =
    `linear-gradient(to right,#5C6BC0 0%,#5C6BC0 ${pct}%,#dde0f0 ${pct}%)`;
}

// Init range backgrounds
document.querySelectorAll('input[type=range]').forEach(el => {
  const min = +el.min, max = +el.max, val = +el.value;
  const pct = ((val - min) / (max - min)) * 100;
  el.style.background =
    `linear-gradient(to right,#5C6BC0 0%,#5C6BC0 ${pct}%,#dde0f0 ${pct}%)`;
});

// Depression toggle
document.getElementById('deprToggle').addEventListener('change', function () {
  document.getElementById('deprState').textContent = this.checked ? 'Тийм' : 'Үгүй';
});

// ── Stepper logic ─────────────────────────────────────────────────
function updateStepUI(direction) {
  // Dot states
  for (let i = 0; i < TOTAL_STEPS; i++) {
    const dot = document.getElementById(`dot${i}`);
    dot.classList.remove('active', 'done');
    if (i < currentStep)  dot.classList.add('done');
    if (i === currentStep) dot.classList.add('active');
  }

  // Lines between dots
  document.querySelectorAll('.step-line').forEach((line, i) => {
    line.classList.toggle('done', i < currentStep);
  });

  // Progress bar
  const pct = (currentStep / (TOTAL_STEPS - 1)) * 100;
  document.getElementById('progressBar').style.width = pct + '%';

  // Step counter
  document.getElementById('stepCounter').textContent = `${currentStep + 1} / ${TOTAL_STEPS}`;

  // Back button
  const btnBack = document.getElementById('btnBack');
  btnBack.classList.toggle('hidden', currentStep === 0);

  // Next button label
  const btnNext = document.getElementById('btnNext');
  btnNext.textContent = currentStep === TOTAL_STEPS - 1 ? '🔍 Шинжилгээ хийх' : 'Дараах →';
}

function showStep(newStep, direction) {
  const panels = document.querySelectorAll('.step-panel');
  const old = panels[currentStep];
  const nw  = panels[newStep];

  // Animate out
  const outClass = direction === 'next' ? 'slide-out-left' : 'slide-out-right';
  old.classList.add(outClass);

  setTimeout(() => {
    old.classList.remove('active', outClass);
    // Animate in
    const inClass = direction === 'next' ? 'slide-in-right' : 'slide-in-left';
    nw.classList.add('active', inClass);
    setTimeout(() => nw.classList.remove(inClass), 350);
  }, 250);

  currentStep = newStep;
  updateStepUI(direction);
}

function nextStep() {
  if (currentStep < TOTAL_STEPS - 1) {
    showStep(currentStep + 1, 'next');
  } else {
    submitForm();
  }
}

function prevStep() {
  if (currentStep > 0) {
    showStep(currentStep - 1, 'back');
  }
}

function resetForm() {
  // Hide result, show placeholder
  document.getElementById('resultCard').classList.add('hidden');
  document.getElementById('placeholder').classList.remove('hidden');

  // Go back to step 0
  const panels = document.querySelectorAll('.step-panel');
  panels.forEach((p, i) => { p.classList.remove('active'); if (i === 0) p.classList.add('active'); });
  currentStep = 0;
  updateStepUI('back');
}

// Init stepper
updateStepUI('next');

// ── Form submit ───────────────────────────────────────────────────
async function submitForm() {
  const btnNext = document.getElementById('btnNext');
  btnNext.disabled    = true;
  btnNext.textContent = '⏳ Шинжилж байна...';

  // Collect all form data
  const fd   = new FormData(document.getElementById('stressForm'));
  const data = {};
  for (const [k, v] of fd.entries()) data[k] = isNaN(v) ? v : parseFloat(v);
  data['Depression'] = document.getElementById('deprToggle').checked ? 1 : 0;

  try {
    const res    = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    });
    const result = await res.json();

    document.getElementById('placeholder').classList.add('hidden');
    const card = document.getElementById('resultCard');
    card.classList.remove('hidden');

    animateGauge(result.score, result.color);
    setLevel(result.level, result.color);
    renderAnalysis(result.analysis);
    setRiskBar(result.risk_count, result.factors.length);
    renderFactors(result.factors, result.analysis.contributions);
    setModelInfo(result.model_info);

    if (window.innerWidth <= 800)
      card.scrollIntoView({ behavior: 'smooth', block: 'start' });

  } catch (err) {
    alert('Алдаа гарлаа. Серверийг шалгана уу.');
    console.error(err);
  } finally {
    btnNext.disabled    = false;
    btnNext.textContent = '🔍 Шинжилгээ хийх';
  }
}

// ── Gauge ─────────────────────────────────────────────────────────
function animateGauge(score, color) {
  const ratio  = (score - 2) / 8;
  const offset = GAUGE_LEN * (1 - ratio);
  const arc    = document.getElementById('gaugeArc');
  const text   = document.getElementById('gScore');
  arc.style.strokeDashoffset = offset;
  arc.style.stroke            = color;
  text.textContent            = score.toFixed(1);
  text.style.fill             = color;
}

function setLevel(level, color) {
  const b = document.getElementById('levelBadge');
  b.textContent      = level + ' стресс';
  b.style.background = color;
}

// ── Risk summary bar ──────────────────────────────────────────────
function setRiskBar(riskCount, total) {
  const pct = Math.round((riskCount / total) * 100);
  const col  = pct <= 30 ? '#4CAF50' : pct <= 60 ? '#FF9800' : '#F44336';
  document.getElementById('riskSummary').innerHTML = `
    <span>⚠️ Эрсдэлт хүчин зүйл:</span>
    <div class="risk-bar-wrap">
      <div class="risk-bar" style="width:${pct}%;background:${col}"></div>
    </div>
    <span><strong style="color:${col}">${riskCount}</strong> / ${total}</span>
  `;
}

// ── AI Analysis render ────────────────────────────────────────────
function renderAnalysis(analysis) {
  document.getElementById('aiWhy').textContent = analysis.why;

  const riskPctEl = document.getElementById('riskTotalPct');
  riskPctEl.textContent = analysis.risk_total_pct > 0
    ? `Эрсдэлт хүчин зүйлс стрессийн ${analysis.risk_total_pct}%-д нөлөөлж байна`
    : 'Эрсдэлт хүчин зүйл илрэлгүй';

  const list = document.getElementById('prioritiesList');
  list.innerHTML = '';
  analysis.priorities.forEach((p, i) => {
    list.insertAdjacentHTML('beforeend', `
      <div class="priority-item">
        <div class="p-num">${i + 1}</div>
        <div class="p-icon">${p.icon}</div>
        <div class="p-body">
          <div class="p-title">${p.title}</div>
          <div class="p-action">${p.action}</div>
          <span class="p-impact">${p.impact}</span>
        </div>
      </div>
    `);
  });

  document.getElementById('prioritiesSection').style.display =
    analysis.priorities.length ? '' : 'none';
}

// ── Factors render ────────────────────────────────────────────────
const FMT = {
  Sleep_Duration    : v => `${v} ц`,
  Physical_Activity : v => `${v} мин`,
  Social_Media_Hours: v => `${v} ц`,
  Study_Hours       : v => `${v} ц`,
  CGPA              : v => `${v}`,
  Depression        : v => v === 1 ? 'Тийм' : 'Үгүй',
};

function renderFactors(factors, contributions) {
  const contribMap = {};
  (contributions || []).forEach(c => { contribMap[c.key] = c.pct; });

  const list = document.getElementById('factorsList');
  list.innerHTML = '';
  [...factors].sort((a, b) => b.high - a.high).forEach(f => {
    const cls  = f.high ? 'risk' : 'ok';
    const icon = f.high ? '⚠️' : '✅';
    const fmt  = FMT[f.key] || (v => v);
    const cpct = contribMap[f.key] || 0;

    list.insertAdjacentHTML('beforeend', `
      <div class="factor ${cls}">
        <span class="f-icon">${icon}</span>
        <div class="f-body">
          <div class="f-label">${f.label}</div>
          <div class="f-tip">${f.tip}</div>
        </div>
        <div class="f-right">
          <span class="f-val">${fmt(f.value)}</span>
          <div class="f-contrib-wrap">
            <div class="f-contrib-bar" style="width:${Math.min(cpct,100)}%"></div>
          </div>
          <span class="f-contrib-pct">${cpct}%</span>
        </div>
      </div>
    `);
  });
}

// ── Model info footer ─────────────────────────────────────────────
function setModelInfo(info) {
  document.getElementById('modelInfo').innerHTML = `
    <span>🌲 Random Forest</span>
    <span>MAE <strong>${info.mae}</strong></span>
    <span>R² <strong>${info.r2}</strong></span>
    <span>±1 нарийвчлал <strong>${info.acc1}%</strong></span>
    <span>Яг таасан <strong>${info.exact}%</strong></span>
  `;
}
