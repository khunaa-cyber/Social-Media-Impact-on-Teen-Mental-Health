/* ══════════════════════════════════════════
   Student Stress Detection — Frontend JS
   ══════════════════════════════════════════ */

const GAUGE_LEN = 269.7; // r=86 semi-circle

// ── Range badge sync ────────────────────────────────────
function syncBadge(input, badgeId, fmt) {
  document.getElementById(badgeId).textContent = fmt(parseFloat(input.value));
  const min = +input.min, max = +input.max, val = +input.value;
  const pct = ((val - min) / (max - min)) * 100;
  input.style.background =
    `linear-gradient(to right,#5C6BC0 0%,#5C6BC0 ${pct}%,#dde0f0 ${pct}%)`;
}
document.querySelectorAll('input[type=range]').forEach(el => {
  const min = +el.min, max = +el.max, val = +el.value;
  const pct = ((val - min) / (max - min)) * 100;
  el.style.background =
    `linear-gradient(to right,#5C6BC0 0%,#5C6BC0 ${pct}%,#dde0f0 ${pct}%)`;
});

// ── Depression toggle label ──────────────────────────────
document.getElementById('deprToggle').addEventListener('change', function () {
  document.getElementById('deprState').textContent = this.checked ? 'Тийм' : 'Үгүй';
});

// ── Gauge ───────────────────────────────────────────────
function animateGauge(score, color) {
  const ratio  = (score - 2) / 8;          // 2→0, 10→1
  const offset = GAUGE_LEN * (1 - ratio);
  const arc  = document.getElementById('gaugeArc');
  const text = document.getElementById('gScore');
  arc.style.strokeDashoffset = offset;
  arc.style.stroke            = color;
  text.textContent            = score.toFixed(1);
  text.style.fill             = color;
}

// ── Level badge ─────────────────────────────────────────
function setLevel(level, color) {
  const b = document.getElementById('levelBadge');
  b.textContent      = level + ' стресс';
  b.style.background = color;
}

// ── Risk summary bar ────────────────────────────────────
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

// ── Factors render ──────────────────────────────────────
const FMT = {
  Sleep_Duration    : v => `${v} ц`,
  Physical_Activity : v => `${v} мин`,
  Social_Media_Hours: v => `${v} ц`,
  Study_Hours       : v => `${v} ц`,
  CGPA              : v => `${v}`,
  Depression        : v => v === 1 ? 'Тийм' : 'Үгүй',
};

function renderFactors(factors) {
  const list = document.getElementById('factorsList');
  list.innerHTML = '';
  [...factors].sort((a, b) => b.high - a.high).forEach(f => {
    const cls  = f.high ? 'risk' : 'ok';
    const icon = f.high ? '-' : '+';
    const fmt  = FMT[f.key] || (v => v);
    list.insertAdjacentHTML('beforeend', `
      <div class="factor ${cls}">
        <span class="f-icon">${icon}</span>
        <div class="f-body">
          <div class="f-label">${f.label}</div>
          <div class="f-tip">${f.tip}</div>
        </div>
        <span class="f-val">${fmt(f.value)}</span>
      </div>
    `);
  });
}

// ── Model info footer ───────────────────────────────────
function setModelInfo(info) {
  document.getElementById('modelInfo').innerHTML = `
    <span> Random Forest</span>
    <span>MAE <strong>${info.mae}</strong></span>
    <span>R² <strong>${info.r2}</strong></span>
    <span>±1 нарийвчлал <strong>${info.acc1}%</strong></span>
  `;
}

// ── Form submit ─────────────────────────────────────────
document.getElementById('stressForm').addEventListener('submit', async e => {
  e.preventDefault();
  const btn = document.getElementById('submitBtn');
  const txt = document.getElementById('btnText');
  btn.disabled  = true;
  txt.textContent = ' Тооцоолж байна...';

  const fd   = new FormData(e.target);
  const data = {};
  for (const [k, v] of fd.entries()) data[k] = isNaN(v) ? v : parseFloat(v);
  // Depression checkbox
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

    const advBox = document.getElementById('adviceBox');
    advBox.textContent           = result.emoji + '  ' + result.advice;
    advBox.style.borderLeftColor = result.color;
    advBox.style.background      = result.color + '18';

    setRiskBar(result.risk_count, result.factors.length);
    renderFactors(result.factors);
    setModelInfo(result.model_info);

    if (window.innerWidth <= 800)
      card.scrollIntoView({ behavior: 'smooth', block: 'start' });

  } catch (err) {
    alert('Алдаа гарлаа. Серверийг шалгана уу.');
    console.error(err);
  } finally {
    btn.disabled    = false;
    txt.textContent = ' Стресс тодорхойлох';
  }
});
