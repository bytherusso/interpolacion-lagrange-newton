// script.js final — compatible con el index.html que compartiste
// Incluye: Newton (tabla + coef), Lagrange (términos), Newton paso a paso,
// cota teórica, opción función original, gráfico con Chart.js y render MathJax.

// ---------- Event listeners ----------
document.getElementById('btnCalc').addEventListener('click', calculateInterpolation);
document.getElementById('btnClear').addEventListener('click', clearAll);

let chart = null;

// ---------- Helpers ----------
function factorial(n) { if (n < 0) return NaN; let p = 1; for (let i=2;i<=n;i++) p *= i; return p; }

function parseData(dataInput) {
  const lines = dataInput.split('\n').map(l => l.trim()).filter(Boolean);
  const points = [];
  lines.forEach(line => {
    let parts = line.split(',').map(s => s.trim());
    if (parts.length !== 2) parts = line.split(/\s+/).map(s => s.trim());
    if (parts.length === 2) {
      const x = parseFloat(parts[0]);
      const y = parseFloat(parts[1]);
      if (!isNaN(x) && !isNaN(y)) points.push({ x, f: y });
    }
  });
  points.sort((a,b) => a.x - b.x);
  return points;
}

// ---------- Lagrange ----------
function calculateLagrange(x, points) {
  let Px = 0;
  for (let i = 0; i < points.length; i++) {
    let Li_x = 1;
    for (let j = 0; j < points.length; j++) {
      if (i !== j) Li_x *= (x - points[j].x) / (points[i].x - points[j].x);
    }
    Px += Li_x * points[i].f;
  }
  return Px;
}

// ---------- Newton differences ----------
function calculateNewtonDividedDifferences(points) {
  const n = points.length;
  const D = Array.from({length: n}, () => Array(n).fill(NaN));
  for (let i=0;i<n;i++) D[i][0] = +points[i].f;
  for (let j=1;j<n;j++){
    for (let i=0;i<n-j;i++){
      const diff = D[i+1][j-1] - D[i][j-1];
      const span = points[i+j].x - points[i].x;
      D[i][j] = diff / span;
    }
  }
  const coefficients = D[0].slice(0, n);
  return { coefficients, fullTable: D };
}

function evaluateNewton(x, points, coefficients) {
  let Px = coefficients[0];
  let productTerm = 1;
  for (let i = 1; i < coefficients.length; i++) {
    productTerm *= (x - points[i - 1].x);
    Px += coefficients[i] * productTerm;
  }
  return Px;
}

// ---------- w(x) ----------
function wOf(x, points) {
  let p = 1;
  for (let i = 0; i < points.length; i++) p *= (x - points[i].x);
  return p;
}

// ---------- Numeric derivative estimation (optional) ----------
function nthDerivativeNumeric(f, k, x, h = 1e-3) {
  if (k === 0) return f(x);
  if (k === 1) return (f(x+h) - f(x-h)) / (2*h);
  // recursive approach with growing h
  let fk = f;
  let hk = h;
  for (let oi = 0; oi < k; oi++) {
    const prev = fk;
    const hh = hk;
    fk = (t) => (prev(t+hh) - prev(t-hh)) / (2*hh);
    hk *= 1.5;
  }
  return fk(x);
}
async function estimateM_numeric(funcEval, order, a, b) {
  const nSamples = 200;
  let M = 0;
  for (let i=0;i<=nSamples;i++){
    const t = a + (b-a)*(i/nSamples);
    let val = 0;
    try { val = nthDerivativeNumeric(funcEval, order, t, Math.max(1e-4,(b-a)/1000)); } catch(e) { val = 0; }
    if (!isFinite(val) || isNaN(val)) val = 0;
    M = Math.max(M, Math.abs(val));
    if (i % 50 === 0) await new Promise(r => setTimeout(r, 0));
  }
  return M;
}

// ---------- Runge detection ----------
function detectarRunge(xnodes, resultadoNewton, resultadoLagrange) {
  const n = xnodes.length;
  if (n < 3) return false;
  // detect equispaced
  let equi = true;
  const d = xnodes[1] - xnodes[0];
  for (let i=1;i<n-1;i++){
    if (Math.abs((xnodes[i+1]-xnodes[i]) - d) > 1e-6) { equi = false; break; }
  }
  if (n >= 7 && equi) return true;
  if (Math.abs(resultadoNewton - resultadoLagrange) > 1e-6 && Math.abs(resultadoNewton - resultadoLagrange) / (Math.abs(resultadoLagrange)||1) > 1e-2) {
    // if relative difference > 1% and absolute large, flag only if big
    if (Math.abs(resultadoNewton - resultadoLagrange) > 0.1) return true;
  }
  return false;
}

// ---------- UI helpers ----------
function clearAll() {
  document.getElementById('dataPoints').value = '';
  document.getElementById('xEval').value = '';
  document.getElementById('userFunction').value = '';
  document.getElementById('userM').value = '';
  document.getElementById('lagrangeResult').textContent = '—';
  document.getElementById('newtonResult').textContent = '—';
  document.getElementById('procedureDetails').innerHTML = '';
  document.getElementById('lagrangeMath').innerHTML = '';
  document.getElementById('newtonMath').innerHTML = '';
  document.getElementById('Mused').textContent = '—';
  document.getElementById('cotaResult').textContent = '—';
  document.getElementById('realError').textContent = '—';
  if (chart) { chart.destroy(); chart = null; }
  if (window.MathJax && MathJax.typeset) MathJax.typeset();
}

// ---------- Main display logic (renders math + table + steps + graph) ----------
async function displayProcedures(points, xEval, lagrangeValue, coefficients, fullTable, userFuncExpr, userMValue) {
  const n = points.length;

  // Build Lagrange symbolic/eval per term
  const LiSymbolLines = [];
  const LiEvalLines = [];
  const LiValues = [];
  const termValues = [];
  for (let i=0;i<n;i++){
    const numFactors = [];
    const denFactors = [];
    for (let j=0;j<n;j++){
      if (i===j) continue;
      numFactors.push(`(x - ${points[j].x})`);
      denFactors.push(`(${points[i].x} - ${points[j].x})`);
    }
    LiSymbolLines.push(`L_{${i}}(x)=\\dfrac{${numFactors.join('\\cdot ')}}{${denFactors.join('\\cdot ')}}`);
    // numeric:
    let Li_val = 1;
    for (let j=0;j<n;j++) if (i!==j) Li_val *= (xEval - points[j].x) / (points[i].x - points[j].x);
    LiValues.push(Li_val);
    const termVal = Li_val * points[i].f;
    termValues.push(termVal);
    const numericFactors = [];
    for (let j=0;j<n;j++) if (i!==j) numericFactors.push(`\\dfrac{${xEval.toFixed(6)} - ${points[j].x}}{${(points[i].x).toFixed(6)} - ${points[j].x}}`);
    LiEvalLines.push(`y_{${i}} L_{${i}}(${xEval}) = ${points[i].f} \\cdot \\left(${numericFactors.join('\\\\cdot ')}\\right) = ${Li_val.toFixed(10)} \\cdot ${points[i].f} = ${termVal.toFixed(10)}`);
  }

  const lagrangeHeader = `\\[
    \\begin{aligned}
      P(x) &= \\sum_{i=0}^{${n-1}} y_i\\,L_i(x), \\\\
      L_i(x) &= \\prod_{\\substack{j=0 \\\\ j\\ne i}}^{${n-1}} \\frac{x - x_j}{x_i - x_j}
    \\end{aligned}
  \\]`;

  const lagrangeEvalTex = `\\[
    \\begin{aligned}
      ${LiSymbolLines.join('\\\\\\\\')}
    \\end{aligned}
  \\] 
  \\[
    \\begin{aligned}
      ${LiEvalLines.join('\\\\\\\\')}
    \\end{aligned}
  \\]
  \\[
    P(${xEval}) = ${termValues.map(v => v.toFixed(8)).join(' + ')} = ${lagrangeValue.toFixed(8)}
  \\]`;

  // Newton table HTML
  let tableHtml = '<div style="overflow:auto;"><table style="border-collapse:collapse; width:100%;">';
  tableHtml += '<thead><tr>';
  tableHtml += '<th style="border:1px solid #ddd;padding:6px;background:#f5f7fb;">x</th>';
  for (let col=0; col<n; col++) tableHtml += `<th style="border:1px solid #ddd;padding:6px;background:#f5f7fb;">Δ^${col} f</th>`;
  tableHtml += '</tr></thead><tbody>';
  for (let i=0;i<n;i++){
    tableHtml += '<tr>';
    tableHtml += `<td style="border:1px solid #eee;padding:6px">${points[i].x}</td>`;
    for (let j=0;j<n;j++){
      if (j <= n - 1 - i) {
        const v = fullTable[i][j];
        tableHtml += `<td style="border:1px solid #eee;padding:6px;text-align:right">${(v!==undefined && !isNaN(v))? v.toFixed(12): ''}</td>`;
      } else tableHtml += `<td style="border:1px solid #eee;padding:6px"></td>`;
    }
    tableHtml += '</tr>';
  }
  tableHtml += '</tbody></table></div>';

  // Coeffs and Newton poly LaTeX
  const coefLines = coefficients.map((c,i) => `a_{${i}} = ${c.toFixed(12)}`).join('\\\\; ');
  let newtonPolyParts = [];
  for (let i=0;i<coefficients.length;i++){
    if (i===0) newtonPolyParts.push(`${coefficients[0].toFixed(8)}`);
    else {
      let factors = '';
      for (let k=0;k<i;k++) factors += `(x - ${points[k].x})`;
      newtonPolyParts.push(`${coefficients[i].toFixed(8)} ${factors}`);
    }
  }
  const newtonPolyTex = `\\[
    \\begin{aligned}
      &\\text{Coeficientes: } \\\\ 
      &${coefLines} \\\\ \\\\
      &P(x) = ${newtonPolyParts.join(' + \\\\ ')}
    \\end{aligned}
  \\]`;

  document.getElementById('lagrangeMath').innerHTML = `<div class="formula">${lagrangeHeader}</div><div class="formula" style="margin-top:8px">${lagrangeEvalTex}</div>`;
  document.getElementById('newtonMath').innerHTML = `<div style="margin-bottom:8px"><strong>Tabla de diferencias divididas</strong></div><div>${tableHtml}</div><div style="margin-top:8px" class="formula">${newtonPolyTex}</div>`;

  // Prepare Newton paso a paso (T_i)
  let pasosNewton = [];
  let sumaNewton = 0;
  for (let i=0;i<coefficients.length;i++){
    let simbolico = `a_${i}`;
    let numerico = `${coefficients[i].toFixed(6)}`;
    let valorTermino = coefficients[i];
    for (let j=0;j<i;j++){
      simbolico += `(x - ${points[j].x})`;
      numerico += `(${xEval} - ${points[j].x})`;
      valorTermino *= (xEval - points[j].x);
    }
    pasosNewton.push({ simbolico, numerico, valor: valorTermino });
    sumaNewton += valorTermino;
  }

  // Determine M used: user provided or estimated (if function exists)
  let Mused = null;
  if (!isNaN(parseFloat(userMValue))) {
    Mused = parseFloat(userMValue);
  } else if (userFuncExpr && userFuncExpr.trim() !== '') {
    // estimate numerically order = n (nodes length) as explained in the UI
    const order = n;
    let funcEval;
    try {
      const compiled = math.compile(userFuncExpr);
      funcEval = (t) => compiled.evaluate({ x: t });
    } catch (e) {
      funcEval = null;
    }
    if (funcEval) {
      document.getElementById('Mused').textContent = 'Estimando M...';
      Mused = await estimateM_numeric(funcEval, order, points[0].x, points[points.length-1].x);
    } else Mused = 1;
  } else {
    Mused = 1;
  }
  document.getElementById('Mused').textContent = (Mused===null? '—' : (Mused.toExponential? Mused.toExponential(5): String(Mused)));

  // compute cota using factorial(n) where n = number of nodes (convention used here)
  const wx = wOf(xEval, points);
  const cota = Math.abs(wx) * Math.abs(Mused) / factorial(points.length);
  document.getElementById('cotaResult').textContent = (cota.toExponential? cota.toExponential(8): String(cota));

  // compute real error if user provided function
  let realErrorText = '—';
  if (userFuncExpr && userFuncExpr.trim() !== '') {
    try {
      const comp = math.compile(userFuncExpr);
      const fVal = comp.evaluate({ x: xEval });
      const realErr = Math.abs(fVal - lagrangeValue);
      realErrorText = (realErr.toExponential? realErr.toExponential(8) : String(realErr));
      document.getElementById('realError').textContent = realErrorText;
    } catch (e) {
      document.getElementById('realError').textContent = 'Error evaluando función';
    }
  } else {
    document.getElementById('realError').textContent = '—';
  }

  // Build final procedure HTML block (integrated, with Newton step)
  let procHtml = '';
  procHtml += `<h3>Resultados</h3>`;
  procHtml += `<p><b>P(${xEval}) [Newton]:</b> ${evaluateNewton(xEval, points, coefficients).toFixed(8)}</p>`;
  procHtml += `<p><b>P(${xEval}) [Lagrange]:</b> ${lagrangeValue.toFixed(8)}</p>`;

  const esRunge = detectarRunge(points.map(p=>p.x), evaluateNewton(xEval, points, coefficients), lagrangeValue);
  if (esRunge) {
    procHtml += `<div style="margin-top:10px;padding:10px;border:2px solid #b30000;color:#b30000;font-weight:bold;">Advertencia: posible Fenómeno de Runge (grado alto / puntos equiespaciados)</div>`;
  }

  procHtml += `<h3>Newton - evaluación término a término</h3>`;
  pasosNewton.forEach((p,i) => {
    procHtml += `<div class="formula">\\(T_${i} = ${p.simbolico} = ${p.numerico} = ${p.valor.toFixed(8)}\\)</div>`;
  });
  procHtml += `<div class="formula">\\[P(${xEval}) = ${sumaNewton.toFixed(8)}\\]</div>`;

  procHtml += `<h3>Lagrange - evaluación por términos</h3>`;
  termValues.forEach((tv,i) => {
    procHtml += `<div class="formula">\\(y_{${i}} L_{${i}}(${xEval}) = ${tv.toFixed(8)}\\)</div>`;
  });
  procHtml += `<div class="formula">\\[P(${xEval}) = ${termValues.map(v => v.toFixed(8)).join(' + ')} = ${lagrangeValue.toFixed(8)}\\]</div>`;

  document.getElementById('procedureDetails').innerHTML = procHtml;

  // Trigger MathJax
  if (window.MathJax && MathJax.typesetPromise) {
    try { await MathJax.typesetPromise(); } catch(e){ try{ MathJax.typeset(); } catch(_){} }
  } else { setTimeout(()=>{ if (window.MathJax && MathJax.typeset) MathJax.typeset(); }, 120); }

  // Create chart (dense grid)
  try {
    const xmin = points[0].x;
    const xmax = points[points.length-1].x;
    const margin = (xmax - xmin) * 0.12 || 1;
    const XMIN = xmin - margin;
    const XMAX = xmax + margin;
    const gridN = 300;
    const xs = [];
    const polyYs = [];
    const funcYs = [];
    for (let i=0;i<=gridN;i++){
      const xx = XMIN + (XMAX - XMIN)*(i/gridN);
      xs.push(xx);
      polyYs.push(evaluateNewton(xx, points, coefficients));
      if (userFuncExpr && userFuncExpr.trim() !== '') {
        try {
          const comp = math.compile(userFuncExpr);
          funcYs.push(comp.evaluate({ x: xx }));
        } catch { funcYs.push(null); }
      } else funcYs.push(null);
    }

    const ctx = document.getElementById('interpolationChart').getContext('2d');
    if (chart) chart.destroy();
    const datasets = [
      { label: 'Interpolador (Newton)', data: xs.map((xx,i)=>({x:xx,y:polyYs[i]})), showLine:true, borderColor:'rgba(75,119,255,1)', tension:0.2, pointRadius:0 },
      { label: 'Nodos', data: points.map(p=>({x:p.x,y:p.f})), showLine:false, backgroundColor:'rgba(255,99,132,1)', pointRadius:4, type:'scatter' }
    ];
    if (userFuncExpr && userFuncExpr.trim() !== '') {
      datasets.push({ label:'Función original', data: xs.map((xx,i)=>({x:xx,y:funcYs[i]})), showLine:true, borderColor:'rgba(34,180,115,1)', borderDash:[6,4], tension:0, pointRadius:0 });
    }

    chart = new Chart(ctx, {
      type: 'line',
      data: { datasets },
      options: {
        plugins: { legend: { position: 'top' } },
        scales: { x: { type: 'linear', title: { display:true, text:'x' } }, y: { title: { display:true, text:'y' } } },
        elements: { point: { radius: 0 } }
      }
    });
  } catch (e) {
    // non-fatal for the rest
    console.warn('Chart error', e);
  }
}

// ---------- Main driver ----------
async function calculateInterpolation() {
  // read inputs from your HTML ids
  const dataInput = document.getElementById('dataPoints').value.trim();
  const xStr = document.getElementById('xEval').value;
  const x = parseFloat(xStr);
  const userFuncExpr = document.getElementById('userFunction').value.trim();
  const userMValue = document.getElementById('userM').value.trim();

  const points = parseData(dataInput);
  if (points.length < 2 || isNaN(x)) {
    alert('Asegúrate de ingresar al menos dos puntos válidos y un valor de x.');
    return;
  }

  // compute Lagrange numeric
  const lagrangeResult = calculateLagrange(x, points);
  document.getElementById('lagrangeResult').textContent = lagrangeResult.toFixed(8);

  // Newton
  const { coefficients, fullTable } = calculateNewtonDividedDifferences(points);
  const newtonResult = evaluateNewton(x, points, coefficients);
  document.getElementById('newtonResult').textContent = newtonResult.toFixed(8);

  // display everything (this will also compute M if needed, chart, steps...)
  await displayProcedures(points, x, lagrangeResult, coefficients, fullTable, userFuncExpr, userMValue);
}
