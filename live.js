(function () {
  const ENSEMBLE_MODEL_ID = 'stack_ensemble';
  let currentType = 'M';
  let requestNumber = 0;
  const airTemp = document.getElementById('airTemp');
  const processTemp = document.getElementById('procTemp');
  const rpm = document.getElementById('rpm');
  const torque = document.getElementById('torque');
  const wear = document.getElementById('wear');
  const resetBtn = document.getElementById('resetBtn');
  const presets = {
    nominal: { type: 'M', air: 298.9, process: 309.4, rpm: 1551, torque: 42.8, wear: 98 },
    twf: { type: 'L', air: 298.5, process: 309.1, rpm: 1520, torque: 39.0, wear: 238 },
    hdf: { type: 'M', air: 303.2, process: 310.6, rpm: 1320, torque: 52.1, wear: 112 },
    pwf: { type: 'H', air: 299.1, process: 309.6, rpm: 2680, torque: 62.5, wear: 85 },
    osf: { type: 'L', air: 299.4, process: 309.8, rpm: 1295, torque: 68.4, wear: 214 }
  };

  function setType(type) {
    currentType = type;
    const labels = { L: 'L (Low • 60%)', M: 'M (Medium • 30%)', H: 'H (High • 10%)' };
    document.getElementById('typeLabel').textContent = labels[type] || type;
    document.querySelectorAll('.type-btn').forEach(function (button) {
      button.className = button.dataset.type === type
        ? 'type-btn py-2 rounded-md border border-light-primary bg-light-secondary-container text-light-primary font-mono text-mono-md transition-colors'
        : 'type-btn py-2 rounded-md border border-light-outline-variant bg-light-surface-container-low text-light-on-surface-variant font-mono text-mono-md hover:border-light-primary transition-colors';
    });
  }

  function highlightPreset(activeKey) {
    document.querySelectorAll('.preset-btn').forEach(function (button) {
      const active = activeKey && button.dataset.preset === activeKey;
      button.className = active
        ? 'preset-btn inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-light-primary bg-light-secondary-container text-light-primary font-label text-label-sm whitespace-nowrap transition-colors duration-state-change'
        : 'preset-btn inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-light-outline-variant bg-light-surface-container-low text-light-on-surface-variant hover:border-light-primary font-label text-label-sm whitespace-nowrap transition-colors duration-state-change';
    });
  }

  function updateReadings() {
    document.getElementById('airTempVal').textContent = Number(airTemp.value).toFixed(1) + ' K';
    document.getElementById('procTempVal').textContent = Number(processTemp.value).toFixed(1) + ' K';
    document.getElementById('rpmVal').textContent = Number(rpm.value).toLocaleString() + ' rpm';
    document.getElementById('torqueVal').textContent = Number(torque.value).toFixed(1) + ' Nm';
    document.getElementById('wearVal').textContent = Number(wear.value).toLocaleString() + ' min';
  }

  function renderError(message) {
    const card = document.getElementById('predictionCard');
    card.className = 'rounded-md bg-light-error-container/50 border border-light-error/30 border-l-4 border-l-status-critical p-4 flex flex-col gap-2';
    const icon = document.getElementById('predIcon');
    icon.textContent = 'error';
    icon.className = 'material-symbols-outlined text-light-error text-[20px] shrink-0';
    const headline = document.getElementById('predHeadline');
    headline.textContent = 'PREDICTION UNAVAILABLE';
    headline.className = 'font-label text-label-lg text-light-error uppercase tracking-wide';
    document.getElementById('predDesc').textContent = message;
    document.getElementById('classDecision').textContent = 'No result';
    document.getElementById('probValue').textContent = '—';
    document.getElementById('confProb').textContent = '—';
    document.getElementById('gaugeNeedleGroup').setAttribute('transform', 'rotate(-90 120 114)');
  }

  function renderPrediction(result) {
    const isFailure = result.prediction === 1;
    const score = Number(result.score);
    const card = document.getElementById('predictionCard');
    const advisory = document.getElementById('advisoryCard');
    const value = Math.max(0, Math.min(1, score)) * 100;
    const needle = document.getElementById('gaugeNeedleGroup');
    needle.setAttribute('transform', 'rotate(' + ((value / 100) * 180 - 90).toFixed(1) + ' 120 114)');
    document.getElementById('gaugeTitle').textContent = 'Stacked Ensemble failure score';
    document.getElementById('probValue').textContent = value.toFixed(1) + '%';
    document.getElementById('scoreLabel').textContent = 'Ensemble failure score:';
    document.getElementById('confProb').textContent = value.toFixed(2) + '%';
    document.getElementById('classDecision').textContent = isFailure ? 'Failure risk (1)' : 'Nominal (0)';
    document.getElementById('predIcon').textContent = isFailure ? 'warning' : 'check_box';
    document.getElementById('predHeadline').textContent = isFailure
      ? 'PREDICTED: FAILURE RISK'
      : 'PREDICTED: NOMINAL';
    document.getElementById('predDesc').textContent = isFailure
      ? 'The stacked decision-layer ensemble classified this sensor record as a machine failure risk.'
      : 'The stacked decision-layer ensemble classified this sensor record as nominal.';
    card.className = isFailure
      ? 'rounded-md bg-light-error-container/50 border border-light-error/30 border-l-4 border-l-status-critical p-4 flex flex-col gap-2'
      : 'rounded-md bg-light-secondary-container/50 border border-light-primary/25 border-l-4 border-l-status-healthy p-4 flex flex-col gap-2';
    document.getElementById('predIcon').className = isFailure
      ? 'material-symbols-outlined text-light-error text-[20px] shrink-0'
      : 'material-symbols-outlined text-status-healthy text-[20px] shrink-0';
    document.getElementById('predHeadline').className = isFailure
      ? 'font-label text-label-lg text-light-error uppercase tracking-wide'
      : 'font-label text-label-lg text-light-primary uppercase tracking-wide';
    advisory.className = isFailure
      ? 'rounded-md bg-light-error-container/40 border border-light-error/25 border-l-4 border-l-status-critical p-4 flex items-start gap-2.5'
      : 'rounded-md bg-light-secondary-container/40 border border-light-primary/20 border-l-4 border-l-status-healthy p-4 flex items-start gap-2.5';
    document.getElementById('advisoryDot').className = isFailure
      ? 'w-2.5 h-2.5 rounded-full bg-status-critical shrink-0 mt-1.5'
      : 'w-2.5 h-2.5 rounded-full bg-status-healthy shrink-0 mt-1.5';
    document.getElementById('advisoryTitle').textContent = isFailure
      ? 'Ensemble alert:'
      : 'Ensemble result:';
    document.getElementById('advisoryBody').textContent = 'Scored by the 2-layer stacked ensemble (Layer-1 base stack -> Decision Tree + Random Forest + Extra Trees consensus) for binary machine failure risk.';
  }

  async function analyze() {
    updateReadings();
    const thisRequest = ++requestNumber;
    document.getElementById('predDesc').textContent = 'Scoring telemetry with the stacked ensemble strategy…';
    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: ENSEMBLE_MODEL_ID,
          records: [{
            Type: currentType,
            'Air temperature [K]': Number(airTemp.value),
            'Process temperature [K]': Number(processTemp.value),
            'Rotational speed [rpm]': Number(rpm.value),
            'Torque [Nm]': Number(torque.value),
            'Tool wear [min]': Number(wear.value)
          }]
        })
      });
      const text = await response.text();
      let result = {};
      try {
        result = text ? JSON.parse(text) : {};
      } catch (_error) {
        throw new Error('Server returned an unexpected response.');
      }
      if (!response.ok) throw new Error(result.error || 'Model prediction failed.');
      if (thisRequest !== requestNumber) return;
      renderPrediction(result.predictions[0]);
    } catch (error) {
      if (thisRequest === requestNumber) renderError(error.message);
    }
  }

  function loadPreset(key) {
    const preset = presets[key];
    if (!preset) return;
    setType(preset.type);
    airTemp.value = preset.air;
    processTemp.value = preset.process;
    rpm.value = preset.rpm;
    torque.value = preset.torque;
    wear.value = preset.wear;
    highlightPreset(key);
    analyze();
  }

  document.querySelectorAll('.type-btn').forEach(function (button) {
    button.addEventListener('click', function () {
      highlightPreset(null);
      setType(button.dataset.type);
      analyze();
    });
  });
  document.querySelectorAll('.preset-btn').forEach(function (button) {
    button.addEventListener('click', function () {
      loadPreset(button.dataset.preset);
    });
  });
  [airTemp, processTemp, rpm, torque, wear].forEach(function (input) {
    input.addEventListener('input', function () {
      highlightPreset(null);
      analyze();
    });
  });
  if (resetBtn) {
    resetBtn.addEventListener('click', function () {
      loadPreset('nominal');
    });
  }
  setType('M');
  analyze();
})();
