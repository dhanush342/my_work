(function () {
  const ENSEMBLE_MODEL_ID = 'stack_ensemble';
  const fileInput = document.getElementById('batchFileInput');
  const dropZone = document.getElementById('batchDropZone');
  const status = document.getElementById('batchStatus');
  const body = document.getElementById('fleetBody');
  const filterButtons = Array.from(document.querySelectorAll('.fleet-filter'));
  let predictions = [];
  let activeTier = 'all';

  function downloadCsv(rows, filename) {
    const header = ['UDI', 'Product ID', 'Type', 'Prediction', 'Label', 'Score type', 'Score'];
    const escapeCell = function (value) {
      const text = String(value == null ? '' : value);
      return '"' + text.replace(/"/g, '""') + '"';
    };
    const lines = [header.map(escapeCell).join(',')].concat(rows.map(function (row) {
      return [
        row.udi,
        row.productId,
        row.type,
        row.prediction,
        row.label,
        row.scoreType,
        row.score
      ].map(escapeCell).join(',');
    }));
    const blob = new Blob([lines.join('\r\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    link.click();
    URL.revokeObjectURL(url);
  }

  function tierFor(prediction) {
    if (prediction.prediction === 1) return 'critical';
    if (prediction.scoreType === 'failure_probability' && prediction.score >= 0.25) return 'warning';
    return 'healthy';
  }

  function updateFilterStyles() {
    filterButtons.forEach(function (button) {
      const isActive = button.dataset.filter === activeTier;
      button.className = isActive
        ? 'fleet-filter px-3 py-1.5 rounded-md bg-light-secondary-container text-light-primary font-label text-label-sm'
        : 'fleet-filter px-3 py-1.5 rounded-md bg-light-surface-container-low text-light-on-surface-variant font-label text-label-sm hover:text-light-on-surface';
    });
  }

  function filteredRows() {
    const query = document.getElementById('fleetSearch').value.trim().toLowerCase();
    return predictions.filter(function (prediction) {
      const tierMatches = activeTier === 'all' || tierFor(prediction) === activeTier;
      const textMatches = !query ||
        String(prediction.udi).toLowerCase().includes(query) ||
        String(prediction.productId).toLowerCase().includes(query);
      return tierMatches && textMatches;
    });
  }

  function renderTable() {
    const shown = filteredRows();
    body.replaceChildren();
    shown.slice(0, 250).forEach(function (prediction) {
      const row = document.createElement('tr');
      row.dataset.tier = tierFor(prediction);
      const values = [
        prediction.udi,
        prediction.productId || '—',
        prediction.type,
        prediction.sensors,
        prediction.label,
        (prediction.score * 100).toFixed(1) + '%'
      ];
      values.forEach(function (value) {
        const cell = document.createElement('td');
        cell.className = 'px-4 py-3 font-body text-body-sm text-light-on-surface';
        cell.textContent = value == null ? '' : String(value);
        row.appendChild(cell);
      });
      body.appendChild(row);
    });

    filterButtons[0].textContent = 'All Units (' + predictions.length.toLocaleString() + ')';
    filterButtons[1].textContent = 'Critical (' + predictions.filter(function (row) { return tierFor(row) === 'critical'; }).length.toLocaleString() + ')';
    filterButtons[2].textContent = 'At-Risk (' + predictions.filter(function (row) { return tierFor(row) === 'warning'; }).length.toLocaleString() + ')';
    filterButtons[3].textContent = 'Healthy (' + predictions.filter(function (row) { return tierFor(row) === 'healthy'; }).length.toLocaleString() + ')';
    updateFilterStyles();
  }

  async function scoreFile(file) {
    if (!file || !file.name.toLowerCase().endsWith('.csv')) {
      status.textContent = 'Choose a CSV telemetry file.';
      return;
    }
    predictions = [];
    activeTier = 'all';
    renderTable();
    ['fleetTotal', 'fleetCritical', 'fleetAtRisk', 'fleetHealthy'].forEach(function (id) {
      document.getElementById(id).textContent = '—';
    });
    status.textContent = 'Scoring ' + file.name + '…';
    const formData = new FormData();
    formData.append('file', file);
    formData.append('model', ENSEMBLE_MODEL_ID);
    try {
      const response = await fetch('/api/predict-csv', { method: 'POST', body: formData });
      const text = await response.text();
      let result = {};
      try {
        result = text ? JSON.parse(text) : {};
      } catch (_error) {
        throw new Error('Server returned an unexpected response.');
      }
      if (!response.ok) throw new Error(result.error || 'Batch scoring failed.');
      predictions = result.predictions.map(function (prediction) {
        prediction.sensors = [
          Number(prediction.sensors['Air temperature [K]']).toFixed(1) + ' K air',
          Number(prediction.sensors['Process temperature [K]']).toFixed(1) + ' K process',
          Number(prediction.sensors['Rotational speed [rpm]']).toFixed(0) + ' rpm',
          Number(prediction.sensors['Torque [Nm]']).toFixed(1) + ' Nm',
          Number(prediction.sensors['Tool wear [min]']).toFixed(0) + ' min wear'
        ].join(' · ');
        return prediction;
      });
      const failures = predictions.filter(function (prediction) { return prediction.prediction === 1; }).length;
      const elevated = predictions.filter(function (prediction) { return tierFor(prediction) === 'warning'; }).length;
      document.getElementById('fleetTotal').textContent = predictions.length.toLocaleString();
      document.getElementById('fleetCritical').textContent = failures.toLocaleString();
      document.getElementById('fleetAtRisk').textContent = elevated.toLocaleString();
      document.getElementById('fleetHealthy').textContent = predictions.length
        ? ((predictions.length - failures) * 100 / predictions.length).toFixed(1) + '%'
        : '—';
      activeTier = 'all';
      document.getElementById('fleetSearch').value = '';
      renderTable();
      status.textContent = result.count.toLocaleString() + ' rows scored with Stacked Decision Layer Ensemble.';
      if (predictions.length > 250) {
        status.textContent += ' Showing the first 250 rows; export includes all rows.';
      }
    } catch (error) {
      status.textContent = error.message;
    }
  }

  async function checkTrainingStatus() {
    try {
      const response = await fetch('/api/dataset');
      const data = await response.json();
      if (response.ok && data.trained) {
        status.textContent = 'Ready to score CSV telemetry using the Stacked Decision Layer Ensemble (' +
          Number(data.rows).toLocaleString() + ' training rows synced).';
      }
    } catch (_error) {
      // Keep default prompt if server is offline.
    }
  }

  document.getElementById('browseCsvButton').addEventListener('click', function () {
    fileInput.click();
  });
  fileInput.addEventListener('change', function () {
    scoreFile(fileInput.files[0]);
  });
  if (dropZone) {
    dropZone.addEventListener('dragover', function (event) {
      event.preventDefault();
      dropZone.classList.add('bg-light-secondary-container/40');
    });
    dropZone.addEventListener('dragleave', function () {
      dropZone.classList.remove('bg-light-secondary-container/40');
    });
    dropZone.addEventListener('drop', function (event) {
      event.preventDefault();
      dropZone.classList.remove('bg-light-secondary-container/40');
      if (event.dataTransfer && event.dataTransfer.files.length) {
        scoreFile(event.dataTransfer.files[0]);
      }
    });
  }
  document.getElementById('sampleTemplateButton').addEventListener('click', function () {
    const header = 'UDI,Product ID,Type,Air temperature [K],Process temperature [K],Rotational speed [rpm],Torque [Nm],Tool wear [min]\r\n';
    const sample = '1,M14860,M,298.1,308.6,1551,42.8,0\r\n';
    const url = URL.createObjectURL(new Blob([header, sample], { type: 'text/csv;charset=utf-8' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'ai4i-telemetry-template.csv';
    link.click();
    URL.revokeObjectURL(url);
  });
  filterButtons.forEach(function (button) {
    button.addEventListener('click', function () {
      activeTier = button.dataset.filter;
      renderTable();
    });
  });
  document.getElementById('fleetSearch').addEventListener('input', renderTable);
  document.getElementById('downloadMaintenanceReport').addEventListener('click', function () {
    if (predictions.length) downloadCsv(predictions, 'ai4i-maintenance-report.csv');
    else status.textContent = 'Score a CSV before exporting a maintenance report.';
  });

  checkTrainingStatus();
})();
