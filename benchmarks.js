(function () {
  const metricSpecs = [
    { key: 'accuracy', label: 'Accuracy', color: 'bg-light-primary' },
    { key: 'precision', label: 'Precision', color: 'bg-status-normal' },
    { key: 'recall', label: 'Recall', color: 'bg-light-primary' },
    { key: 'f1', label: 'F1-Score', color: 'bg-status-normal' },
    { key: 'rocAuc', label: 'ROC-AUC', color: 'bg-status-healthy' },
    { key: 'prAuc', label: 'PR-AUC', color: 'bg-status-warning' }
  ];
  let models = [];
  let testRows = 0;

  const rankingBars = document.getElementById('rankingBars');
  const chartTitle = document.getElementById('chartTitle');
  const leaderboardBody = document.getElementById('leaderboardBody');
  const chartsStatus = document.getElementById('chartsStatus');
  const chartModelComparison = document.getElementById('chartModelComparison');
  const chartRocPr = document.getElementById('chartRocPr');
  const chartConfusionMatrices = document.getElementById('chartConfusionMatrices');

  function number(value, digits) {
    return Number(value).toFixed(digits);
  }

  async function parseJson(response, fallbackMessage) {
    const text = await response.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch (_error) {
      throw new Error(fallbackMessage || 'Server returned an unexpected response.');
    }
    if (!response.ok) throw new Error(data.error || fallbackMessage || 'Request failed.');
    return data;
  }

  function setEmptyState(message) {
    document.body.classList.remove('benchmarks-ready');
    rankingBars.innerHTML = '';
    leaderboardBody.innerHTML = '';
    document.getElementById('testRowCount').textContent = 'n = —';
    document.getElementById('championRecallName').textContent = '—';
    document.getElementById('championRecallValue').textContent = 'Recall: —';
    document.getElementById('championF1Name').textContent = '—';
    document.getElementById('championF1Value').textContent = 'F1-Score: —';
    document.getElementById('championAccuracyName').textContent = '—';
    document.getElementById('championAccuracyValue').textContent = 'Accuracy: —';
    document.getElementById('cmTitle').textContent = 'Confusion Matrix';
    document.getElementById('crModelName').textContent = '—';
    ['cmTN', 'cmFP', 'cmFN', 'cmTP'].forEach(function (id) {
      document.getElementById(id).textContent = '—';
    });
    document.getElementById('crBody').innerHTML = '';
    [chartModelComparison, chartRocPr, chartConfusionMatrices].forEach(function (img) {
      if (img) img.hidden = true;
    });
    if (chartsStatus) chartsStatus.textContent = message || 'Train the stacked ensemble to generate Matplotlib charts.';
  }

  function renderCharts(charts, cacheTag) {
    const suffix = '?v=' + encodeURIComponent(cacheTag || String(Date.now()));
    const mappings = [
      [chartModelComparison, charts && charts.model_comparison],
      [chartRocPr, charts && charts.roc_pr_curves],
      [chartConfusionMatrices, charts && charts.confusion_matrices]
    ];
    let visibleCount = 0;
    mappings.forEach(function (pair) {
      const img = pair[0];
      const url = pair[1];
      if (!img) return;
      if (url) {
        img.src = url + suffix;
        img.hidden = false;
        visibleCount += 1;
      } else {
        img.hidden = true;
      }
    });
    if (chartsStatus) {
      chartsStatus.textContent = visibleCount
        ? 'Rendered with Matplotlib from held-out ensemble test evaluations.'
        : 'Matplotlib charts are not available yet.';
    }
  }

  function renderEnsembleMetrics(ensemble) {
    chartTitle.textContent = ensemble.name + ' — Held-Out Evaluation Metrics';
    rankingBars.innerHTML = metricSpecs.map(function (spec) {
      const value = Number(ensemble[spec.key]);
      const width = Math.max(1, Math.min(100, Math.round(value * 100)));
      return '<div class="flex items-center gap-3">' +
        '<span class="w-32 shrink-0 text-right font-body text-body-sm text-light-on-surface truncate">' + spec.label + '</span>' +
        '<div class="flex-1 h-4 rounded-sm bg-light-surface-container-highest overflow-hidden">' +
        '<div class="h-full ' + spec.color + ' rounded-sm" style="width:' + width + '%"></div></div>' +
        '<span class="w-14 shrink-0 text-right font-mono text-mono-sm text-light-on-surface tabular-nums">' + number(value, 4) + '</span></div>';
    }).join('');
  }

  function renderSummaryTable(ensemble) {
    leaderboardBody.innerHTML = '<tr class="hover:bg-light-surface-container-low transition-colors">' +
      '<td class="px-3 py-2 text-light-outline">1</td>' +
      '<td class="px-3 py-2 font-body text-body-sm text-light-on-surface font-medium">' + ensemble.name + '</td>' +
      '<td class="px-3 py-2 text-right tabular-nums">' + number(ensemble.accuracy * 100, 2) + '%</td>' +
      '<td class="px-3 py-2 text-right tabular-nums">' + number(ensemble.precision * 100, 2) + '%</td>' +
      '<td class="px-3 py-2 text-right tabular-nums">' + number(ensemble.recall * 100, 2) + '%</td>' +
      '<td class="px-3 py-2 text-right tabular-nums">' + number(ensemble.f1 * 100, 2) + '%</td>' +
      '<td class="px-3 py-2 text-right tabular-nums">' + number(ensemble.rocAuc, 4) + '</td>' +
      '<td class="px-3 py-2 text-right tabular-nums">' + number(ensemble.prAuc, 4) + '</td></tr>';
  }

  function renderArtifacts(ensemble) {
    if (!ensemble) return;
    const confusion = ensemble.confusion;
    document.getElementById('cmTitle').textContent = ensemble.name + ' - Confusion Matrix';
    document.getElementById('crModelName').textContent = ensemble.name;
    document.getElementById('cmTN').textContent = confusion[0].toLocaleString();
    document.getElementById('cmFP').textContent = confusion[1].toLocaleString();
    document.getElementById('cmFN').textContent = confusion[2].toLocaleString();
    document.getElementById('cmTP').textContent = confusion[3].toLocaleString();
    document.getElementById('testRowCount').textContent = 'n = ' + testRows.toLocaleString();

    const report = ensemble.report;
    const reportRows = [
      ['0 (Nominal)', report['0']],
      ['1 (Failure)', report['1']],
      ['accuracy', null],
      ['macro avg', report['macro avg']],
      ['weighted avg', report['weighted avg']]
    ];
    document.getElementById('crBody').innerHTML = reportRows.map(function (row) {
      const metric = row[1];
      if (row[0] === 'accuracy') {
        return '<tr class="text-light-primary font-bold"><td class="py-1.5 text-left">accuracy</td>' +
          '<td></td><td></td><td>' + number(ensemble.accuracy, 2) + '</td><td>' + testRows.toLocaleString() + '</td></tr>';
      }
      return '<tr><td class="py-1.5 text-left">' + row[0] + '</td>' +
        '<td>' + number(metric.precision, 2) + '</td><td>' + number(metric.recall, 2) + '</td>' +
        '<td>' + number(metric['f1-score'], 2) + '</td><td>' + metric.support.toLocaleString() + '</td></tr>';
    }).join('');
  }

  function renderResults(result) {
    models = result.models || [];
    testRows = result.split.testRows;
    if (!models.length) {
      setEmptyState('No completed ensemble training run is available yet.');
      return;
    }

    const ensemble = models[0];
    document.getElementById('championRecallName').textContent = number(ensemble.recall * 100, 2) + '%';
    document.getElementById('championRecallValue').textContent = 'PR-AUC: ' + number(ensemble.prAuc, 4);
    document.getElementById('championF1Name').textContent = number(ensemble.f1, 4);
    document.getElementById('championF1Value').textContent = 'Precision: ' + number(ensemble.precision * 100, 2) + '%';
    document.getElementById('championAccuracyName').textContent = number(ensemble.accuracy * 100, 2) + '%';
    document.getElementById('championAccuracyValue').textContent = 'ROC-AUC: ' + number(ensemble.rocAuc, 4);

    renderEnsembleMetrics(ensemble);
    renderSummaryTable(ensemble);
    renderArtifacts(ensemble);
    document.body.classList.add('benchmarks-ready');
    renderCharts(result.charts, result.trainedAt);
  }

  function csvDownload(rows, filename) {
    const fields = ['name', 'accuracy', 'precision', 'recall', 'f1', 'rocAuc', 'prAuc'];
    const escapeCell = function (value) {
      return '"' + String(value == null ? '' : value).replace(/"/g, '""') + '"';
    };
    const csv = [fields.join(',')].concat(rows.map(function (row) {
      return fields.map(function (field) { return escapeCell(row[field]); }).join(',');
    })).join('\r\n');
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
    link.download = filename;
    link.click();
    URL.revokeObjectURL(link.href);
  }

  async function loadResults() {
    const resultsResponse = await fetch('/api/benchmarks');
    const result = await parseJson(resultsResponse, 'Could not load ensemble evaluation results.');
    if (result.trained) renderResults(result);
    else if (result.stale) setEmptyState('The saved dataset changed. Retrain the stacked ensemble before benchmarking or prediction.');
    else setEmptyState('No completed ensemble training run is available yet.');
  }

  document.getElementById('downloadCsvBtn').addEventListener('click', function () {
    if (models.length) csvDownload(models, 'ai4i-ensemble-metrics.csv');
  });

  setEmptyState('Checking for a completed ensemble run…');
  loadResults().catch(function (error) {
    setEmptyState(error.message + ' Start the app with python app.py.');
  });
})();
