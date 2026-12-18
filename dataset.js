(function () {
  const totalRows = document.getElementById('datasetTotalRows');
  const failures = document.getElementById('datasetFailures');
  const failureRate = document.getElementById('datasetFailureRate');
  const chartImg = document.getElementById('chartDatasetDistributions');
  const chartStatus = document.getElementById('datasetChartStatus');

  async function responseData(response) {
    const text = await response.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch (_error) {
      throw new Error('Server returned an unexpected response.');
    }
    if (!response.ok) throw new Error(data.error || 'Dataset request failed.');
    return data;
  }

  function renderDatasetSummary(dataset) {
    if (totalRows) totalRows.textContent = Number(dataset.rows).toLocaleString();
    if (failures) failures.textContent = Number(dataset.failures).toLocaleString();
    if (failureRate && typeof dataset.failure_rate === 'number') {
      failureRate.textContent = (dataset.failure_rate * 100).toFixed(2) + '% Base Rate';
    }
  }

  async function loadDatasetSummary() {
    try {
      const response = await fetch('/api/dataset');
      const dataset = await responseData(response);
      renderDatasetSummary(dataset);
    } catch (_error) {
      // Keep server-rendered defaults if backend is offline.
    }
  }

  async function loadDatasetChart() {
    if (!chartImg || !chartStatus) return;
    try {
      const response = await fetch('/api/charts');
      const data = await responseData(response);
      if (data.charts && data.charts.dataset_distributions) {
        chartImg.src = data.charts.dataset_distributions + '?v=' + Date.now();
        chartImg.hidden = false;
        chartStatus.textContent = 'Rendered with Matplotlib from the configured AI4I dataset.';
      } else {
        chartImg.hidden = true;
        chartStatus.textContent = 'Train the stacked ensemble to generate the Matplotlib distribution plot.';
      }
    } catch (_error) {
      chartStatus.textContent = 'Could not load Matplotlib distribution plot.';
    }
  }

  loadDatasetSummary();
  loadDatasetChart();
})();
