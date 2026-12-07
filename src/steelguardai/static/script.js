function showResult(data, elapsed) {
  resultEmpty.hidden = true;
  resultContent.hidden = false;
  const top = data.top3[0];

  inferenceTime.textContent = `${elapsed}ms`;
  animateNumber(confidenceVal, 0, top.confidence * 100, 800);
  confidenceFill.style.width = '0%';
  setTimeout(() => { confidenceFill.style.width = `${top.confidence * 100}%`; }, 100);

  // Handle "unknown" (low confidence)
  if (data.predicted_class === 'unknown') {
    resultClass.textContent = 'UNKNOWN';
    resultClass.style.color = '#ff4466';
    resultClass.style.textShadow = '0 0 30px rgba(255, 68, 102, 0.4)';
    alternativesEl.innerHTML = `
      <div style="padding: 12px 0; color: #94a3b8; font-size: 12px; line-height: 1.6;">
        Low confidence (${(top.confidence * 100).toFixed(1)}%).<br/>
        This image may not be a metal surface.
      </div>
    `;
    return;
  }

  // Normal prediction
  resultClass.style.color = '';
  resultClass.style.textShadow = '';
  resultClass.textContent = FRIENDLY[top.class_name] || top.class_name;

  alternativesEl.innerHTML = '';
  data.top3.slice(1).forEach((alt) => {
    const row = document.createElement('div');
    row.className = 'alt-row';
    row.innerHTML = `
      <span class="alt-name">${FRIENDLY[alt.class_name] || alt.class_name}</span>
      <span class="alt-conf">${(alt.confidence * 100).toFixed(2)}%</span>
    `;
    alternativesEl.appendChild(row);
  });
}