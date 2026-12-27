/**
 * Render an N-rod red-themed soroban abacus dynamically as an inline SVG.
 * @param {HTMLElement} container
 * @param {Object} config - { hundreds: {upper, lower}, tens: {upper, lower}, ones: {upper, lower}, ... }
 * @param {Object} options - { errorRods: ['ones'], allCorrect: false }
 */
window.renderAbacusSVG = function renderAbacusSVG(container, config, options = {}) {
  if (!container || !config) return;
  const errorRods = new Set(options.errorRods || []);
  const allCorrect = Boolean(options.allCorrect);
  const PLACE_ORDER = [
    'billions', 'hundred_millions', 'ten_millions', 'millions',
    'hundred_thousands', 'ten_thousands', 'thousands', 'hundreds', 'tens', 'ones'
  ];
  const places = Object.keys(config).sort((a, b) => {
    const ia = PLACE_ORDER.indexOf(a);
    const ib = PLACE_ORDER.indexOf(b);
    if (ia !== -1 && ib !== -1) return ia - ib;
    if (ia !== -1) return -1;
    if (ib !== -1) return 1;
    return b.localeCompare(a);
  });
  if (!places.length) return;

  const formatLabel = (p) => {
    const map = {
      ones: 'Ones', tens: 'Tens', hundreds: 'Hundreds',
      thousands: 'Thousands', ten_thousands: '10-Thousands',
      hundred_thousands: '100-Thousands', millions: 'Millions'
    };
    return map[p] || p.replace('_', ' ');
  };

  const rodSpacing = 120;
  const padX = 20;
  const W = Math.max(420, padX * 2 + places.length * rodSpacing + 20);
  const H = 290;
  const frameTop = 30;
  const frameH = 230;
  const barY = 95;
  const startX = (W - (places.length - 1) * rodSpacing) / 2;
  const rodXs = places.map((_, i) => startX + i * rodSpacing);
  const beadW = 64;
  const beadH = 22;

  const frameStroke = allCorrect ? '#2e7d32' : '#7b1f1f';
  const barFill = allCorrect ? '#1b5e20' : '#5e1414';

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${Math.max(420, places.length * 135)}px;display:block;margin:auto;" xmlns="http://www.w3.org/2000/svg">`;
  svg += `<rect x="${padX}" y="${frameTop}" width="${W - padX * 2}" height="${frameH}" rx="10" fill="#fffafa" stroke="${frameStroke}" stroke-width="10"/>`;

  places.forEach((p, idx) => {
    if (errorRods.has(p)) {
      svg += `<rect x="${rodXs[idx] - 46}" y="${frameTop + 6}" width="92" height="${frameH - 12}" rx="6" fill="rgba(211,47,47,0.12)" stroke="#d32f2f" stroke-width="2" stroke-dasharray="5,3"/>`;
    }
  });

  rodXs.forEach((rx) => {
    svg += `<line x1="${rx}" y1="${frameTop + 5}" x2="${rx}" y2="${frameTop + frameH - 5}" stroke="#b8a8a8" stroke-width="6"/>`;
  });

  svg += `<rect x="${padX + 4}" y="${barY}" width="${W - padX * 2 - 8}" height="12" fill="${barFill}"/>`;

  const drawBead = (cx, cy, fill, active) => {
    const hw = beadW / 2;
    const hh = beadH / 2;
    const pts = `${cx - hw},${cy} ${cx - hw * 0.55},${cy - hh} ${cx + hw * 0.55},${cy - hh} ${cx + hw},${cy} ${cx + hw * 0.55},${cy + hh} ${cx - hw * 0.55},${cy + hh}`;
    const stroke = active ? '#2b0606' : '#8a5a5a';
    const sw = active ? 2 : 1;
    const opacity = active ? '1' : '0.42';
    return `<polygon points="${pts}" fill="${fill}" fill-opacity="${opacity}" stroke="${stroke}" stroke-width="${sw}"/>`;
  };

  places.forEach((p, idx) => {
    const rx = rodXs[idx];
    const rod = config[p] || { upper: 0, lower: 0 };
    const fill = allCorrect ? '#2e7d32' : (errorRods.has(p) ? '#ff1744' : '#e61914');

    const upperY = rod.upper ? (barY - beadH / 2 - 2) : (frameTop + 18);
    svg += drawBead(rx, upperY, fill, Boolean(rod.upper));

    for (let i = 0; i < 4; i++) {
      const isActive = i < rod.lower;
      const cy = isActive
        ? (barY + 12 + beadH / 2 + 2 + i * (beadH + 2))
        : (frameTop + frameH - 18 - (3 - i) * (beadH + 2));
      svg += drawBead(rx, cy, fill, isActive);
    }

    const digit = 5 * (rod.upper ? 1 : 0) + (rod.lower || 0);
    const labelColor = allCorrect ? '#1b5e20' : (errorRods.has(p) ? '#c62828' : '#3b1515');
    svg += `<text x="${rx}" y="18" text-anchor="middle" font-size="13" font-weight="700" fill="${labelColor}">${formatLabel(p)}</text>`;
    svg += `<text x="${rx}" y="${H - 6}" text-anchor="middle" font-size="15" font-weight="700" fill="${labelColor}">${digit} (U${rod.upper ? 1 : 0} L${rod.lower || 0})</text>`;
  });

  svg += `</svg>`;
  container.innerHTML = svg;
};
