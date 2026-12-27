/**
 * Render a 13-rod physical-style Soroban abacus (Black frame, cream rods,
 * red unit dots on the reckoning bar, orange/brown beads).
 * Places are right-aligned to the rightmost rods (Ones = rod 13, Tens = rod 12, ...).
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

  const TOTAL_RODS = Math.max(13, places.length * 2 - 1);
  const centerIdx = Math.floor(TOTAL_RODS / 2);
  const rodOffset = centerIdx - (places.length - 1);

  const rodSpacing = 58;
  const padX = 22;
  const W = padX * 2 + TOTAL_RODS * rodSpacing;
  const H = 260;
  const frameTop = 26;
  const frameH = 200;
  const barY = 82;
  const beadW = 48;
  const beadH = 19;

  const frameStroke = allCorrect ? '#1b5e20' : '#181818';
  const barFill = allCorrect ? '#1b5e20' : '#141414';

  const formatShort = (p) => {
    const map = {
      ones: 'O', tens: 'T', hundreds: 'H',
      thousands: 'Th', ten_thousands: '10Th',
      hundred_thousands: '100Th', millions: 'M'
    };
    return map[p] || p;
  };

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:780px;display:block;margin:auto;" xmlns="http://www.w3.org/2000/svg">`;
  // Outer black frame
  svg += `<rect x="${padX}" y="${frameTop}" width="${W - padX * 2}" height="${frameH}" rx="8" fill="#ffffff" stroke="${frameStroke}" stroke-width="11"/>`;

  // Draw all 13 rods
  const rodXs = [];
  for (let i = 0; i < TOTAL_RODS; i++) {
    const rx = padX + rodSpacing * (i + 0.5);
    rodXs.push(rx);
    const placeIdx = i - rodOffset;
    const placeName = placeIdx >= 0 ? places[placeIdx] : null;
    if (placeName && errorRods.has(placeName)) {
      svg += `<rect x="${rx - 27}" y="${frameTop + 6}" width="54" height="${frameH - 12}" rx="4" fill="rgba(230,25,20,0.14)" stroke="#e61914" stroke-width="2" stroke-dasharray="4,3"/>`;
    }
    svg += `<line x1="${rx}" y1="${frameTop + 5}" x2="${rx}" y2="${frameTop + frameH - 5}" stroke="#e6d3b3" stroke-width="6"/>`;
  }

  // Reckoning bar + red unit dots centered on centerIdx (every 3 rods from center)
  svg += `<rect x="${padX + 4}" y="${barY}" width="${W - padX * 2 - 8}" height="11" fill="${barFill}"/>`;
  for (let i = 0; i < TOTAL_RODS; i++) {
    if ((i - centerIdx) % 3 === 0) {
      svg += `<circle cx="${rodXs[i]}" cy="${barY + 5.5}" r="${i === centerIdx ? 3.5 : 2.6}" fill="#e61914"/>`;
    }
  }

  // Orange-brown soroban bicone beads
  const drawBead = (cx, cy, fill, active) => {
    const hw = beadW / 2;
    const hh = beadH / 2;
    const pts = `${cx - hw},${cy} ${cx - hw * 0.52},${cy - hh} ${cx + hw * 0.52},${cy - hh} ${cx + hw},${cy} ${cx + hw * 0.52},${cy + hh} ${cx - hw * 0.52},${cy + hh}`;
    const stroke = active ? '#4a2104' : '#7a3e12';
    const sw = active ? 1.8 : 1.1;
    const opacity = active ? '1' : '0.68';
    return `<polygon points="${pts}" fill="${fill}" fill-opacity="${opacity}" stroke="${stroke}" stroke-width="${sw}"/>`;
  };

  for (let i = 0; i < TOTAL_RODS; i++) {
    const rx = rodXs[i];
    const placeIdx = i - rodOffset;
    const placeName = placeIdx >= 0 ? places[placeIdx] : null;
    const rod = placeName ? (config[placeName] || { upper: 0, lower: 0 }) : { upper: 0, lower: 0 };

    const isErr = placeName && errorRods.has(placeName);
    const fill = isErr ? '#e61914' : (allCorrect && placeName ? '#2e7d32' : '#d96b1f');

    // Upper bead (active = pushed DOWN touching bar)
    const upperY = rod.upper ? (barY - beadH / 2 - 2) : (frameTop + 16);
    svg += drawBead(rx, upperY, fill, Boolean(rod.upper));

    // 4 Lower beads (active = pushed UP touching bar)
    for (let b = 0; b < 4; b++) {
      const isActive = b < rod.lower;
      const cy = isActive
        ? (barY + 11 + beadH / 2 + 2 + b * (beadH + 2))
        : (frameTop + frameH - 16 - (3 - b) * (beadH + 2));
      svg += drawBead(rx, cy, fill, isActive);
    }

    if (placeName) {
      const digit = 5 * (rod.upper ? 1 : 0) + (rod.lower || 0);
      const labelColor = isErr ? '#e61914' : (allCorrect ? '#1b5e20' : '#222');
      svg += `<text x="${rx}" y="17" text-anchor="middle" font-size="13" font-weight="700" fill="${labelColor}">${formatShort(placeName)}</text>`;
      svg += `<text x="${rx}" y="${H - 10}" text-anchor="middle" font-size="13" font-weight="700" fill="${labelColor}">${digit}</text>`;
    }
  }

  svg += `</svg>`;
  container.innerHTML = svg;
};
