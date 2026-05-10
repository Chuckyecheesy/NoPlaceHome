document.addEventListener('DOMContentLoaded', () => {
    const GOOGLE_GEOCODE_API_KEY =
        window.GOOGLE_GEOCODE_API_KEY ||
        window.APP_CONFIG?.GOOGLE_GEOCODE_API_KEY ||
        document.querySelector('meta[name="google-geocode-api-key"]')?.content ||
        '';

    const W_PRESSURE = 0.40;
    const W_OFFLINE = 0.35;
    const W_FUNDING = 0.25;

    const map = L.map('map', {
        zoomControl: false,
        attributionControl: false
    }).setView([43.73, -79.43], 10.5);

    L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
        maxZoom: 19
    }).addTo(map);

    const markerLayer = L.layerGroup().addTo(map);
    let selectedRiskView = 'current';

    /** Wheel over the explanation panel scrolls the panel, not the map. */
    map.on('popupopen', (ev) => {
        const popupEl = ev.popup.getElement();
        popupEl?.querySelectorAll('.popup-facing-scroll, .snapshot-scroll').forEach((scrollEl) => {
            if (L.DomEvent?.disableScrollPropagation) {
                L.DomEvent.disableScrollPropagation(scrollEl);
            }
            if (L.DomEvent?.on) {
                L.DomEvent.on(scrollEl, 'wheel', L.DomEvent.stopPropagation);
                L.DomEvent.on(scrollEl, 'mousewheel', L.DomEvent.stopPropagation);
            }
        });
    });

    /** Side panel + region list + agent reply: mouse wheel scrolls these, not the map. */
    const stopMapWheel = (el) => {
        if (!el) return;
        if (L.DomEvent?.disableScrollPropagation) {
            L.DomEvent.disableScrollPropagation(el);
        }
        if (L.DomEvent?.on) {
            L.DomEvent.on(el, 'wheel', L.DomEvent.stopPropagation);
            L.DomEvent.on(el, 'mousewheel', L.DomEvent.stopPropagation);
        }
    };
    document.querySelectorAll('.info-panel, .region-summary-scroll, .ask-agent-panel, #agent-answer').forEach(stopMapWheel);

    const regionFallbackCoords = {
        Toronto: [43.6532, -79.3832],
        Mississauga: [43.5890, -79.6441],
        Etobicoke: [43.6205, -79.5132],
        Scarborough: [43.7764, -79.2318],
        "North York": [43.7615, -79.4111],
        Vaughan: [43.8563, -79.5085]
    };

    const customIcon = L.divIcon({
        className: 'custom-marker',
        html: '<div class="marker-pin"></div>',
        iconSize: [30, 42],
        iconAnchor: [15, 42]
    });

    const futureIcon = L.divIcon({
        className: 'custom-marker future-marker',
        html: '<div class="marker-pin marker-pin-future"></div>',
        iconSize: [30, 42],
        iconAnchor: [15, 42]
    });

    const geocodeAddress = async (address) => {
        if (!GOOGLE_GEOCODE_API_KEY || !address) return null;

        const url = `https://maps.googleapis.com/maps/api/geocode/json?address=${encodeURIComponent(address)}&key=${encodeURIComponent(GOOGLE_GEOCODE_API_KEY)}`;
        const response = await fetch(url);
        if (!response.ok) return null;

        const data = await response.json();
        if (data.status !== 'OK' || !data.results?.length) return null;

        const location = data.results[0].geometry?.location;
        if (!location) return null;

        return [location.lat, location.lng];
    };

    const distanceKm = (a, b) => {
        const toRad = (deg) => (deg * Math.PI) / 180;
        const [lat1, lon1] = a;
        const [lat2, lon2] = b;
        const dLat = toRad(lat2 - lat1);
        const dLon = toRad(lon2 - lon1);
        const x =
            Math.sin(dLat / 2) * Math.sin(dLat / 2) +
            Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) *
            Math.sin(dLon / 2) * Math.sin(dLon / 2);
        const c = 2 * Math.atan2(Math.sqrt(x), Math.sqrt(1 - x));
        return 6371 * c;
    };

    const riskClassName = (riskLevel) => {
        if (riskLevel === 'Critical' || riskLevel === 'High') return 'risk-high';
        return 'risk-mid';
    };

    const escapeHtml = (value) => {
        if (value === null || value === undefined) return '';
        return String(value)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;');
    };

    const fmtNum = (v) => {
        if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
        if (typeof v === 'number' && !Number.isInteger(v)) return String(Math.round(v * 10000) / 10000);
        return String(v);
    };

    const topDriverLine = (region) => {
        if (region.top_driver) return region.top_driver;
        if (region.pressure === undefined || region.pressure === null) return '';
        const p = Number(region.pressure);
        const o = Number(region.offline_pct);
        const f = Number(region.funding_mismatch);
        if ([p, o, f].some((x) => Number.isNaN(x))) return '';
        const parts = [
            ['pressure', W_PRESSURE * p],
            ['offline_pct', W_OFFLINE * o],
            ['funding_mismatch', W_FUNDING * f]
        ];
        const [name] = parts.reduce((a, b) => (b[1] > a[1] ? b : a));
        const labels = {
            pressure: 'low unoccupied-room slack (pressure)',
            offline_pct: 'rooms marked unavailable (offline_pct)',
            funding_mismatch: 'actual vs funded capacity mismatch (funding_mismatch)'
        };
        return `Top contributor to the score: ${name} — ${labels[name]}`;
    };

    /** Latest-day raw risk vs average of up to six prior days (same shelter timeseries). */
    const formatTrendBlock = (region) => {
        if (region.risk_trend == null || region.status !== 'From data') return '';

        const dir = region.risk_trend;
        const headline =
            dir === 'up'
                ? 'Uptick vs recent days'
                : dir === 'down'
                  ? 'Easing vs recent days'
                  : 'Stable vs recent days';

        const snap = region.risk_score_snapshot;
        const prior = region.risk_prior_6d_mean;
        const delta = region.risk_trend_delta;

        let detail = '';
        if (
            typeof snap === 'number' &&
            typeof prior === 'number' &&
            typeof delta === 'number' &&
            !Number.isNaN(snap) &&
            !Number.isNaN(prior) &&
            !Number.isNaN(delta)
        ) {
            const snapPct = (snap * 100).toFixed(1);
            const priorPct = (prior * 100).toFixed(1);
            const deltaPct = (delta * 100).toFixed(1);
            const sign = delta >= 0 ? '+' : '';
            const cmp =
                dir === 'up' ? 'above' : dir === 'down' ? 'below' : 'near';
            detail = ` Raw risk on the latest date is ${snapPct}%; the average over the six prior reporting dates at this site is ${priorPct}% (${sign}${deltaPct} pts ${cmp} that average). This compares daily raw scores for the same shelter—not the 7-day smoothed headline number.`;
        } else {
            detail =
                ' Compares the latest day’s raw risk to the average of up to six earlier days for this shelter (same site, same data series).';
        }

        return `<div class="popup-trend"><strong>${escapeHtml(headline)}</strong><span class="popup-trend-detail">${detail}</span></div>`;
    };

    const deterministicRiskSummary = (region) => {
        if (
            !['From data', 'Forecast'].includes(region.status) ||
            region.pressure === undefined ||
            region.pressure === null
        ) {
            return '';
        }
        const parts = [];
        const occ = region.occupancy_rate_rooms;
        if (region.forecast && region.predicted_occupancy != null) {
            parts.push(`Forecasted occupied rooms are ${fmtNum(region.predicted_occupancy)} for this shelter.`);
        }
        if (occ != null && occ >= 99) {
            parts.push('Room occupancy rate is at or near full capacity for this snapshot.');
        }
        if (region.availability_ratio != null && !Number.isNaN(region.availability_ratio)) {
            const pct = (region.availability_ratio * 100).toFixed(0);
            parts.push(`About ${pct}% of capacity is still unoccupied (availability ratio).`);
        }
        if (region.pressure >= 0.55) {
            parts.push('Capacity pressure is elevated: relatively few rooms are unoccupied.');
        } else if (region.pressure >= 0.35) {
            parts.push('Capacity pressure is moderate: some spare rooms remain, but the site is not lightly loaded.');
        }
        if (region.offline_pct != null && region.offline_pct >= 0.15) {
            parts.push(
                `Roughly ${(region.offline_pct * 100).toFixed(0)}% of capacity is unavailable (offline/unusable rooms).`
            );
        }
        if (region.funding_gap_rooms != null && region.funding_gap_rooms < 0) {
            parts.push(
                'Unoccupied rooms are below the funded room baseline (negative funding gap), which limits operational slack.'
            );
        }
        if (region.funding_mismatch != null && region.funding_mismatch >= 0.08) {
            parts.push('Actual versus funded capacity differs enough to add planning and mismatch risk.');
        }
        if (!parts.length) {
            return '';
        }
        return parts.join(' ');
    };

    const dataSnapshotHtml = (region) => {
        if (!['From data', 'Forecast'].includes(region.status)) return '';
        const rows = [
            [region.forecast ? 'forecast_date' : 'occupancy_date', region.forecast ? region.forecast_date : region.occupancy_date],
            ...(region.forecast ? [['predicted_occupancy', fmtNum(region.predicted_occupancy)]] : []),
            ['unoccupied_rooms', fmtNum(region.unoccupied_rooms)],
            ['unavailable_rooms', fmtNum(region.unavailable_rooms)],
            ['capacity_actual_room', fmtNum(region.capacity_actual_room)],
            ['capacity_funded_room', fmtNum(region.capacity_funded_room)],
            ['pressure', fmtNum(region.pressure)],
            ['offline_pct', fmtNum(region.offline_pct)],
            ['funding_mismatch', fmtNum(region.funding_mismatch)],
            ['funding_gap_rooms', fmtNum(region.funding_gap_rooms)],
            ['availability_ratio', fmtNum(region.availability_ratio)]
        ];
        const inner = rows
            .map(
                ([k, v]) =>
                    `<div class="snapshot-row"><span class="snapshot-k">${escapeHtml(k)}</span><span class="snapshot-v">${escapeHtml(v)}</span></div>`
            )
            .join('');
        return `<div class="popup-section snapshot-block">
            <div class="popup-section-title">Data snapshot (computed)</div>
            <div class="snapshot-scroll">${inner}</div>
        </div>`;
    };

    /** Turn model driver tokens like "pressure=1.0" into plain sentences. */
    const driverTokenToSentence = (token) => {
        const t = String(token).trim();
        const eq = t.indexOf('=');
        if (eq <= 0) return t;
        const key = t.slice(0, eq).trim();
        const raw = t.slice(eq + 1).trim();
        const num = parseFloat(raw);
        const hasNum = !Number.isNaN(num);

        const pct = hasNum ? `${(num * 100).toFixed(1)}%` : raw;

        switch (key) {
            case 'pressure':
                return hasNum
                    ? `Capacity pressure is ${num.toFixed(2)} on a 0–1 scale (${num >= 0.85 ? 'very little spare room slack' : num >= 0.5 ? 'limited slack' : 'some slack remaining'}).`
                    : `Capacity pressure: ${raw}.`;
            case 'offline_pct':
                return hasNum
                    ? `About ${pct} of physical capacity is unavailable or offline (maintenance, closures, or unusable inventory).`
                    : `Offline share: ${raw}.`;
            case 'funding_mismatch':
                return hasNum
                    ? `Actual versus funded capacity differs (normalized mismatch score ${num.toFixed(3)}).`
                    : `Funding mismatch: ${raw}.`;
            case 'funding_gap_rooms':
                return hasNum
                    ? `Unoccupied rooms minus funded baseline is ${num > 0 ? '+' : ''}${num.toFixed(1)} rooms (negative often means little slack versus funded capacity).`
                    : `Funding gap (rooms): ${raw}.`;
            case 'occupancy_rate_rooms':
                return hasNum
                    ? `Reported room occupancy rate is ${num.toFixed(1)}%.`
                    : `Occupancy rate: ${raw}.`;
            case 'availability_ratio':
                return hasNum
                    ? `About ${pct} of capacity counted as unoccupied (availability ratio).`
                    : `Availability ratio: ${raw}.`;
            case 'risk_score':
                return hasNum
                    ? `Smoothed composite risk score is ${num.toFixed(3)} (0–1).`
                    : `Risk score: ${raw}.`;
            case 'risk_score_snapshot':
                return hasNum
                    ? `Same-day snapshot score is ${num.toFixed(3)} (0–1).`
                    : `Snapshot score: ${raw}.`;
            default:
                return `${key.replace(/_/g, ' ')} is ${raw}.`;
        }
    };

    const structuredExplanationHtml = (region) => {
        const s = region.explanation_structured;
        if (s && typeof s === 'object' && (s.summary || (s.drivers && s.drivers.length))) {
            const summaryPara = s.summary
                ? `<p class="popup-summary">${escapeHtml(s.summary)}</p>`
                : '';
            const driverList = s.drivers || [];
            const plainDrivers = driverList
                .map((d) => driverTokenToSentence(d))
                .map((sentence) => escapeHtml(sentence))
                .join(' ');
            const driversPara =
                plainDrivers.trim().length > 0
                    ? `<p class="popup-plain-drivers"><strong>What the numbers highlight:</strong> ${plainDrivers}</p>`
                    : '';
            const caveats = s.caveats
                ? `<p class="popup-caveats"><strong>Note:</strong> ${escapeHtml(s.caveats)}</p>`
                : '';
            return `<div class="popup-section popup-facing-section">
                <div class="popup-section-title">What this shelter is facing</div>
                <div class="popup-facing-scroll">
                    ${summaryPara}
                    ${driversPara}
                    ${caveats}
                </div>
            </div>`;
        }
        const narrative = region.explanation || deterministicRiskSummary(region);
        if (!narrative) return '';
        const note =
            !region.explanation && narrative
                ? '<div class="popup-note">From computed metrics (run explain_regions.py for AI wording).</div>'
                : '';
        return `<div class="popup-section popup-facing-section">
            <div class="popup-section-title">What this shelter is facing</div>
            <div class="popup-facing-scroll">
                ${note}
                <p class="popup-summary">${escapeHtml(narrative)}</p>
            </div>
        </div>`;
    };

    const renderRegionSummary = (regions, futureRegions = [], view = 'both') => {
        const list = document.getElementById('location-list');
        if (!list) return;
        list.innerHTML = '';

        const addSummaryItem = (region, labelSuffix = '', isForecast = false) => {
            const item = document.createElement('div');
            item.className = `location-item${isForecast ? ' location-item-forecast' : ''}`;

            const name = document.createElement('span');
            name.className = 'location-name';
            name.textContent = `${region.region}${labelSuffix}`;

            const risk = document.createElement('span');
            risk.className = `risk-level ${isForecast ? 'risk-forecast' : riskClassName(region.risk_level)}`;
            risk.textContent = region.risk_score === null ? 'No data' : `${(region.risk_score * 100).toFixed(1)}%`;

            item.appendChild(name);
            item.appendChild(risk);
            list.appendChild(item);
        };

        if (view === 'current' || view === 'both') {
            regions.forEach((region) => addSummaryItem(region));
        }
        if (view === 'forecast' || view === 'both') {
            futureRegions.forEach((region) => addSummaryItem(region, ' Forecast', true));
        }
    };

    const addMarkerForRegion = async (region, options = {}) => {
        if (region.risk_score === null || region.risk_level === 'Unknown') {
            return;
        }

        const isForecast = Boolean(options.forecast || region.forecast);
        const icon = options.icon || customIcon;

        const addressParts = [
            region.address || '',
            region.city || region.region || '',
            region.postal_code || '',
            'Ontario',
            'Canada'
        ].filter(Boolean);
        const baseAddress = addressParts.join(', ');
        const fallbackCoords = regionFallbackCoords[region.region] || [43.73, -79.43];

        const geocodedCoords =
            isForecast || region.risk_level === 'High' || region.risk_level === 'Critical'
                ? (await geocodeAddress(baseAddress)) || fallbackCoords
                : fallbackCoords;
        const coords =
            distanceKm(geocodedCoords, fallbackCoords) <= 20 ? geocodedCoords : fallbackCoords;

        const marker = L.marker(coords, { icon }).addTo(markerLayer);

        const driverLine = topDriverLine(region);
        const driverBlock = driverLine
            ? `<div class="popup-top-driver">${escapeHtml(driverLine)}</div>`
            : '';

        const trend = formatTrendBlock(region);

        let riskScoreLine = `<div><strong>${isForecast ? 'Forecast Risk' : 'Risk (7-day avg)'}:</strong> ${(region.risk_score * 100).toFixed(1)}%</div>`;
        if (
            !isForecast &&
            region.risk_score_snapshot != null &&
            typeof region.risk_score_snapshot === 'number' &&
            Math.abs(region.risk_score_snapshot - region.risk_score) > 0.005
        ) {
            riskScoreLine += `<div><strong>Same-day snapshot:</strong> ${(region.risk_score_snapshot * 100).toFixed(1)}%</div>`;
        }
        if (isForecast && region.forecast_date) {
            riskScoreLine += `<div><strong>Forecast Date:</strong> ${escapeHtml(region.forecast_date)}</div>`;
        }
        if (isForecast && region.predicted_occupancy != null) {
            riskScoreLine += `<div><strong>Predicted Occupancy:</strong> ${escapeHtml(fmtNum(region.predicted_occupancy))}</div>`;
        }

        const explHtml = structuredExplanationHtml(region);
        const snapHtml = dataSnapshotHtml(region);

        const popupContent = `
            <div class="popup-inner">
                <h3 class="popup-title${isForecast ? ' popup-title-future' : ''}">${escapeHtml(isForecast ? `Forecast: ${region.region}` : region.region)}</h3>
                <div class="popup-body">
                    <div><strong>Shelter:</strong> ${escapeHtml(region.location_name || 'N/A')}</div>
                    <div><strong>Address:</strong> ${escapeHtml(region.address || 'N/A')}</div>
                    <div><strong>Postal:</strong> ${escapeHtml(region.postal_code || 'N/A')}</div>
                    ${riskScoreLine}
                    <div><strong>Risk Level:</strong> <span class="popup-risk-level">${escapeHtml(region.risk_level || 'Unknown')}</span></div>
                    ${trend}
                    <div class="popup-status">Status: ${escapeHtml(region.status || 'N/A')}</div>
                    ${driverBlock}
                    ${explHtml}
                    ${snapHtml}
                </div>
            </div>
        `;

        marker.bindPopup(popupContent);
    };

    const renderMapMarkers = async (regions, futureRegions = [], view = 'both') => {
        markerLayer.clearLayers();

        const mappableRegions = regions.filter(
            (region) => region.risk_score !== null && region.risk_level !== 'Unknown'
        );
        const mappableFutureRegions = futureRegions.filter(
            (region) => region.risk_score !== null && region.risk_level !== 'Unknown'
        );

        const markerTasks = [];
        if (view === 'current' || view === 'both') {
            markerTasks.push(...mappableRegions.map((region) => addMarkerForRegion(region)));
        }
        if (view === 'forecast' || view === 'both') {
            markerTasks.push(
                ...mappableFutureRegions.map((region) =>
                    addMarkerForRegion(region, { forecast: true, icon: futureIcon })
                )
            );
        }

        await Promise.all(markerTasks);
    };

    const updateRiskViewButtons = () => {
        document.querySelectorAll('[data-risk-view]').forEach((btn) => {
            btn.classList.toggle('active', btn.dataset.riskView === selectedRiskView);
        });
    };

    const attachRiskViewControls = (regions, futureRegions) => {
        document.querySelectorAll('[data-risk-view]').forEach((btn) => {
            btn.addEventListener('click', async () => {
                selectedRiskView = btn.dataset.riskView || 'both';
                updateRiskViewButtons();
                renderRegionSummary(regions, futureRegions, selectedRiskView);
                await renderMapMarkers(regions, futureRegions, selectedRiskView);
            });
        });
        updateRiskViewButtons();
    };

    const extractAgentAnswer = (data) => {
        if (typeof data === 'string') return data;
        if (typeof data?.answer === 'string') return data.answer;
        if (typeof data?.generated_text === 'string') return data.generated_text;

        const choice = data?.choices?.[0];
        if (typeof choice?.message?.content === 'string') return choice.message.content;
        if (typeof choice?.delta?.content === 'string') return choice.delta.content;
        if (typeof choice?.text === 'string') return choice.text;

        return JSON.stringify(data, null, 2);
    };

    const setAgentAnswer = (message, state = '') => {
        const answerEl = document.getElementById('agent-answer');
        if (!answerEl) return;
        answerEl.className = `agent-answer${state ? ` ${state}` : ''}`;
        answerEl.textContent = message;
        const isLoading = state === 'agent-answer-loading';
        if (message && !isLoading) {
            requestAnimationFrame(() => {
                answerEl.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'nearest' });
            });
        }
    };

    const askAgent = async (question) => {
        const trimmed = question.trim();
        if (!trimmed) {
            setAgentAnswer('Enter a question for the Shelter Risk Operations Agent.', 'agent-answer-error');
            return;
        }

        setAgentAnswer('Asking deployed watsonx agent...', 'agent-answer-loading');

        const timeoutMs = 120000;
        try {
            const controller = new AbortController();
            const timer = setTimeout(() => controller.abort(), timeoutMs);

            const response = await fetch('/ask-agent', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ question: trimmed }),
                signal: controller.signal
            });

            clearTimeout(timer);

            let data;
            try {
                data = await response.json();
            } catch {
                setAgentAnswer(
                    `Agent unavailable: bad response from server (HTTP ${response.status}). Keep agent_server.py running and use http://127.0.0.1:${window.location.port || '8000'}/`,
                    'agent-answer-error'
                );
                return;
            }

            if (!response.ok) {
                let msg = data.error || `Agent request failed (${response.status})`;
                if (typeof data.detail === 'string' && data.detail.length) {
                    const tail = data.detail.length > 400 ? `${data.detail.slice(0, 400)}…` : data.detail;
                    msg = `${msg}: ${tail}`;
                }
                throw new Error(msg);
            }

            const rawAnswer = extractAgentAnswer(data);
            const answerText =
                typeof rawAnswer === 'string' && rawAnswer.trim().length > 0
                    ? rawAnswer
                    : '(No text in agent reply — check watsonx deployment and agent_server.py terminal output.)';
            setAgentAnswer(answerText);
        } catch (error) {
            const msg =
                error.name === 'AbortError'
                    ? `Timed out after ${timeoutMs / 1000}s — watsonx may be slow or unreachable.`
                    : error.message;
            setAgentAnswer(`Agent unavailable: ${msg}`, 'agent-answer-error');
        }
    };

    const attachAgentControls = () => {
        const input = document.getElementById('agent-question');
        const submit = document.getElementById('ask-agent-submit');

        document.querySelectorAll('[data-agent-question]').forEach((btn) => {
            btn.addEventListener('click', () => {
                if (input) input.value = btn.dataset.agentQuestion || '';
                askAgent(btn.dataset.agentQuestion || '');
            });
        });

        if (submit && input) {
            submit.addEventListener('click', () => askAgent(input.value));
            input.addEventListener('keydown', (event) => {
                if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
                    askAgent(input.value);
                }
            });
        }
    };

    const loadRegionData = async () => {
        const explained = await fetch('highest_risk_regions_explained.json');
        if (explained.ok) {
            const data = await explained.json();
            const future = await loadFutureRegionData();
            return {
                regions: data.regions || [],
                futureRegions: future.regions || [],
                generated_at: data.generated_at || null,
                data_snapshot_through: data.data_snapshot_through || null,
                methodology: data.methodology || null
            };
        }
        const fallback = await fetch('highest_risk_regions.json');
        if (!fallback.ok) throw new Error('Could not load region JSON');
        const data = await fallback.json();
        const future = await loadFutureRegionData();
        return {
            regions: data.regions || [],
            futureRegions: future.regions || [],
            generated_at: null,
            data_snapshot_through: data.data_snapshot_through || null,
            methodology: null
        };
    };

    const loadFutureRegionData = async () => {
        try {
            const explained = await fetch('future_highest_risk_regions_explained.json');
            if (explained.ok) {
                const data = await explained.json();
                return { regions: data.regions || [] };
            }
            const response = await fetch('future_highest_risk_regions.json');
            if (!response.ok) return { regions: [] };
            const data = await response.json();
            return { regions: data.regions || [] };
        } catch {
            return { regions: [] };
        }
    };

    const fillMethodologyModal = (methodology, dataSnapshotThrough) => {
        const el = document.getElementById('methodology-body');
        if (!el) return;
        const snapP = dataSnapshotThrough
            ? `<p><strong>Latest observation in source file</strong> — ${escapeHtml(dataSnapshotThrough)} (most recent <code>occupancy_date</code> loaded).</p>`
            : '';
        if (methodology && typeof methodology === 'object') {
            el.innerHTML = `
                ${snapP}
                <p><strong>Risk score</strong> — ${escapeHtml(methodology.risk_score || '')}</p>
                <p><strong>Regional selection</strong> — ${escapeHtml(methodology.regional_pick || '')}</p>
                <p><strong>Data</strong> — ${escapeHtml(methodology.data_attribution || '')}</p>
                ${methodology.llm_backend ? `<p><strong>Explanations</strong> — ${escapeHtml(methodology.llm_backend)}</p>` : ''}
            `;
        } else if (snapP) {
            el.innerHTML = snapP;
        }
    };

    const bootstrap = async () => {
        try {
            const { regions, futureRegions, generated_at, data_snapshot_through, methodology } = await loadRegionData();
            const metaEl = document.getElementById('last-updated');
            if (metaEl) {
                metaEl.textContent = generated_at
                    ? `Last updated: ${new Date(generated_at).toLocaleString()}`
                    : '';
            }
            const snapBanner = document.getElementById('data-snapshot-banner');
            if (snapBanner) {
                if (data_snapshot_through) {
                    snapBanner.hidden = false;
                    snapBanner.textContent = `Latest data in extract: ${data_snapshot_through}`;
                } else {
                    snapBanner.hidden = true;
                    snapBanner.textContent = '';
                }
            }
            fillMethodologyModal(methodology, data_snapshot_through);

            const modal = document.getElementById('methodology-modal');
            const openBtn = document.getElementById('btn-methodology');
            const closeBtn = document.getElementById('methodology-close');
            if (openBtn && modal) {
                openBtn.addEventListener('click', () => modal.classList.add('open'));
            }
            if (closeBtn && modal) {
                closeBtn.addEventListener('click', () => modal.classList.remove('open'));
            }
            if (modal) {
                modal.addEventListener('click', (e) => {
                    if (e.target === modal) modal.classList.remove('open');
                });
            }

            attachAgentControls();
            attachRiskViewControls(regions, futureRegions || []);
            renderRegionSummary(regions, futureRegions || [], selectedRiskView);
            await renderMapMarkers(regions, futureRegions || [], selectedRiskView);
        } catch (error) {
            console.error(error);
        }
    };

    bootstrap();

    L.control.zoom({
        position: 'bottomright'
    }).addTo(map);
});
