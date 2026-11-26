// State Management
let appState = {
    biomarkers: {},
    presets: {},
    currentCategory: 'all',
    history: [],
    activeRecord: null,
    xaiClassView: null
};

// Category Mapping for Form Filtering
const CATEGORY_MAP = {
    'all': () => true,
    'pathology': (b) => b.category === 'Amyloid/Tau Pathology',
    'neurodegeneration': (b) => b.category === 'Neurodegeneration & Synaptic Injury',
    'inflammation': (b) => b.category === 'Inflammation & Immune Response',
    'vascular': (b) => b.category === 'Vascular & Lipids',
    'metabolic': (b) => b.category === 'Metabolic & Nutritional'
};

const DIAGNOSIS_DESCS = {
    'CN': 'Cognitively Normal (Low Risk)',
    'MCI': 'Mild Cognitive Impairment (Early Decline Stage)',
    'AD': "Alzheimer's Disease (Developed Dementia)"
};

// Initial setup on DOM Load
document.addEventListener("DOMContentLoaded", () => {
    initApp();
});

async function initApp() {
    setupTabNavigation();
    setupCategoryFilters();
    setupPresetSelector();
    setupSearchFilter();
    setupFormSubmission();
    
    // Fetch configuration metadata from server
    try {
        const response = await fetch("/api/metadata");
        if (!response.ok) throw new Error("Failed to fetch metadata");
        const data = await response.json();
        
        appState.biomarkers = data.biomarkers;
        appState.presets = data.presets;
        appState.reference = data.reference || {};
        
        // Render inputs and references
        renderBiomakerSliders();
        renderBiomarkerDictionary();
        
        // Fetch and render historical registry records
        loadRecordsHistory();
    } catch (err) {
        console.error("Error initializing NeuroGuard application:", err);
        alert("Failed to connect to the diagnostic server. Please make sure server.py is running.");
    }
}

// 1. Navigation & View controls
function setupTabNavigation() {
    const navButtons = document.querySelectorAll(".nav-btn");
    const tabContents = document.querySelectorAll(".tab-content");
    const pageTitle = document.getElementById("page-title");
    const pageSubtitle = document.getElementById("page-subtitle");

    const tabMeta = {
        'diagnostic-tab': { title: 'Diagnostic Tool', sub: 'Blood-based biomarkers screening using machine learning' },
        'dictionary-tab': { title: 'Biomarker Index', sub: 'Clinical reference database for neurological blood metrics' },
        'records-tab': { title: 'Patient Records', sub: 'SQLite database historical diagnostic archives' }
    };

    navButtons.forEach(btn => {
        btn.addEventListener("click", () => {
            const targetTab = btn.getAttribute("data-tab");
            
            navButtons.forEach(b => b.classList.remove("active"));
            tabContents.forEach(t => t.classList.remove("active"));
            
            btn.classList.add("active");
            document.getElementById(targetTab).classList.add("active");
            
            // Update page title metadata
            if (tabMeta[targetTab]) {
                pageTitle.innerText = tabMeta[targetTab].title;
                pageSubtitle.innerText = tabMeta[targetTab].sub;
            }

            if (targetTab === 'records-tab') {
                loadRecordsHistory();
            }
        });
    });
}

// 2. Dynamic Biomarker input generation (plain value inputs; the expected range is shown as the placeholder)
function renderBiomakerSliders() {
    const container = document.getElementById("biomarkers-container");
    container.innerHTML = "";

    Object.keys(appState.biomarkers).forEach(key => {
        const b = appState.biomarkers[key];

        const row = document.createElement("div");
        row.className = "biomarker-slider-row";
        row.setAttribute("data-key", key);
        row.setAttribute("data-category-type", b.category);

        row.innerHTML = `
            <div class="biomarker-label-box">
                <span class="b-name">${b.name}</span>
                <span class="b-category">${b.category}</span>
            </div>
            <div class="value-wrapper">
                <input type="number" class="b-num-input" id="num-${key}" min="${b.min}" max="${b.max}" step="any"
                       placeholder="${b.min} – ${b.max}" required>
                <span class="b-unit">${b.unit}</span>
            </div>
        `;
        container.appendChild(row);
    });
}

// 3. (category filter chips removed - only the 5 key biomarkers are shown)
function setupCategoryFilters() {}

// 4. Preset loading behavior
function setupPresetSelector() {
    const presetSelect = document.getElementById("preset-load");
    
    presetSelect.addEventListener("change", (e) => {
        const presetName = e.target.value;
        if (!presetName || !appState.presets[presetName]) return;
        
        const presetValues = appState.presets[presetName];
        
        // Loop through all biomarkers and load preset values
        Object.keys(presetValues).forEach(key => {
            const val = presetValues[key];
            const numEl = document.getElementById(`num-${key}`);
            if (numEl) numEl.value = val;
        });
    });

    // Reset Form button
    document.getElementById("reset-form-btn").addEventListener("click", () => {
        presetSelect.value = "";
        Object.keys(appState.biomarkers).forEach(key => {
            const numEl = document.getElementById(`num-${key}`);
            if (numEl) numEl.value = "";
        });
    });
}

// 5. Submit Diagnostic Form
function setupFormSubmission() {
    const form = document.getElementById("diagnostic-form");
    
    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        
        const submitBtn = document.getElementById("submit-btn");
        const originalText = submitBtn.innerHTML;
        submitBtn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Processing...`;
        submitBtn.disabled = true;
        
        const name = document.getElementById("patient-name").value.trim();
        const age = parseInt(document.getElementById("patient-age").value);
        
        if (!name) {
            alert("Please enter patient name or identifier.");
            submitBtn.innerHTML = originalText;
            submitBtn.disabled = false;
            return;
        }

        // Build biomarker values dict
        const biomarkerValues = {};
        Object.keys(appState.biomarkers).forEach(key => {
            const numEl = document.getElementById(`num-${key}`);
            biomarkerValues[key] = parseFloat(numEl.value);
        });
        const bad = Object.keys(biomarkerValues).filter(k => isNaN(biomarkerValues[k]));
        if (bad.length) {
            alert("Please enter a value for: " + bad.map(k => appState.biomarkers[k].name).join(", "));
            submitBtn.innerHTML = originalText;
            submitBtn.disabled = false;
            return;
        }

        const payload = {
            patient_name: name,
            patient_age: age,
            biomarkers: biomarkerValues
        };

        try {
            const response = await fetch("/api/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            
            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.detail || "Prediction request failed.");
            }
            
            const result = await response.json();
            // the API response does not echo the inputs, so keep the submitted values for the range charts
            if (!result.biomarkers) result.biomarkers = biomarkerValues;
            appState.activeRecord = result;
            appState.xaiClassView = result.predicted_class;
            
            // Render outputs in GUI
            displayDiagnosticResult();
        } catch (err) {
            console.error("Diagnostic error:", err);
            alert("Diagnostics failed: " + err.message);
        } finally {
            submitBtn.innerHTML = originalText;
            submitBtn.disabled = false;
        }
    });
    
    // Class selector dropdown in XAI card
    document.getElementById("xai-class-view").addEventListener("change", (e) => {
        appState.xaiClassView = e.target.value;
        if (appState.activeRecord) {
            renderXAIChart();
        }
    });
}

// 6. Display Diagnostics Panel & XAI Chart
function displayDiagnosticResult() {
    const record = appState.activeRecord;
    if (!record) return;

    // Toggle panels
    document.getElementById("result-placeholder").classList.add("hidden");
    const resultPanel = document.getElementById("result-panel");
    resultPanel.classList.remove("hidden");
    
    // Smooth scroll to result panel on smaller screens
    resultPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

    // Populate data
    document.getElementById("result-timestamp").innerText = record.timestamp;
    
    const diagText = document.getElementById("diagnosis-text");
    diagText.innerText = record.predicted_class;
    diagText.className = "diagnosis-badge class-" + record.predicted_class;
    
    document.getElementById("diagnosis-subtext").innerText = DIAGNOSIS_DESCS[record.predicted_class] || "";

    // Load probabilities in progress bars
    const probs = record.probabilities;
    
    const setProb = (cId, val) => {
        const pct = (val * 100).toFixed(1);
        document.getElementById(`bar-${cId}`).style.width = pct + "%";
        document.getElementById(`val-${cId}`).innerText = pct + "%";
    };
    
    setProb("cn", probs.CN);
    setProb("mci", probs.MCI);
    setProb("ad", probs.AD);

    // Load default XAI class view dropdown
    const xaiDropdown = document.getElementById("xai-class-view");
    xaiDropdown.value = record.predicted_class;
    appState.xaiClassView = record.predicted_class;

    // Render XAI charts
    renderXAIChart();
    try { renderRangeCharts(); } catch (e) { console.error('Range chart error:', e); }
}

// Where does each of the patient's values sit relative to CN / MCI / AD patients in the database?
function percentileOf(quantiles, v) {
    if (v <= quantiles[0]) return 0;
    if (v >= quantiles[100]) return 100;
    for (let i = 1; i <= 100; i++) {
        if (v <= quantiles[i]) {
            const lo = quantiles[i - 1], hi = quantiles[i];
            return i - 1 + (hi === lo ? 0 : (v - lo) / (hi - lo));
        }
    }
    return 100;
}

function renderRangeCharts() {
    const box = document.getElementById("range-charts");
    const record = appState.activeRecord;
    if (!box || !record || !record.biomarkers) return;
    box.innerHTML = "";
    const ref = appState.reference || {};
    const classes = ["CN", "MCI", "AD"];
    const LABEL = { CN: "Normal", MCI: "Mild", AD: "Alzheimer's" };

    Object.keys(appState.biomarkers).forEach(key => {
        const r = ref[key], b = appState.biomarkers[key];
        const val = record.biomarkers[key];
        if (!r || val === undefined || val === null) return;

        // axis spans the whole database range, widened if the patient is outside it
        let lo = Math.min(r.all_quantiles[0], val), hi = Math.max(r.all_quantiles[100], val);
        const pad = (hi - lo) * 0.03; lo = Math.max(0, lo - pad); hi += pad;
        const pos = v => ((Math.min(Math.max(v, lo), hi) - lo) / (hi - lo)) * 100;

        // nearest group = smallest distance to the group median in units of that group's SD
        let best = null;
        classes.forEach(c => {
            const z = Math.abs(val - r[c].median) / (r[c].std || 1);
            if (best === null || z < best.z) best = { c, z };
        });
        const pAll = percentileOf(r.all_quantiles, val);
        const outside = val < r.all_quantiles[0] || val > r.all_quantiles[100];

        const lanes = classes.map(c => `
            <div class="range-lane">
                <span class="lane-label">${LABEL[c]}</span>
                <div class="lane-track">
                    <div class="lane-band ${c}" style="left:${pos(r[c].p5)}%; width:${pos(r[c].p95) - pos(r[c].p5)}%"></div>
                    <div class="lane-box ${c}" style="left:${pos(r[c].p25)}%; width:${pos(r[c].p75) - pos(r[c].p25)}%"></div>
                    <div class="lane-median" style="left:${pos(r[c].median)}%"></div>
                </div>
            </div>`).join("");

        const row = document.createElement("div");
        row.className = "range-row";
        row.innerHTML = `
            <div class="range-head">
                <span class="range-name">${b.name}</span>
                <span class="range-val">${val} ${b.unit}</span>
            </div>
            <div class="range-plot">
                ${lanes}
                <div class="patient-layer"><div class="patient-line" style="left:${pos(val)}%"></div></div>
            </div>
            <div class="range-axis"><span>${lo.toFixed(2)}</span><span>${hi.toFixed(2)} ${b.unit}</span></div>
            <div class="range-note">Closest to the <b class="txt-${best.c}">${LABEL[best.c]} (${best.c})</b> group
                &middot; higher than <b>${pAll.toFixed(0)}%</b> of all patients${outside ? " (outside the database range)" : ""}
                &middot; percentile within group &ndash; ${classes.map(c => `${c} ${percentileOf(r[c].quantiles, val).toFixed(0)}`).join(" &middot; ")}</div>`;
        box.appendChild(row);
    });
}

function renderXAIChart() {
    const record = appState.activeRecord;
    const classToExplain = appState.xaiClassView;
    if (!record || !classToExplain) return;

    const contribs = record.contributions[classToExplain];
    if (!contribs) return;

    const posList = document.getElementById("positive-contributions-list");
    const negList = document.getElementById("negative-contributions-list");
    posList.innerHTML = "";
    negList.innerHTML = "";

    // Filter out baseline bias margin (_bias) and sort
    const sortedContribs = Object.keys(contribs)
        .filter(key => key !== "_bias")
        .map(key => ({
            key: key,
            name: appState.biomarkers[key]?.name || key,
            value: contribs[key]
        }));
        
    // Find maximum magnitude to normalize bars widths
    const maxVal = Math.max(...sortedContribs.map(item => Math.abs(item.value)), 0.0001);

    // Positive Drivers (pushing *towards* selection)
    const positiveDrivers = sortedContribs
        .filter(item => item.value > 0)
        .sort((a, b) => b.value - a.value)
        .slice(0, 5); // Display top 5

    // Negative Drivers (pushing *away* from selection)
    const negativeDrivers = sortedContribs
        .filter(item => item.value < 0)
        .sort((a, b) => a.value - b.value) // Most negative first
        .slice(0, 5); // Display top 5

    const createXaiRow = (item, isPositive) => {
        const widthPct = (Math.abs(item.value) / maxVal) * 100;
        const formattedVal = (item.value > 0 ? "+" : "") + item.value.toFixed(4);
        
        const row = document.createElement("div");
        row.className = "xai-bar-row " + (isPositive ? "positive" : "negative");
        row.innerHTML = `
            <div class="xai-bar-label">
                <span class="x-name">${item.name}</span>
                <span class="x-val">${formattedVal}</span>
            </div>
            <div class="xai-bar-outer">
                <div class="xai-bar-inner" style="width: ${widthPct}%"></div>
            </div>
        `;
        return row;
    };

    // Populate Positive
    if (positiveDrivers.length > 0) {
        positiveDrivers.forEach(item => {
            posList.appendChild(createXaiRow(item, true));
        });
    } else {
        posList.innerHTML = `<div class="xai-subtitle" style="text-align:center; padding: 1.5rem 0;">No significant positive drivers for this class.</div>`;
    }

    // Populate Negative
    if (negativeDrivers.length > 0) {
        negativeDrivers.forEach(item => {
            negList.appendChild(createXaiRow(item, false));
        });
    } else {
        negList.innerHTML = `<div class="xai-subtitle" style="text-align:center; padding: 1.5rem 0;">No significant protective drivers for this class.</div>`;
    }
}

// 7. Biomarker Reference dictionary tab logic
function renderBiomarkerDictionary() {
    const grid = document.getElementById("dictionary-grid");
    grid.innerHTML = "";

    Object.keys(appState.biomarkers).forEach(key => {
        const b = appState.biomarkers[key];
        
        const card = document.createElement("div");
        card.className = "dict-card";
        card.setAttribute("data-dict-key", key);
        card.setAttribute("data-dict-category-type", b.category);

        card.innerHTML = `
            <div class="dict-card-header">
                <h4>${b.name}</h4>
                <span class="dict-tag">${b.category}</span>
            </div>
            <p class="dict-desc">${b.desc}</p>
            <div class="dict-stats">
                <span>Healthy Range: <span class="d-unit">${b.mean.toFixed(2)} ± ${b.std.toFixed(2)} ${b.unit}</span></span>
                <span>Limits: <span class="d-unit">${b.min} - ${b.max}</span></span>
            </div>
        `;
        grid.appendChild(card);
    });
}

function setupSearchFilter() {
    const searchInput = document.getElementById("biomarker-search");
    const dictFilters = document.querySelectorAll(".dict-filter");
    
    let activeCategory = 'all';

    const applyFilters = () => {
        const query = searchInput.value.toLowerCase().trim();
        const cards = document.querySelectorAll(".dict-card");
        
        cards.forEach(card => {
            const key = card.getAttribute("data-dict-key");
            const b = appState.biomarkers[key];
            
            const matchesSearch = b.name.toLowerCase().includes(query) || b.desc.toLowerCase().includes(query) || key.toLowerCase().includes(query);
            const matchesCategory = (activeCategory === 'all') || (b.category === activeCategory);
            
            if (matchesSearch && matchesCategory) {
                card.classList.remove("hidden");
            } else {
                card.classList.add("hidden");
            }
        });
    };

    searchInput.addEventListener("input", applyFilters);

    dictFilters.forEach(btn => {
        btn.addEventListener("click", () => {
            dictFilters.forEach(b => b.classList.remove("active"));
            btn.classList.add("active");
            
            activeCategory = btn.getAttribute("data-dict-category");
            applyFilters();
        });
    });
}

// 8. SQLite Predictions history records registry
async function loadRecordsHistory() {
    const tbody = document.getElementById("records-tbody");
    
    try {
        const response = await fetch("/api/history");
        if (!response.ok) throw new Error("Failed to load records history.");
        const history = await response.json();
        
        appState.history = history;
        tbody.innerHTML = "";
        
        if (history.length === 0) {
            tbody.innerHTML = `
                <tr>
                    <td colspan="8" class="empty-table-state">
                        <i class="fa-solid fa-folder-open"></i> Database is empty. Submit a diagnostic case to start logging records.
                    </td>
                </tr>
            `;
            return;
        }

        history.forEach(rec => {
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td>${rec.timestamp}</td>
                <td><strong>${rec.patient_name}</strong></td>
                <td>${rec.patient_age}</td>
                <td><span class="table-badge ${rec.predicted_class}">${rec.predicted_class}</span></td>
                <td>${(rec.probabilities.CN * 100).toFixed(1)}%</td>
                <td>${(rec.probabilities.MCI * 100).toFixed(1)}%</td>
                <td>${(rec.probabilities.AD * 100).toFixed(1)}%</td>
                <td>
                    <button class="action-btn view-btn" data-record-id="${rec.id}" title="View Diagnostics & XAI Details">
                        <i class="fa-solid fa-square-poll-vertical"></i>
                    </button>
                    <button class="action-btn delete-btn" data-record-id="${rec.id}" title="Delete Record from SQLite Database">
                        <i class="fa-solid fa-trash-can"></i>
                    </button>
                </td>
            `;
            
            // View Record Details button
            tr.querySelector(".view-btn").addEventListener("click", () => {
                const targetId = parseInt(rec.id);
                const selectedRec = appState.history.find(r => r.id === targetId);
                if (selectedRec) {
                    appState.activeRecord = selectedRec;
                    appState.xaiClassView = selectedRec.predicted_class;
                    
                    // Switch back to Diagnostic Tool tab
                    const diagBtn = document.querySelector('[data-tab="diagnostic-tab"]');
                    if (diagBtn) diagBtn.click();
                    
                    // Populate Form fields with this historic patient record's biomarker values
                    document.getElementById("patient-name").value = selectedRec.patient_name;
                    document.getElementById("patient-age").value = selectedRec.patient_age;
                    
                    Object.keys(selectedRec.biomarkers).forEach(bKey => {
                        const val = selectedRec.biomarkers[bKey];
                        const numEl = document.getElementById(`num-${bKey}`);
                        if (numEl) numEl.value = val;
                    });

                    // Trigger Result details display
                    displayDiagnosticResult();
                }
            });
            
            // Delete Record from SQLite
            tr.querySelector(".delete-btn").addEventListener("click", async () => {
                if (confirm(`Are you sure you want to delete patient record for "${rec.patient_name}" from the database?`)) {
                    try {
                        const delResponse = await fetch(`/api/history/${rec.id}`, { method: "DELETE" });
                        if (!delResponse.ok) throw new Error("Delete request failed.");
                        
                        // Remove from active view if it was active
                        if (appState.activeRecord && appState.activeRecord.id === rec.id) {
                            document.getElementById("result-panel").classList.add("hidden");
                            document.getElementById("result-placeholder").classList.remove("hidden");
                            appState.activeRecord = null;
                        }
                        
                        // Reload database logs
                        loadRecordsHistory();
                    } catch (err) {
                        console.error("Delete record error:", err);
                        alert("Could not delete record: " + err.message);
                    }
                }
            });

            tbody.appendChild(tr);
        });
    } catch (err) {
        console.error("Error loading records history:", err);
        tbody.innerHTML = `
            <tr>
                <td colspan="8" class="empty-table-state" style="color: var(--color-danger);">
                    <i class="fa-solid fa-triangle-exclamation"></i> Error loading database history.
                </td>
            </tr>
        `;
    }
}
