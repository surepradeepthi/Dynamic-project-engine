/**
 * Dynamic Pricing Engine - Frontend Controller
 * Multi-Domain AI Demand Forecasting & Real-Time Price Optimization in Indian Rupees (₹).
 */

// Application State
let currentDomain = "airlines";
let currentTheme = localStorage.getItem("pricing_theme") || "dark";
let domainPresets = {};
let elasticityChartInstance = null;
let revenueChartInstance = null;
let secondaryChartInstance = null;
let timeSeriesChartInstance = null;
let debounceTimer = null;

// Domain field definitions with friendly labels, min, max, step, and units in INR
const DOMAIN_FIELD_SCHEMAS = {
    airlines: [
        { id: "days_to_departure", label: "Days to Departure (Lead Time)", min: 1, max: 60, step: 1, unit: "days" },
        { id: "seats_remaining", label: "Available Seats Remaining", min: 1, max: 180, step: 1, unit: "seats" },
        { id: "cabin_class", label: "Cabin Class", type: "select", options: [{ value: 0, label: "Economy Class" }, { value: 1, label: "Business Class" }] },
        { id: "demand_index", label: "Holiday / Event Surge Index", min: 0.8, max: 2.0, step: 0.05, unit: "x" },
        { id: "competitor_fare", label: "Competitor Airline Fare", min: 2500, max: 22000, step: 250, unit: "₹" },
        { id: "base_cost", label: "Direct Operating Seat Cost", min: 1500, max: 12000, step: 200, unit: "₹" }
    ],
    hotels: [
        { id: "occupancy_rate", label: "Current Occupancy Rate", min: 0.1, max: 0.98, step: 0.02, unit: "ratio", isPercent: true },
        { id: "room_type", label: "Room Category", type: "select", options: [{ value: 0, label: "Standard Room" }, { value: 1, label: "Deluxe Room" }, { value: 2, label: "Executive Suite" }] },
        { id: "city_event", label: "Local City Event / Conference", type: "select", options: [{ value: 0, label: "No Event (Regular Day)" }, { value: 1, label: "Major Event (Concert/Expo)" }] },
        { id: "weekend", label: "Weekend Booking (Fri/Sat)", type: "select", options: [{ value: 0, label: "Weekday" }, { value: 1, label: "Weekend Surge" }] },
        { id: "competitor_rate", label: "Nearby Competitor Room Rate", min: 1500, max: 25000, step: 250, unit: "₹" },
        { id: "base_cost", label: "Room Housekeeping & Unit Cost", min: 800, max: 10000, step: 100, unit: "₹" }
    ],
    retail: [
        { id: "stock_level", label: "Current Inventory Stock on Hand", min: 10, max: 400, step: 5, unit: "units" },
        { id: "shelf_life_days", label: "Shelf Life / Days to Expiry", min: 5, max: 180, step: 5, unit: "days" },
        { id: "product_rating", label: "Customer Product Rating", min: 3.0, max: 5.0, step: 0.1, unit: "★" },
        { id: "seasonality_index", label: "Seasonal Demand Multiplier", min: 0.7, max: 2.0, step: 0.05, unit: "x" },
        { id: "competitor_price", label: "Competitor Market Price", min: 499, max: 150000, step: 250, unit: "₹" },
        { id: "base_cost", label: "Unit Product Cost", min: 250, max: 90000, step: 250, unit: "₹" }
    ],
    travel: [
        { id: "group_size", label: "Tour Group Size (People)", min: 1, max: 8, step: 1, unit: "pax" },
        { id: "season_tier", label: "Seasonality Tier", type: "select", options: [{ value: 0, label: "Off-Peak Season" }, { value: 1, label: "Shoulder Season" }, { value: 2, label: "Peak Holiday Season" }] },
        { id: "advance_booking_days", label: "Advance Booking Notice", min: 5, max: 90, step: 5, unit: "days" },
        { id: "competitor_package_price", label: "Competitor Tour Package Rate", min: 9999, max: 85000, step: 1000, unit: "₹" },
        { id: "base_cost", label: "Direct Tour Supplier Cost", min: 6000, max: 50000, step: 500, unit: "₹" }
    ]
};

// DOM References
const dynamicFieldsContainer = document.getElementById("dynamic-fields-container");
const itemSelect = document.getElementById("item-select");
const customerSegmentSelect = document.getElementById("customer-segment");
const domainBadgeName = document.getElementById("domain-badge-name");
const domainIconTitle = document.getElementById("domain-icon-title");
const btnRecalculate = document.getElementById("btn-recalculate");

// Theme Elements
const btnThemeToggle = document.getElementById("btn-theme-toggle");
const themeIcon = document.getElementById("theme-icon");
const themeText = document.getElementById("theme-text");

// KPI Elements
const kpiOptPrice = document.getElementById("kpi-opt-price");
const kpiStaticComparison = document.getElementById("kpi-static-comparison");
const kpiDemand = document.getElementById("kpi-demand");
const kpiUnit = document.getElementById("kpi-unit");
const kpiRevenue = document.getElementById("kpi-revenue");
const kpiProfit = document.getElementById("kpi-profit");
const revenueLiftBadge = document.getElementById("revenue-lift-badge");
const kpiRevLift = document.getElementById("kpi-rev-lift");
const kpiProfitLift = document.getElementById("kpi-profit-lift");
const factorList = document.getElementById("factor-list");

// Evaluation Elements
const evalR2 = document.getElementById("eval-r2");
const evalRmse = document.getElementById("eval-rmse");
const evalMae = document.getElementById("eval-mae");

// Initialize on DOM Ready
document.addEventListener("DOMContentLoaded", async () => {
    initTheme();
    initTabListeners();
    initSimListeners();
    await loadDomainPresets();
    switchDomain("airlines");
});

// Theme Management
function initTheme() {
    applyTheme(currentTheme);
    btnThemeToggle.addEventListener("click", () => {
        currentTheme = currentTheme === "dark" ? "light" : "dark";
        localStorage.setItem("pricing_theme", currentTheme);
        applyTheme(currentTheme);
        triggerRecalculate();
        loadModelEvaluation(currentDomain);
    });
}

function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    if (theme === "dark") {
        themeIcon.textContent = "☀️";
        themeText.textContent = "Light Mode";
    } else {
        themeIcon.textContent = "🌙";
        themeText.textContent = "Dark Mode";
    }
}

function getThemeColors() {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    return {
        isDark,
        gridColor: isDark ? "#1e293b" : "#f1f5f9",
        textColor: isDark ? "#94a3b8" : "#64748b",
        headingColor: isDark ? "#f1f5f9" : "#0f172a",
        barStatic: isDark ? "#334155" : "#94a3b8"
    };
}

// Domain Tab Listeners
function initTabListeners() {
    const tabs = document.querySelectorAll(".tab-btn");
    tabs.forEach(tab => {
        tab.addEventListener("click", () => {
            tabs.forEach(t => t.classList.remove("active"));
            tab.classList.add("active");
            switchDomain(tab.dataset.domain);
        });
    });

    // Catalog Item Change Listener: Updates sliders to the item's features and recalculates
    itemSelect.addEventListener("change", (e) => {
        const selectedId = e.target.value;
        applyCatalogItemPreset(selectedId);
    });

    customerSegmentSelect.addEventListener("change", triggerRecalculate);
    
    // Explicit Recalculate Button Click Listener with Visual Feedback
    if (btnRecalculate) {
        btnRecalculate.addEventListener("click", async (e) => {
            e.preventDefault();
            btnRecalculate.textContent = "⏳ Optimizing...";
            btnRecalculate.style.opacity = "0.7";
            
            await triggerRecalculate();
            
            setTimeout(() => {
                btnRecalculate.textContent = "✓ Optimization Applied";
                btnRecalculate.style.opacity = "1";
                setTimeout(() => {
                    btnRecalculate.textContent = "⚡ Recalculate Optimal Price";
                }, 1200);
            }, 200);
        });
    }
}

// Load Domain Presets from API
async function loadDomainPresets() {
    try {
        const res = await fetch("/api/domains");
        domainPresets = await res.json();
    } catch (e) {
        console.warn("Using offline fallback presets", e);
    }
}

// Switch Active Domain
function switchDomain(domain) {
    currentDomain = domain;
    
    const icons = { airlines: "✈️", hotels: "🏨", retail: "🛍️", travel: "🏖️" };
    const titles = { airlines: "Airline Flights", hotels: "Hotel Rooms", retail: "Retail Products", travel: "Travel Packages" };
    
    domainIconTitle.textContent = icons[domain] || "📊";
    domainBadgeName.textContent = titles[domain] || domain;
    
    populateItemSelector(domain);
    
    // Select first item by default
    const firstItem = domainPresets[domain]?.items?.[0];
    renderFieldsForDomain(domain, firstItem?.features || {});
    
    triggerRecalculate();
    loadModelEvaluation(domain);
    triggerTimeSimulation(); // Auto-load initial simulation trajectory
}

function populateItemSelector(domain) {
    itemSelect.innerHTML = "";
    const items = domainPresets[domain]?.items || [];
    items.forEach((item, idx) => {
        const opt = document.createElement("option");
        opt.value = item.id;
        opt.textContent = item.name;
        if (idx === 0) opt.selected = true;
        itemSelect.appendChild(opt);
    });
}

function applyCatalogItemPreset(itemId) {
    const items = domainPresets[currentDomain]?.items || [];
    const item = items.find(i => i.id === itemId) || items[0];
    if (item && item.features) {
        renderFieldsForDomain(currentDomain, item.features);
        triggerRecalculate();
    }
}

// Render dynamic sliders
function renderFieldsForDomain(domain, itemFeatures = {}) {
    dynamicFieldsContainer.innerHTML = "";
    const schema = DOMAIN_FIELD_SCHEMAS[domain] || [];

    schema.forEach(field => {
        const formGroup = document.createElement("div");
        formGroup.className = "form-group";

        const val = itemFeatures[field.id] !== undefined ? itemFeatures[field.id] : (field.min || 0);

        if (field.type === "select") {
            formGroup.innerHTML = `
                <label for="field-${field.id}">${field.label}</label>
                <select id="field-${field.id}" name="${field.id}" class="form-select">
                    ${field.options.map(opt => `<option value="${opt.value}" ${opt.value == val ? "selected" : ""}>${opt.label}</option>`).join("")}
                </select>
            `;
            const selectEl = formGroup.querySelector("select");
            selectEl.addEventListener("change", triggerRecalculate);
        } else {
            const displayVal = field.isPercent 
                ? `${Math.round(val * 100)}%` 
                : (field.unit === "₹" ? `₹${Math.round(val).toLocaleString('en-IN')}` : `${val} ${field.unit}`);
            
            formGroup.innerHTML = `
                <div class="form-group-header">
                    <label for="field-${field.id}">${field.label}</label>
                    <span class="field-value-display" id="val-display-${field.id}">${displayVal}</span>
                </div>
                <input type="range" id="field-${field.id}" name="${field.id}" 
                       min="${field.min}" max="${field.max}" step="${field.step}" value="${val}">
            `;

            const inputEl = formGroup.querySelector("input");
            const displayEl = formGroup.querySelector(`#val-display-${field.id}`);

            inputEl.addEventListener("input", (e) => {
                const currentVal = parseFloat(e.target.value);
                displayEl.textContent = field.isPercent 
                    ? `${Math.round(currentVal * 100)}%` 
                    : (field.unit === "₹" ? `₹${Math.round(currentVal).toLocaleString('en-IN')}` : `${currentVal} ${field.unit}`);
                triggerRecalculateDebounced();
            });
        }

        dynamicFieldsContainer.appendChild(formGroup);
    });
}

function getFormValues() {
    const values = {};
    const schema = DOMAIN_FIELD_SCHEMAS[currentDomain] || [];
    schema.forEach(f => {
        const el = document.getElementById(`field-${f.id}`);
        if (el) {
            values[f.id] = parseFloat(el.value);
        }
    });
    return values;
}

function triggerRecalculateDebounced() {
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(triggerRecalculate, 100);
}

// Perform Optimization API Call
async function triggerRecalculate() {
    const features = getFormValues();
    const customerSegment = customerSegmentSelect.value;
    const selectedItemName = itemSelect.options[itemSelect.selectedIndex]?.text || "Default Item";

    try {
        const res = await fetch("/api/optimize", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                domain: currentDomain,
                item_id: selectedItemName,
                features: features,
                customer_segment: customerSegment
            })
        });

        const data = await res.json();
        updateResultsUI(data);
    } catch (err) {
        console.error("Optimization failed", err);
    }
}

// Update Result Cards & Charts
function updateResultsUI(data) {
    // KPI Updates
    kpiOptPrice.textContent = Math.round(data.recommended_price).toLocaleString('en-IN');
    kpiStaticComparison.textContent = `vs Static Baseline: ₹${Math.round(data.static_baseline.price).toLocaleString('en-IN')}`;
    kpiDemand.textContent = Math.round(data.expected_demand);
    kpiUnit.textContent = data.unit;
    kpiRevenue.textContent = Math.round(data.expected_revenue).toLocaleString('en-IN');
    kpiProfit.textContent = Math.round(data.expected_profit).toLocaleString('en-IN');

    // Badges
    const revLift = data.revenue_lift_percent;
    const profitLift = data.profit_lift_percent;
    revenueLiftBadge.textContent = `+${revLift}% Revenue Lift`;
    kpiRevLift.textContent = `+${revLift}% vs Static Baseline`;
    kpiProfitLift.textContent = `+${profitLift}% margin boost`;

    // Factor Attribution Cards Grid (Directly below KPIs)
    factorList.innerHTML = "";
    (data.factor_breakdown || []).slice(0, 4).forEach(f => {
        const card = document.createElement("div");
        card.className = "factor-card";
        card.innerHTML = `
            <div class="factor-card-header">
                <span class="factor-name">${f.factor}</span>
                <span class="factor-impact">${f.impact}</span>
            </div>
            <div class="factor-detail">${f.detail}</div>
        `;
        factorList.appendChild(card);
    });

    renderElasticityChart(data.elasticity_curve);
    renderRevenueImpactChart(data.static_baseline, data);
}

// Load Model Evaluation Metrics & Demand Drivers
async function loadModelEvaluation(domain) {
    try {
        const res = await fetch(`/api/evaluation/${domain}`);
        const data = await res.json();
        const metrics = data.metrics;

        evalR2.textContent = metrics.r2_score.toFixed(3);
        evalRmse.textContent = metrics.rmse.toFixed(2);
        evalMae.textContent = metrics.mae.toFixed(2);

        renderFeatureImportanceChart(metrics.feature_importances);
    } catch (e) {
        console.error("Evaluation load failed", e);
    }
}

// Chart 1: Price Elasticity & Profit Maximization Curve (Dual-Axis)
function renderElasticityChart(curveData) {
    const ctx = document.getElementById("elasticityChart").getContext("2d");
    const colors = getThemeColors();
    
    const labels = (curveData || []).map(d => `₹${Math.round(d.price).toLocaleString('en-IN')}`);
    const demandValues = (curveData || []).map(d => d.demand);
    const profitValues = (curveData || []).map(d => d.profit);

    if (elasticityChartInstance) {
        elasticityChartInstance.destroy();
    }

    elasticityChartInstance = new Chart(ctx, {
        type: "line",
        data: {
            labels: labels,
            datasets: [
                {
                    label: "Expected Demand (Volume)",
                    data: demandValues,
                    borderColor: "#38bdf8",
                    backgroundColor: "rgba(56, 189, 248, 0.12)",
                    fill: true,
                    tension: 0.3,
                    yAxisID: "yDemand"
                },
                {
                    label: "Expected Profit (₹)",
                    data: profitValues,
                    borderColor: "#10b981",
                    borderWidth: 2.5,
                    borderDash: [4, 4],
                    fill: false,
                    tension: 0.3,
                    yAxisID: "yProfit"
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            plugins: {
                legend: { labels: { color: colors.textColor, font: { size: 9 } } }
            },
            scales: {
                x: {
                    grid: { color: colors.gridColor },
                    ticks: { color: colors.textColor, maxTicksLimit: 5, font: { size: 8 } }
                },
                yDemand: {
                    type: "linear",
                    position: "left",
                    grid: { color: colors.gridColor },
                    ticks: { color: "#38bdf8", font: { size: 8 } },
                    title: { display: true, text: "Demand", color: "#38bdf8", font: { size: 9 } }
                },
                yProfit: {
                    type: "linear",
                    position: "right",
                    grid: { drawOnChartArea: false },
                    ticks: { 
                        color: "#10b981",
                        font: { size: 8 },
                        callback: v => '₹' + Number(v).toLocaleString('en-IN')
                    },
                    title: { display: true, text: "Profit (₹)", color: "#10b981", font: { size: 9 } }
                }
            }
        }
    });
}

// Chart 2: Revenue Impact A/B Comparison Bar Chart
function renderRevenueImpactChart(staticBase, dynamicOpt) {
    const ctx = document.getElementById("revenueImpactChart").getContext("2d");
    const colors = getThemeColors();

    if (revenueChartInstance) {
        revenueChartInstance.destroy();
    }

    revenueChartInstance = new Chart(ctx, {
        type: "bar",
        data: {
            labels: ["Expected Revenue (₹)", "Net Profit (₹)"],
            datasets: [
                {
                    label: "Static Fixed Pricing",
                    data: [staticBase.revenue, staticBase.profit],
                    backgroundColor: colors.barStatic,
                    borderRadius: 4
                },
                {
                    label: "AI Dynamic Pricing",
                    data: [dynamicOpt.expected_revenue, dynamicOpt.expected_profit],
                    backgroundColor: "#10b981",
                    borderRadius: 4
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: colors.textColor, font: { size: 9 } } }
            },
            scales: {
                x: { grid: { color: colors.gridColor }, ticks: { color: colors.textColor, font: { size: 8 } } },
                y: { 
                    grid: { color: colors.gridColor }, 
                    ticks: { 
                        color: colors.textColor,
                        font: { size: 8 },
                        callback: function(value) { return '₹' + Number(value).toLocaleString('en-IN'); }
                    } 
                }
            }
        }
    });
}

// Chart 3: Key Demand Drivers (ML Feature Weights, Excluding Price)
function renderFeatureImportanceChart(importances) {
    const ctx = document.getElementById("secondaryChart").getContext("2d");
    const colors = getThemeColors();

    // Filter out 'price'
    const filtered = (importances || []).filter(i => !i.feature.toLowerCase().includes("price"));
    const labels = filtered.map(i => i.feature.replace(/_/g, " ").toUpperCase());
    const values = filtered.map(i => i.importance);

    if (secondaryChartInstance) {
        secondaryChartInstance.destroy();
    }

    secondaryChartInstance = new Chart(ctx, {
        type: "bar",
        data: {
            labels: labels,
            datasets: [{
                label: "Driver Weight (%)",
                data: values,
                backgroundColor: "#6366f1",
                borderRadius: 4
            }]
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: {
                    grid: { color: colors.gridColor },
                    ticks: { color: colors.textColor, font: { size: 8 } },
                    title: { display: true, text: "Weight %", color: colors.textColor, font: { size: 9 } }
                },
                y: {
                    grid: { display: false },
                    ticks: { color: colors.textColor, font: { size: 8 } }
                }
            }
        }
    });
}

// Chart 4: Dynamic Time Series Price Trajectory
function initSimListeners() {
    const btnRun = document.getElementById("btn-run-simulation");
    if (btnRun) {
        btnRun.addEventListener("click", () => {
            btnRun.textContent = "⏳ Running...";
            triggerTimeSimulation().then(() => {
                setTimeout(() => {
                    btnRun.textContent = "▶ Run Simulation";
                }, 300);
            });
        });
    }
}

async function triggerTimeSimulation() {
    const features = getFormValues();

    try {
        const res = await fetch("/api/simulate-time", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                domain: currentDomain,
                initial_features: features,
                total_steps: 8
            })
        });

        const data = await res.json();
        renderTimeSeriesChart(data.timeline);
    } catch (e) {
        console.error("Simulation error", e);
    }
}

function renderTimeSeriesChart(timeline) {
    const ctx = document.getElementById("timeSeriesChart").getContext("2d");
    const colors = getThemeColors();

    const labels = (timeline || []).map(t => t.label);
    const recommendedPrices = (timeline || []).map(t => t.recommended_price);
    const competitorPrices = (timeline || []).map(t => t.competitor_price);

    if (timeSeriesChartInstance) {
        timeSeriesChartInstance.destroy();
    }

    timeSeriesChartInstance = new Chart(ctx, {
        type: "line",
        data: {
            labels: labels,
            datasets: [
                {
                    label: "AI Dynamic Price (₹)",
                    data: recommendedPrices,
                    borderColor: "#38bdf8",
                    backgroundColor: "rgba(56, 189, 248, 0.15)",
                    borderWidth: 2.5,
                    tension: 0.3,
                    fill: true
                },
                {
                    label: "Competitor Benchmark (₹)",
                    data: competitorPrices,
                    borderColor: colors.textColor,
                    borderWidth: 1.8,
                    borderDash: [4, 4],
                    tension: 0.2,
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            plugins: {
                legend: { labels: { color: colors.textColor, font: { size: 9 } } }
            },
            scales: {
                x: { grid: { color: colors.gridColor }, ticks: { color: colors.textColor, font: { size: 8 } } },
                y: { 
                    grid: { color: colors.gridColor }, 
                    ticks: { 
                        color: colors.textColor,
                        font: { size: 8 },
                        callback: function(value) { return '₹' + Number(value).toLocaleString('en-IN'); }
                    }
                }
            }
        }
    });
}
