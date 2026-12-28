(() => {
    'use strict';

    const state = {
        user: null,
        meta: null,
        currentView: 'predict',
        importanceMode: 'grouped',
        importanceMetric: 'gain',
        lastImportanceData: null,
        charts: {},
        searchTimer: null,
    };

    const VIEW_META = {
        predict: {
            title: 'Predict Attrition Risk',
            subtitle: 'Assess an employee profile with real-time TreeSHAP explanations',
        },
        dashboard: {
            title: 'Employee Risk Dashboard',
            subtitle: 'Monitor cohort risk distribution, batch score CSVs, and track outcomes',
        },
        explainability: {
            title: 'Model Explainability',
            subtitle: 'Interactive global feature importance and responsible AI methodology',
        },
        monitoring: {
            title: 'Automated Model Monitoring',
            subtitle: 'Track prediction volume, feature drift, latency, and real-world accuracy',
        },
        admin: {
            title: 'Admin & Access Control',
            subtitle: 'Manage user roles, demo cohort data, and security audit logs',
        },
    };

    const PRESETS = {
        high: {
            employee_ref: 'EMP-HIGH',
            employee_name: 'Sample High-Risk Profile',
            Department: 'Sales',
            JobRole: 'Sales Representative',
            EducationField: 'Marketing',
            MonthlyIncome: 2550,
            JobLevel: 1,
            StockOptionLevel: 0,
            OverTime: 'Yes',
            WorkLifeBalance: 1,
            NumCompaniesWorked: 5,
            TotalWorkingYears: 2,
            YearsInCurrentRole: 1,
            YearsWithCurrManager: 0,
            Age: 26,
            BusinessTravel: 'Travel_Frequently',
            DistanceFromHome: 22,
            JobSatisfaction: 1,
            EnvironmentSatisfaction: 1,
            MaritalStatus: 'Single',
            PercentSalaryHike: 11,
            YearsAtCompany: 1,
            YearsSinceLastPromotion: 1,
        },
        medium: {
            employee_ref: 'EMP-MID',
            employee_name: 'Sample Mid-Career Profile',
            Department: 'Research & Development',
            JobRole: 'Laboratory Technician',
            EducationField: 'Technical Degree',
            MonthlyIncome: 4600,
            JobLevel: 2,
            StockOptionLevel: 0,
            OverTime: 'Yes',
            WorkLifeBalance: 2,
            NumCompaniesWorked: 3,
            TotalWorkingYears: 6,
            YearsInCurrentRole: 3,
            YearsWithCurrManager: 2,
            Age: 32,
            BusinessTravel: 'Travel_Rarely',
            DistanceFromHome: 11,
            JobSatisfaction: 2,
            EnvironmentSatisfaction: 3,
            MaritalStatus: 'Married',
            PercentSalaryHike: 13,
            YearsAtCompany: 4,
            YearsSinceLastPromotion: 3,
        },
        low: {
            employee_ref: 'EMP-LOW',
            employee_name: 'Sample Low-Risk Profile',
            Department: 'Research & Development',
            JobRole: 'Research Director',
            EducationField: 'Life Sciences',
            MonthlyIncome: 15200,
            JobLevel: 4,
            StockOptionLevel: 2,
            OverTime: 'No',
            WorkLifeBalance: 4,
            NumCompaniesWorked: 1,
            TotalWorkingYears: 18,
            YearsInCurrentRole: 6,
            YearsWithCurrManager: 7,
            Age: 44,
            BusinessTravel: 'Non-Travel',
            DistanceFromHome: 4,
            JobSatisfaction: 4,
            EnvironmentSatisfaction: 4,
            MaritalStatus: 'Married',
            PercentSalaryHike: 18,
            YearsAtCompany: 12,
            YearsSinceLastPromotion: 1,
        },
    };

    const $ = (id) => document.getElementById(id);

    function escapeHtml(value) {
        return String(value ?? '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function roleLabel(role) {
        if (role === 'hr_manager') return 'HR Manager';
        if (role === 'admin') return 'Admin';
        return 'Employee';
    }

    function pct(val) {
        return `${(Number(val || 0) * 100).toFixed(1)}%`;
    }

    function money(val) {
        return `$${Number(val || 0).toLocaleString('en-US', { maximumFractionDigits: 0 })}`;
    }

    function shortDate(iso) {
        if (!iso) return '—';
        try {
            return new Date(iso).toLocaleString(undefined, {
                month: 'short',
                day: 'numeric',
                hour: '2-digit',
                minute: '2-digit',
            });
        } catch {
            return String(iso).slice(0, 16);
        }
    }

    function toast(message, type = 'info') {
        const container = $('toastContainer');
        const el = document.createElement('div');
        el.className = `toast ${type}`;
        el.textContent = message;
        container.appendChild(el);
        setTimeout(() => {
            el.style.opacity = '0';
            setTimeout(() => el.remove(), 220);
        }, 3200);
    }

    async function api(url, options = {}) {
        const opts = { credentials: 'same-origin', ...options };
        const res = await fetch(url, opts);
        if (res.headers.get('content-type')?.includes('application/json')) {
            const data = await res.json();
            if (!res.ok) {
                if (res.status === 401 && url !== '/api/auth/login') {
                    showAuthScreen();
                }
                throw new Error(data.error || `Request failed (${res.status})`);
            }
            return data;
        }
        if (!res.ok) {
            throw new Error(`Request failed (${res.status})`);
        }
        return res;
    }

    function destroyChart(key) {
        if (state.charts[key]) {
            state.charts[key].destroy();
            delete state.charts[key];
        }
    }

    function canUseCharts() {
        return typeof window.Chart !== 'undefined';
    }

    // ---------- Auth & Shell ----------

    function showAuthScreen() {
        state.user = null;
        $('authScreen').classList.remove('hidden');
        $('appShell').classList.add('hidden');
    }

    function showAppShell(user) {
        state.user = user;
        $('authScreen').classList.add('hidden');
        $('appShell').classList.remove('hidden');

        $('userAvatar').textContent = (user.full_name || 'U').charAt(0).toUpperCase();
        $('userName').textContent = user.full_name;
        $('userEmail').textContent = user.email;
        const badge = $('userRoleBadge');
        badge.textContent = roleLabel(user.role);
        badge.className = `role-badge role-${user.role}`;

        // Toggle RBAC navigation links
        document.querySelectorAll('.nav-item[data-roles]').forEach((btn) => {
            const allowed = btn.dataset.roles.split(',');
            btn.classList.toggle('hidden', !allowed.includes(user.role));
        });

        const defaultView = user.role === 'hr_manager' || user.role === 'admin' ? 'dashboard' : 'predict';
        switchView(defaultView);
        loadMyHistory();
    }

    function switchView(viewName) {
        const targetBtn = document.querySelector(`.nav-item[data-view="${viewName}"]`);
        if (!targetBtn || targetBtn.classList.contains('hidden')) {
            viewName = 'predict';
        }
        state.currentView = viewName;

        document.querySelectorAll('.nav-item').forEach((btn) => {
            btn.classList.toggle('active', btn.dataset.view === viewName);
        });
        document.querySelectorAll('.view').forEach((sec) => {
            sec.classList.toggle('hidden', sec.id !== `view-${viewName}`);
        });

        const meta = VIEW_META[viewName] || VIEW_META.predict;
        $('viewTitle').textContent = meta.title;
        $('viewSubtitle').textContent = meta.subtitle;

        closeSidebar();

        if (viewName === 'dashboard') loadDashboard();
        if (viewName === 'explainability') loadGlobalImportance();
        if (viewName === 'monitoring') loadMonitoring();
        if (viewName === 'admin') loadAdminPanel();
        if (viewName === 'predict') loadMyHistory();
    }

    function closeSidebar() {
        $('sidebar').classList.remove('open');
        $('sidebarBackdrop').classList.add('hidden');
    }

    // ---------- Predict View ----------

    function applyPreset(presetKey) {
        const preset = PRESETS[presetKey];
        if (!preset) return;
        const form = $('predictForm');
        Object.entries(preset).forEach(([k, v]) => {
            const el = form.elements[k];
            if (el) el.value = v;
        });
        toast(`Loaded ${presetKey} risk sample profile`, 'info');
    }

    function renderShapChart(canvasId, chartKey, contributions) {
        if (!canUseCharts()) return;
        const canvas = $(canvasId);
        if (!canvas) return;
        destroyChart(chartKey);

        const items = (contributions || []).slice(0, 8);
        const labels = items.map((f) => `${f.label} (${f.value})`);
        const values = items.map((f) => f.shap_value);
        const colors = values.map((v) => (v >= 0 ? 'rgba(225, 29, 72, 0.82)' : 'rgba(5, 150, 105, 0.82)'));

        state.charts[chartKey] = new Chart(canvas, {
            type: 'bar',
            data: {
                labels,
                datasets: [
                    {
                        label: 'SHAP Log-Odds Impact',
                        data: values,
                        backgroundColor: colors,
                        borderRadius: 5,
                        borderSkipped: false,
                    },
                ],
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            label: (ctx) => {
                                const v = Number(ctx.raw);
                                return `${v >= 0 ? '+' : ''}${v.toFixed(3)} log-odds (${v >= 0 ? 'raises risk' : 'lowers risk'})`;
                            },
                        },
                    },
                },
                scales: {
                    x: {
                        grid: { color: '#e2e8f0' },
                        ticks: { color: '#64748b', font: { size: 11 } },
                    },
                    y: {
                        grid: { display: false },
                        ticks: { color: '#334155', font: { size: 11 } },
                    },
                },
            },
        });
    }

    function renderFactorPills(container, items, direction) {
        if (!items || items.length === 0) {
            container.innerHTML = `<div class="factor-pill"><span>None dominant</span></div>`;
            return;
        }
        container.innerHTML = items
            .map(
                (f) => `
                <div class="factor-pill ${direction}">
                    <span>${escapeHtml(f.label)}: <em>${escapeHtml(f.value)}</em></span>
                    <strong>${f.shap_value > 0 ? '+' : ''}${Number(f.shap_value).toFixed(2)}</strong>
                </div>`
            )
            .join('');
    }

    function renderRecommendations(container, recs) {
        if (!recs || recs.length === 0) {
            container.innerHTML = `<p class="card-desc">No urgent interventions flagged.</p>`;
            return;
        }
        container.innerHTML = recs
            .map(
                (r) => `
                <div class="rec-item priority-${escapeHtml(r.priority || 'medium')}">
                    <div class="rec-item-top">
                        <span>${escapeHtml(r.title)}</span>
                        <span class="chip chip-neutral">${escapeHtml((r.priority || 'medium').toUpperCase())}</span>
                    </div>
                    <p>${escapeHtml(r.action)}</p>
                </div>`
            )
            .join('');
    }

    function renderPredictionResult(result) {
        $('resultEmpty').classList.add('hidden');
        $('resultContent').classList.remove('hidden');

        const exp = result.explanation || {};
        const tier = result.risk_tier || 'Low';
        const tierKey = tier.toLowerCase();
        const threshold = Number(result.threshold ?? 0.41);

        $('resultMeta').textContent = `${result.employee_ref || 'Assessment'} · ${result.latency_ms ?? 0} ms`;
        $('resultLabel').textContent = result.label;

        const badge = $('resultTierBadge');
        badge.textContent = `${tier} Risk`;
        badge.className = `tier-badge tier-${tierKey}`;

        $('resultProb').textContent = pct(result.probability);
        $('resultThresholdNote').textContent = `Threshold: ${pct(threshold)}`;

        const fill = $('gaugeFill');
        fill.style.width = `${Math.min(Math.max(result.probability * 100, 2), 100)}%`;
        fill.className = `gauge-fill ${tierKey}`;
        $('gaugeThreshold').style.left = `${Math.min(Math.max(threshold * 100, 5), 95)}%`;

        $('resultEngine').textContent = exp.engine || 'TreeSHAP';
        $('resultSummary').textContent = exp.summary || '';

        renderShapChart('localShapChart', 'localShap', exp.contributions || []);
        renderFactorPills($('riskFactorsList'), exp.top_risk_factors || [], 'up');
        renderFactorPills($('protectiveFactorsList'), exp.protective_factors || [], 'down');
        renderRecommendations($('recommendationsList'), exp.recommendations || []);
    }

    async function handlePredictSubmit(e) {
        e.preventDefault();
        const btn = $('predictBtn');
        const form = e.currentTarget;
        const fd = new FormData(form);
        const payload = {};

        fd.forEach((value, key) => {
            const trimmed = String(value).trim();
            if (trimmed === '') return;
            payload[key] =
                key === 'employee_ref' || key === 'employee_name' || isNaN(trimmed)
                    ? trimmed
                    : Number(trimmed);
        });

        btn.disabled = true;
        btn.textContent = 'Analyzing...';

        try {
            const result = await api('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });
            renderPredictionResult(result);
            toast(`Assessment saved (${result.risk_tier} risk)`, 'success');
            loadMyHistory();
        } catch (err) {
            toast(err.message, 'error');
        } finally {
            btn.disabled = false;
            btn.textContent = 'Analyze Attrition Risk';
        }
    }

    async function loadMyHistory() {
        try {
            const data = await api('/api/my-predictions');
            const body = $('myHistoryBody');
            const items = data.predictions || [];
            if (!items.length) {
                body.innerHTML = `<tr><td colspan="7" class="table-empty">No assessments recorded yet.</td></tr>`;
                return;
            }
            body.innerHTML = items
                .map(
                    (p) => `
                    <tr>
                        <td><strong>${escapeHtml(p.employee_ref)}</strong><br><small style="color:#64748b">${escapeHtml(shortDate(p.created_at))}</small></td>
                        <td>${escapeHtml(p.job_role)}</td>
                        <td>${escapeHtml(p.department)}</td>
                        <td><strong>${pct(p.probability)}</strong></td>
                        <td><span class="tier-badge tier-${p.risk_tier.toLowerCase()}">${escapeHtml(p.risk_tier)}</span></td>
                        <td>${escapeHtml(p.top_driver || '—')}</td>
                        <td><button type="button" class="btn btn-ghost btn-sm" data-inspect-id="${p.id}">Inspect</button></td>
                    </tr>`
                )
                .join('');
            body.querySelectorAll('[data-inspect-id]').forEach((btn) => {
                btn.addEventListener('click', () => openDetailModal(Number(btn.dataset.inspectId)));
            });
        } catch {
            // Silent fail if unauthenticated
        }
    }

    // ---------- Risk Dashboard ----------

    async function loadDashboard() {
        const includeSamples = $('dashIncludeSamples').checked;
        try {
            const summary = await api(`/api/dashboard/summary?include_samples=${includeSamples}`);
            $('kpiTotal').textContent = summary.total_assessed;
            $('kpiTotalSub').textContent = `${summary.live_count} live · ${summary.sample_count} demo`;
            $('kpiHighRisk').textContent = summary.high_risk_count;
            $('kpiHighRiskSub').textContent = `${summary.medium_risk_count} medium · ${summary.low_risk_count} low`;
            $('kpiAvgRisk').textContent = pct(summary.avg_risk);
            $('kpiLeaveCount').textContent = `${summary.likely_to_leave_count} flagged likely to leave`;
            $('kpiOvertimeRate').textContent = pct(summary.overtime_high_risk_rate);

            renderDashboardCharts(summary);
            await loadDashboardTable();
        } catch (err) {
            toast(err.message, 'error');
        }
    }

    function renderDashboardCharts(summary) {
        if (!canUseCharts()) return;

        // 1. Risk Tier Doughnut
        destroyChart('tierDist');
        const dist = summary.risk_distribution || { High: 0, Medium: 0, Low: 0 };
        state.charts.tierDist = new Chart($('tierDistChart'), {
            type: 'doughnut',
            data: {
                labels: ['High Risk', 'Medium Risk', 'Low Risk'],
                datasets: [
                    {
                        data: [dist.High, dist.Medium, dist.Low],
                        backgroundColor: ['#e11d48', '#f59e0b', '#10b981'],
                        borderWidth: 2,
                        borderColor: '#ffffff',
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: '64%',
                plugins: {
                    legend: { position: 'bottom', labels: { usePointStyle: true, padding: 14 } },
                },
            },
        });

        // 2. Department Avg Risk
        destroyChart('deptRisk');
        const depts = summary.by_department || [];
        state.charts.deptRisk = new Chart($('deptRiskChart'), {
            type: 'bar',
            data: {
                labels: depts.map((d) => d.department),
                datasets: [
                    {
                        label: 'Avg. Attrition Risk (%)',
                        data: depts.map((d) => Number((d.avg_risk * 100).toFixed(1))),
                        backgroundColor: '#4f46e5',
                        borderRadius: 6,
                        maxBarThickness: 48,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    y: { beginAtZero: true, max: 100, grid: { color: '#e2e8f0' }, ticks: { callback: (v) => `${v}%` } },
                    x: { grid: { display: false } },
                },
            },
        });

        // 3. Top Attrition Drivers
        destroyChart('topDrivers');
        const drivers = summary.top_drivers || [];
        state.charts.topDrivers = new Chart($('topDriversChart'), {
            type: 'bar',
            data: {
                labels: drivers.map((d) => d.driver),
                datasets: [
                    {
                        label: 'Employees Affected',
                        data: drivers.map((d) => d.count),
                        backgroundColor: '#0ea5e9',
                        borderRadius: 6,
                        maxBarThickness: 28,
                    },
                ],
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { beginAtZero: true, ticks: { precision: 0 }, grid: { color: '#e2e8f0' } },
                    y: { grid: { display: false } },
                },
            },
        });
    }

    async function loadDashboardTable() {
        const params = new URLSearchParams({
            include_samples: String($('dashIncludeSamples').checked),
            department: $('dashDeptFilter').value,
            risk_tier: $('dashTierFilter').value,
            search: $('dashSearch').value.trim(),
        });

        try {
            const data = await api(`/api/predictions?${params.toString()}`);
            const body = $('dashboardTableBody');
            const items = data.predictions || [];

            if (!items.length) {
                body.innerHTML = `<tr><td colspan="10" class="table-empty">No matching employee records found.</td></tr>`;
                return;
            }

            body.innerHTML = items
                .map((p) => {
                    const outcomeChip = p.actual_outcome
                        ? `<span class="tier-badge ${p.actual_outcome === 'Left' ? 'tier-high' : 'tier-low'}">${escapeHtml(p.actual_outcome)}</span>`
                        : `<span class="chip chip-neutral">Pending</span>`;
                    const demoChip = p.is_sample ? `<span class="chip chip-demo">DEMO</span>` : '';
                    return `
                    <tr class="clickable" data-row-id="${p.id}">
                        <td>
                            <div class="emp-cell">
                                <strong>${escapeHtml(p.employee_name)}${demoChip}</strong>
                                <small>${escapeHtml(p.employee_ref)}</small>
                            </div>
                        </td>
                        <td>${escapeHtml(p.department)}</td>
                        <td>${escapeHtml(p.job_role)}</td>
                        <td>${p.overtime === 'Yes' ? '<span class="text-danger"><strong>Yes</strong></span>' : 'No'}</td>
                        <td>${money(p.monthly_income)}</td>
                        <td><strong>${pct(p.probability)}</strong></td>
                        <td><span class="tier-badge tier-${p.risk_tier.toLowerCase()}">${escapeHtml(p.risk_tier)}</span></td>
                        <td>${escapeHtml(p.top_driver || '—')}</td>
                        <td>${outcomeChip}</td>
                        <td>
                            <button type="button" class="btn btn-ghost btn-sm" data-delete-id="${p.id}" title="Delete record">Remove</button>
                        </td>
                    </tr>`;
                })
                .join('');

            body.querySelectorAll('tr[data-row-id]').forEach((row) => {
                row.addEventListener('click', (e) => {
                    if (e.target.closest('[data-delete-id]')) return;
                    openDetailModal(Number(row.dataset.rowId));
                });
            });

            body.querySelectorAll('[data-delete-id]').forEach((btn) => {
                btn.addEventListener('click', async (e) => {
                    e.stopPropagation();
                    const id = Number(btn.dataset.deleteId);
                    if (!confirm('Remove this employee risk record?')) return;
                    try {
                        await api(`/api/predictions/${id}`, { method: 'DELETE' });
                        toast('Record removed', 'success');
                        loadDashboard();
                    } catch (err) {
                        toast(err.message, 'error');
                    }
                });
            });
        } catch (err) {
            toast(err.message, 'error');
        }
    }

    // ---------- Detail Modal ----------

    async function openDetailModal(predId) {
        try {
            const p = await api(`/api/predictions/${predId}`);
            const exp = p.explanation || {};
            const isHr = state.user && (state.user.role === 'hr_manager' || state.user.role === 'admin');

            $('detailSub').textContent = `${p.employee_ref} · ${p.department} · ${shortDate(p.created_at)}`;
            $('detailTitle').textContent = p.employee_name;

            const outcomeControls = isHr
                ? `
                <div class="info-block" style="margin-top: 14px;">
                    <strong>Record Actual Retention Outcome (Monitoring Feedback Loop)</strong>
                    <p>Current status: <strong>${escapeHtml(p.actual_outcome || 'Not yet recorded')}</strong></p>
                    <div class="modal-actions" style="justify-content:flex-start; margin-top:10px;">
                        <button type="button" class="btn btn-danger-soft btn-sm" id="markLeftBtn">Mark Actual: Left</button>
                        <button type="button" class="btn btn-soft btn-sm" id="markStayedBtn">Mark Actual: Stayed</button>
                    </div>
                </div>`
                : '';

            $('detailBody').innerHTML = `
                <div class="result-top" style="margin-bottom:14px;">
                    <div>
                        <div class="result-meta">${escapeHtml(p.job_role)} &bull; ${money(p.monthly_income)}/mo &bull; Overtime: ${escapeHtml(p.overtime)}</div>
                        <h3 class="result-label">${escapeHtml(p.label)} (${pct(p.probability)})</h3>
                    </div>
                    <span class="tier-badge tier-${p.risk_tier.toLowerCase()}">${escapeHtml(p.risk_tier)} Risk</span>
                </div>
                <div class="summary-box">
                    <div class="summary-box-title">
                        <span>Personalized SHAP Explanation</span>
                        <span class="chip chip-neutral">${escapeHtml(exp.engine || 'TreeSHAP')}</span>
                    </div>
                    <p>${escapeHtml(exp.summary || '')}</p>
                </div>
                <div class="chart-block">
                    <h4>Feature Impact Breakdown</h4>
                    <div class="chart-container chart-sm"><canvas id="detailShapChart"></canvas></div>
                </div>
                <div class="recommendations-block">
                    <h4 class="mini-heading">Retention Action Plan</h4>
                    <div id="detailRecs" class="rec-list"></div>
                </div>
                ${outcomeControls}
            `;

            renderRecommendations($('detailRecs'), exp.recommendations || []);
            $('detailModal').classList.remove('hidden');
            setTimeout(() => renderShapChart('detailShapChart', 'detailShap', exp.contributions || []), 30);

            if (isHr) {
                const recordOutcome = async (outcome) => {
                    try {
                        await api(`/api/predictions/${predId}/outcome`, {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ outcome }),
                        });
                        toast(`Actual outcome saved as "${outcome}"`, 'success');
                        openDetailModal(predId);
                        if (state.currentView === 'dashboard') loadDashboardTable();
                    } catch (err) {
                        toast(err.message, 'error');
                    }
                };
                $('markLeftBtn').addEventListener('click', () => recordOutcome('Left'));
                $('markStayedBtn').addEventListener('click', () => recordOutcome('Stayed'));
            }
        } catch (err) {
            toast(err.message, 'error');
        }
    }

    // ---------- Explainability View ----------

    async function loadGlobalImportance() {
        try {
            const data = await api(`/api/explain/global?metric=${state.importanceMetric}`);
            state.lastImportanceData = data;
            $('impEngineChip').textContent = data.engine || 'TreeSHAP';
            renderGlobalImportance();
        } catch (err) {
            toast(err.message, 'error');
        }
    }

    function renderGlobalImportance() {
        const data = state.lastImportanceData;
        if (!data) return;
        const rows = state.importanceMode === 'encoded' ? data.encoded : data.grouped;

        $('importanceTableBody').innerHTML = rows
            .slice(0, 15)
            .map(
                (item, idx) => `
                <tr>
                    <td>${idx + 1}</td>
                    <td><strong>${escapeHtml(item.label)}</strong></td>
                    <td>${Number(item.score).toFixed(2)}</td>
                    <td><span class="chip chip-indigo">${Number(item.pct).toFixed(1)}%</span></td>
                </tr>`
            )
            .join('');

        if (!canUseCharts()) return;
        destroyChart('globalImp');
        state.charts.globalImp = new Chart($('globalImportanceChart'), {
            type: 'bar',
            data: {
                labels: rows.slice(0, 15).map((r) => r.label),
                datasets: [
                    {
                        label: `Share of Importance (${data.metric})`,
                        data: rows.slice(0, 15).map((r) => r.pct),
                        backgroundColor: 'rgba(79, 70, 229, 0.85)',
                        borderRadius: 6,
                    },
                ],
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            label: (ctx) => `${ctx.raw}% of total ${data.metric} importance`,
                        },
                    },
                },
                scales: {
                    x: { beginAtZero: true, grid: { color: '#e2e8f0' }, ticks: { callback: (v) => `${v}%` } },
                    y: { grid: { display: false } },
                },
            },
        });
    }

    // ---------- Monitoring View ----------

    async function loadMonitoring() {
        const includeSamples = $('monIncludeSamples').checked;
        try {
            const report = await api(`/api/monitoring?include_samples=${includeSamples}`);
            const banner = $('monitorStatusBanner');
            banner.className = `health-banner health-${report.status}`;
            const statusLabels = {
                healthy: 'System Healthy — Within Baseline Bounds',
                watch: 'Watch — Moderate Shift Detected',
                alert: 'Action Needed — Significant Drift Detected',
            };
            $('monitorStatusTitle').textContent = statusLabels[report.status] || 'Status Unknown';

            $('monTotal').textContent = report.total_predictions;
            $('monLiveBreakdown').textContent = `${report.live_predictions} live · ${report.sample_predictions} demo`;
            $('monLeaveRate').textContent = pct(report.predicted_leave_rate);
            $('monBaseLeave').textContent = `Baseline: ${pct(report.baseline_leave_rate)}`;
            $('monLatency').textContent = `${report.avg_latency_ms} ms`;
            $('monP95').textContent = `P95: ${report.p95_latency_ms} ms`;
            $('monOvertime').textContent = pct(report.overtime_rate);
            $('monBaseOt').textContent = `Baseline: ${pct(report.baseline_overtime_rate)}`;

            $('monitorAlertsList').innerHTML = (report.alerts || [])
                .map(
                    (a) => `
                    <div class="inline-alert alert-${escapeHtml(a.severity)}">
                        <strong>${escapeHtml(a.title)}</strong>
                        <span>${escapeHtml(a.message)}</span>
                    </div>`
                )
                .join('');

            // Feature drift table
            const driftBody = $('driftTableBody');
            if (!report.feature_drift.length) {
                driftBody.innerHTML = `<tr><td colspan="5" class="table-empty">No feature data available yet.</td></tr>`;
            } else {
                driftBody.innerHTML = report.feature_drift
                    .map((d) => {
                        const badgeClass =
                            d.status === 'alert' ? 'tier-high' : d.status === 'watch' ? 'tier-medium' : 'tier-low';
                        return `
                        <tr>
                            <td><strong>${escapeHtml(d.label)}</strong></td>
                            <td>${d.baseline_mean}</td>
                            <td>${d.live_mean}</td>
                            <td>${d.z_shift > 0 ? '+' : ''}${d.z_shift}σ</td>
                            <td><span class="tier-badge ${badgeClass}">${escapeHtml(d.status)}</span></td>
                        </tr>`;
                    })
                    .join('');
            }

            // Outcome feedback metrics
            if (report.feedback_metrics) {
                const fm = report.feedback_metrics;
                $('feedbackEmpty').classList.add('hidden');
                $('feedbackContent').classList.remove('hidden');
                $('fbAcc').textContent = pct(fm.accuracy);
                $('fbPrec').textContent = pct(fm.precision);
                $('fbRec').textContent = pct(fm.recall);
                $('fbF1').textContent = pct(fm.f1);
                $('cmTp').textContent = fm.confusion_matrix.tp;
                $('cmFp').textContent = fm.confusion_matrix.fp;
                $('cmFn').textContent = fm.confusion_matrix.fn;
                $('cmTn').textContent = fm.confusion_matrix.tn;
            } else {
                $('feedbackEmpty').classList.remove('hidden');
                $('feedbackContent').classList.add('hidden');
            }

            renderMonitoringCharts(report);
        } catch (err) {
            toast(err.message, 'error');
        }
    }

    function renderMonitoringCharts(report) {
        if (!canUseCharts()) return;

        destroyChart('probDist');
        const bins = report.probability_bins || [];
        state.charts.probDist = new Chart($('probDistChart'), {
            type: 'bar',
            data: {
                labels: bins.map((b) => b.range),
                datasets: [
                    {
                        label: 'Predictions',
                        data: bins.map((b) => b.count),
                        backgroundColor: ['#10b981', '#34d399', '#f59e0b', '#fb7185', '#e11d48'],
                        borderRadius: 6,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    y: { beginAtZero: true, ticks: { precision: 0 }, grid: { color: '#e2e8f0' } },
                    x: { grid: { display: false } },
                },
            },
        });

        destroyChart('dailyVol');
        const daily = report.daily_volume || [];
        state.charts.dailyVol = new Chart($('dailyVolumeChart'), {
            type: 'bar',
            data: {
                labels: daily.map((d) => d.date),
                datasets: [
                    {
                        type: 'bar',
                        label: 'Predictions',
                        data: daily.map((d) => d.count),
                        backgroundColor: 'rgba(79, 70, 229, 0.25)',
                        borderColor: '#4f46e5',
                        borderWidth: 1,
                        borderRadius: 5,
                        yAxisID: 'y',
                    },
                    {
                        type: 'line',
                        label: 'Avg Risk (%)',
                        data: daily.map((d) => Number((d.avg_risk * 100).toFixed(1))),
                        borderColor: '#e11d48',
                        backgroundColor: '#e11d48',
                        tension: 0.3,
                        yAxisID: 'y1',
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: { beginAtZero: true, position: 'left', ticks: { precision: 0 }, grid: { color: '#e2e8f0' } },
                    y1: { beginAtZero: true, max: 100, position: 'right', grid: { drawOnChartArea: false }, ticks: { callback: (v) => `${v}%` } },
                    x: { grid: { display: false } },
                },
            },
        });
    }

    // ---------- Admin Panel ----------

    async function loadAdminPanel() {
        try {
            const [usersData, logsData] = await Promise.all([
                api('/api/admin/users'),
                api('/api/admin/audit-logs'),
            ]);

            $('adminUsersBody').innerHTML = (usersData.users || [])
                .map(
                    (u) => `
                    <tr>
                        <td><strong>${escapeHtml(u.full_name)}</strong></td>
                        <td>${escapeHtml(u.email)}</td>
                        <td>${escapeHtml(u.department)}</td>
                        <td>
                            <select class="role-select" data-user-id="${u.id}" ${u.id === state.user.id ? 'disabled' : ''}>
                                <option value="employee" ${u.role === 'employee' ? 'selected' : ''}>Employee</option>
                                <option value="hr_manager" ${u.role === 'hr_manager' ? 'selected' : ''}>HR Manager</option>
                                <option value="admin" ${u.role === 'admin' ? 'selected' : ''}>Admin</option>
                            </select>
                        </td>
                        <td>${shortDate(u.last_login_at)}</td>
                    </tr>`
                )
                .join('');

            $('adminUsersBody').querySelectorAll('.role-select').forEach((sel) => {
                sel.addEventListener('change', async () => {
                    try {
                        await api(`/api/admin/users/${sel.dataset.userId}/role`, {
                            method: 'PATCH',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ role: sel.value }),
                        });
                        toast('User role updated', 'success');
                        loadAdminPanel();
                    } catch (err) {
                        toast(err.message, 'error');
                        loadAdminPanel();
                    }
                });
            });

            $('auditLogsBody').innerHTML = (logsData.logs || [])
                .map(
                    (l) => `
                    <tr>
                        <td>${shortDate(l.created_at)}</td>
                        <td>${escapeHtml(l.user_email || 'System')}</td>
                        <td><span class="chip chip-neutral">${escapeHtml(l.action)}</span></td>
                        <td>${escapeHtml(l.detail || '')}</td>
                    </tr>`
                )
                .join('');
        } catch (err) {
            toast(err.message, 'error');
        }
    }

    // ---------- Batch CSV Modal ----------

    function downloadTemplateCsv() {
        const headers = [
            'employee_ref',
            'employee_name',
            'OverTime',
            'JobLevel',
            'JobRole',
            'StockOptionLevel',
            'Department',
            'TotalWorkingYears',
            'YearsWithCurrManager',
            'MonthlyIncome',
            'YearsInCurrentRole',
            'WorkLifeBalance',
            'NumCompaniesWorked',
            'EducationField',
        ];
        const sampleRows = [
            ['EMP-3001', 'Jordan Taylor', 'Yes', '1', 'Sales Representative', '0', 'Sales', '3', '1', '2800', '1', '2', '4', 'Marketing'],
            ['EMP-3002', 'Elena Gomez', 'No', '3', 'Research Scientist', '2', 'Research & Development', '12', '5', '9400', '4', '3', '2', 'Life Sciences'],
        ];
        const csv = [headers.join(','), ...sampleRows.map((r) => r.join(','))].join('\n');
        const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
        const link = document.createElement('a');
        link.href = URL.createObjectURL(blob);
        link.download = 'attrition_batch_template.csv';
        link.click();
        URL.revokeObjectURL(link.href);
    }

    // ---------- Wire Events ----------

    function wireEvents() {
        // Auth tabs
        document.querySelectorAll('.auth-tab').forEach((tab) => {
            tab.addEventListener('click', () => {
                const target = tab.dataset.authTab;
                document.querySelectorAll('.auth-tab').forEach((t) => {
                    t.classList.toggle('active', t === tab);
                    t.setAttribute('aria-selected', String(t === tab));
                });
                $('loginForm').classList.toggle('hidden', target !== 'login');
                $('registerForm').classList.toggle('hidden', target !== 'register');
                $('authError').classList.add('hidden');
            });
        });

        // Quick demo login fillers
        document.querySelectorAll('.demo-card').forEach((btn) => {
            btn.addEventListener('click', () => {
                $('loginEmail').value = btn.dataset.demoEmail;
                $('loginPassword').value = btn.dataset.demoPass;
                $('loginForm').requestSubmit();
            });
        });

        $('loginForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            $('authError').classList.add('hidden');
            try {
                const data = await api('/api/auth/login', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        email: $('loginEmail').value,
                        password: $('loginPassword').value,
                    }),
                });
                showAppShell(data.user);
                toast(`Welcome back, ${data.user.full_name}`, 'success');
            } catch (err) {
                $('authError').textContent = err.message;
                $('authError').classList.remove('hidden');
            }
        });

        $('registerForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            $('authError').classList.add('hidden');
            try {
                const data = await api('/api/auth/register', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        full_name: $('regName').value,
                        email: $('regEmail').value,
                        department: $('regDept').value,
                        password: $('regPassword').value,
                    }),
                });
                showAppShell(data.user);
                toast('Account created successfully', 'success');
            } catch (err) {
                $('authError').textContent = err.message;
                $('authError').classList.remove('hidden');
            }
        });

        $('logoutBtn').addEventListener('click', async () => {
            await api('/api/auth/logout', { method: 'POST' });
            showAuthScreen();
            toast('Signed out', 'info');
        });

        // Navigation
        document.querySelectorAll('.nav-item').forEach((btn) => {
            btn.addEventListener('click', () => switchView(btn.dataset.view));
        });
        $('menuToggle').addEventListener('click', () => {
            $('sidebar').classList.add('open');
            $('sidebarBackdrop').classList.remove('hidden');
        });
        $('sidebarClose').addEventListener('click', closeSidebar);
        $('sidebarBackdrop').addEventListener('click', closeSidebar);

        // Predict view
        document.querySelectorAll('[data-preset]').forEach((btn) => {
            btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
        });
        $('predictForm').addEventListener('submit', handlePredictSubmit);
        $('refreshMyHistory').addEventListener('click', loadMyHistory);

        // Dashboard filters
        $('dashIncludeSamples').addEventListener('change', loadDashboard);
        $('dashDeptFilter').addEventListener('change', loadDashboardTable);
        $('dashTierFilter').addEventListener('change', loadDashboardTable);
        $('dashSearch').addEventListener('input', () => {
            clearTimeout(state.searchTimer);
            state.searchTimer = setTimeout(loadDashboardTable, 220);
        });
        $('exportCsvBtn').addEventListener('click', () => {
            const includeSamples = $('dashIncludeSamples').checked;
            window.location.href = `/api/predictions/export?include_samples=${includeSamples}`;
        });

        // Batch upload modal
        $('openBatchModalBtn').addEventListener('click', () => {
            $('batchResult').classList.add('hidden');
            $('batchForm').reset();
            $('batchModal').classList.remove('hidden');
        });
        $('downloadTemplateBtn').addEventListener('click', downloadTemplateCsv);
        $('batchForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            const file = $('batchFileInput').files[0];
            if (!file) return;
            const fd = new FormData();
            fd.append('file', file);
            const btn = $('batchSubmitBtn');
            btn.disabled = true;
            btn.textContent = 'Scoring...';
            try {
                const data = await api('/api/predict-batch', { method: 'POST', body: fd });
                const box = $('batchResult');
                box.className = `inline-alert ${data.error_count ? 'alert-watch' : 'alert-healthy'}`;
                box.innerHTML = `<strong>Scored ${data.scored_count} employee(s)</strong>${data.error_count ? ` (${data.error_count} row error(s) skipped).` : ' — added to Risk Dashboard.'}`;
                box.classList.remove('hidden');
                toast(`Batch scored ${data.scored_count} employees`, 'success');
                loadDashboard();
            } catch (err) {
                const box = $('batchResult');
                box.className = 'inline-alert alert-error';
                box.textContent = err.message;
                box.classList.remove('hidden');
            } finally {
                btn.disabled = false;
                btn.textContent = 'Score CSV';
            }
        });

        // Explainability controls
        document.querySelectorAll('[data-imp-mode]').forEach((btn) => {
            btn.addEventListener('click', () => {
                state.importanceMode = btn.dataset.impMode;
                document.querySelectorAll('[data-imp-mode]').forEach((b) => b.classList.toggle('active', b === btn));
                renderGlobalImportance();
            });
        });
        $('impMetricSelect').addEventListener('change', (e) => {
            state.importanceMetric = e.target.value;
            loadGlobalImportance();
        });

        // Monitoring
        $('monIncludeSamples').addEventListener('change', loadMonitoring);

        // Admin controls
        $('refreshAuditBtn').addEventListener('click', loadAdminPanel);
        $('seedDemoBtn').addEventListener('click', async () => {
            try {
                const res = await api('/api/admin/demo-data/seed', { method: 'POST' });
                toast(`Restored ${res.seeded} demo records`, 'success');
                loadAdminPanel();
            } catch (err) {
                toast(err.message, 'error');
            }
        });
        $('clearDemoBtn').addEventListener('click', async () => {
            if (!confirm('Remove all labeled demo cohort records? Live predictions will be kept.')) return;
            try {
                const res = await api('/api/admin/demo-data', { method: 'DELETE' });
                toast(`Removed ${res.deleted} demo records`, 'success');
                loadAdminPanel();
            } catch (err) {
                toast(err.message, 'error');
            }
        });

        // Modal closing
        document.querySelectorAll('[data-close-modal]').forEach((el) => {
            el.addEventListener('click', () => {
                $(el.dataset.closeModal).classList.add('hidden');
            });
        });
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') {
                document.querySelectorAll('.modal').forEach((m) => m.classList.add('hidden'));
            }
        });
    }

    async function bootstrap() {
        wireEvents();
        try {
            const meta = await api('/api/meta');
            state.meta = meta;
            $('modelPillText').textContent = `XGBoost · ${pct(meta.threshold)} threshold`;
            if (meta.baseline_metrics) {
                $('bmAuc').textContent = meta.baseline_metrics.roc_auc;
                $('bmPrec').textContent = meta.baseline_metrics.precision;
                $('bmRec').textContent = meta.baseline_metrics.recall;
                $('bmF1').textContent = meta.baseline_metrics.f1;
            }
        } catch {
            $('modelPillText').textContent = 'Model Status Unavailable';
        }

        try {
            const me = await api('/api/auth/me');
            if (me.authenticated && me.user) {
                showAppShell(me.user);
            } else {
                showAuthScreen();
            }
        } catch {
            showAuthScreen();
        }
    }

    document.addEventListener('DOMContentLoaded', bootstrap);
})();
