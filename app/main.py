from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from app.analytics import build_full_report
from app.config import load_settings
from app.data import load_employee_data


SECTION_ORDER = [
        "performance_skills",
        "training_development",
        "behavioral_soft_skills",
        "project_performance",
        "attrition",
        "salary_benefits",
        "hiring_effectiveness",
]


def _ui_html() -> str:
        return """<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Employee Intelligence Dashboard</title>
    <style>
        :root {
            color-scheme: light;
            --bg: #eef3f9;
            --panel: #ffffff;
            --panel-alt: #f7faff;
            --text: #112033;
            --muted: #5d6b7c;
            --line: #d9e2ec;
            --accent: #2164f3;
            --accent-2: #0f766e;
            --good: #0f8b5f;
            --warn: #c37c00;
            --bad: #c2410c;
            --shadow: 0 14px 34px rgba(17, 32, 51, 0.08);
        }
        * { box-sizing: border-box; }
        html, body { min-height: 100%; }
        body {
            margin: 0;
            font-family: Inter, Segoe UI, Arial, sans-serif;
            font-size: 18px;
            background:
                radial-gradient(circle at top left, rgba(33, 100, 243, 0.14), transparent 32%),
                radial-gradient(circle at top right, rgba(15, 118, 110, 0.10), transparent 28%),
                linear-gradient(180deg, #f4f8fd 0%, var(--bg) 100%);
            color: var(--text);
        }
        .shell {
            max-width: 1720px;
            margin: 0 auto;
            padding: 32px 24px 48px;
        }
        .topbar {
            display: flex;
            justify-content: space-between;
            gap: 16px;
            align-items: flex-start;
            margin-bottom: 22px;
        }
        .brand {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 24px;
            box-shadow: var(--shadow);
            padding: 26px 28px;
            flex: 1;
        }
        .eyebrow {
            font-size: 13px;
            text-transform: uppercase;
            letter-spacing: 0.14em;
            color: var(--accent);
            font-weight: 800;
        }
        h1 {
            margin: 10px 0 8px;
            font-size: clamp(38px, 4vw, 58px);
            line-height: 1.02;
        }
        .lede {
            max-width: 980px;
            margin: 0;
            color: var(--muted);
            line-height: 1.7;
            font-size: 18px;
        }
        .toolbar {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 14px;
            margin-top: 20px;
        }
        button {
            border: 1px solid var(--line);
            background: var(--panel);
            color: var(--text);
            border-radius: 18px;
            padding: 16px 18px;
            cursor: pointer;
            font: inherit;
            box-shadow: 0 2px 8px rgba(17, 32, 51, 0.05);
            transition: transform 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
        }
        button:hover {
            transform: translateY(-1px);
            border-color: var(--accent);
            box-shadow: 0 10px 20px rgba(33, 100, 243, 0.12);
        }
        button.primary { background: var(--accent); color: white; border-color: var(--accent); }
        .layout {
            display: grid;
            grid-template-columns: minmax(280px, 360px) minmax(0, 1fr);
            gap: 20px;
            align-items: start;
        }
        .card {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 24px;
            box-shadow: var(--shadow);
            padding: 24px;
        }
        .card h2, .card h3 { margin: 0 0 14px; }
        .muted { color: var(--muted); }
        .section-list { display: grid; gap: 10px; }
        .section-row {
            display: flex;
            justify-content: space-between;
            gap: 12px;
            align-items: center;
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 14px 16px;
            background: var(--panel-alt);
        }
        .section-row strong { font-size: 15px; }
        .section-row span { color: var(--muted); font-size: 13px; }
        .section-buttons { display: grid; gap: 10px; }
        .section-buttons button { text-align: left; }
        .dashboard {
            display: grid;
            gap: 20px;
        }
        .metrics {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 14px;
        }
        .metric {
            background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 16px;
        }
        .metric .label { color: var(--muted); font-size: 13px; text-transform: uppercase; letter-spacing: 0.08em; }
        .metric .value { font-size: 30px; font-weight: 800; margin-top: 8px; }
        .metric .help { color: var(--muted); font-size: 13px; margin-top: 4px; line-height: 1.45; }
        .panel-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 18px;
        }
        .wide-card { grid-column: 1 / -1; }
        .narrative {
            background: linear-gradient(180deg, #0f172a 0%, #111c35 100%);
            color: #e2e8f0;
            border-radius: 20px;
            padding: 22px;
            min-height: 360px;
        }
        .narrative h3 { margin: 0 0 12px; color: white; }
        .narrative p { color: #cbd5e1; line-height: 1.75; margin: 0 0 12px; }
        .narrative ul { margin: 0; padding-left: 20px; color: #dbe7ff; line-height: 1.65; }
        .chips { display: flex; flex-wrap: wrap; gap: 10px; margin: 12px 0 16px; }
        .chip {
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: 8px 12px;
            background: #eef6ff;
            color: #19488f;
            font-size: 13px;
            font-weight: 700;
        }
        .mini-bars { display: grid; gap: 10px; margin-top: 8px; }
        .bar-row { display: grid; grid-template-columns: 140px 1fr 60px; gap: 12px; align-items: center; }
        .bar-label { font-size: 13px; color: var(--muted); }
        .bar-track { background: #e9eff6; border-radius: 999px; overflow: hidden; height: 10px; }
        .bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--accent) 0%, #7aa7ff 100%); }
        .bar-value { font-size: 13px; color: var(--text); font-weight: 700; text-align: right; }
        .text-block {
            background: var(--panel-alt);
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 16px;
        }
        .text-block h4 { margin: 0 0 8px; font-size: 15px; }
        .text-block p { margin: 0; color: var(--muted); line-height: 1.7; font-size: 15px; }
        .footer { margin-top: 14px; color: var(--muted); font-size: 13px; }
        code { background: #edf3ff; padding: 2px 6px; border-radius: 6px; }
        .statusline { color: var(--muted); font-size: 14px; }
        @media (max-width: 1120px) {
            .layout { grid-template-columns: 1fr; }
            .topbar { flex-direction: column; }
        }
        @media (max-width: 720px) {
            body { font-size: 16px; }
            .shell { padding: 16px 12px 24px; }
            .brand, .card { padding: 18px; border-radius: 18px; }
            .panel-grid, .metrics { gap: 12px; }
            .narrative { min-height: 280px; }
            .bar-row { grid-template-columns: 110px 1fr 52px; }
        }
    </style>
</head>
<body>
    <div class="shell">
        <section class="topbar">
            <div class="brand">
                <div class="eyebrow">Employee Intelligence Dashboard</div>
                <h1>Visual insights, not raw JSON.</h1>
                <p class="lede">This page turns the API output into readable narratives, metric tiles, and section panels. The backend stays the same; the frontend is now designed like a dashboard so you can scan the story visually.</p>
                <div class="toolbar">
                    <button class="primary" onclick="loadHealth()">Refresh health</button>
                    <button class="primary" onclick="loadInsights()">Load full dashboard</button>
                    <button onclick="showSection('attrition')">Open attrition view</button>
                    <button onclick="showSection('salary_benefits')">Open compensation view</button>
                </div>
            </div>
        </section>

        <section class="layout">
            <aside class="card">
                <h3>Views</h3>
                <div class="section-buttons" id="sectionButtons"></div>
                <div class="footer">Routes used: /health, /insights, /insights/{section}</div>
                <div class="footer">Sections: performance_skills, training_development, behavioral_soft_skills, project_performance, attrition, salary_benefits, hiring_effectiveness.</div>
                <div class="footer">LLM needed: no for this dashboard. It already converts the deterministic analytics into visual text blocks. Add an LLM only if you want chat or freeform question answering.</div>
            </aside>

            <main class="dashboard">
                <section class="card">
                    <h2>Dashboard status</h2>
                    <div id="status" class="statusline">Ready.</div>
                </section>

                <section class="metrics" id="metrics"></section>

                <section class="panel-grid">
                    <article class="card narrative wide-card">
                        <h3 id="narrativeTitle">Narrative</h3>
                        <div id="narrativeBody">
                            <p>Load the full dashboard or click a section to see the story rendered as text instead of JSON.</p>
                        </div>
                    </article>
                    <article class="card">
                        <h3>Key signals</h3>
                        <div class="chips" id="signalChips"></div>
                        <div class="mini-bars" id="miniBars"></div>
                    </article>
                    <article class="card">
                        <h3>Section notes</h3>
                        <div class="section-list" id="sectionNotes"></div>
                    </article>
                </section>
            </main>
        </section>
    </div>

    <script>
        const sections = [
            ["performance_skills", "Performance & Skills"],
            ["training_development", "Training & Development"],
            ["behavioral_soft_skills", "Behavioral & Soft Skills"],
            ["project_performance", "Project Performance"],
            ["attrition", "Attrition"],
            ["salary_benefits", "Salary & Benefits"],
            ["hiring_effectiveness", "Hiring Effectiveness"],
        ];

        const status = document.getElementById('status');
        const sectionButtons = document.getElementById('sectionButtons');
        const metrics = document.getElementById('metrics');
        const narrativeTitle = document.getElementById('narrativeTitle');
        const narrativeBody = document.getElementById('narrativeBody');
        const signalChips = document.getElementById('signalChips');
        const miniBars = document.getElementById('miniBars');
        const sectionNotes = document.getElementById('sectionNotes');

        function setStatus(text) {
            status.textContent = text;
        }

        function makeMetric(label, value, help) {
            return `<div class="metric"><div class="label">${label}</div><div class="value">${value}</div><div class="help">${help}</div></div>`;
        }

        function numberOrText(value) {
            if (value === null || value === undefined) return '—';
            if (typeof value === 'number') return Number.isInteger(value) ? value.toString() : value.toFixed(2);
            return String(value);
        }

        function textList(items) {
            return items.map(item => `<li>${item}</li>`).join('');
        }

        function renderSignals(items) {
            signalChips.innerHTML = items.map(item => `<span class="chip">${item}</span>`).join('');
        }

        function renderMiniBars(items) {
            miniBars.innerHTML = items.map(([label, value, maxValue]) => {
                const pct = maxValue > 0 ? Math.max(6, Math.min(100, (value / maxValue) * 100)) : 0;
                return `
                    <div class="bar-row">
                        <div class="bar-label">${label}</div>
                        <div class="bar-track"><div class="bar-fill" style="width:${pct}%;"></div></div>
                        <div class="bar-value">${numberOrText(value)}</div>
                    </div>`;
            }).join('');
        }

        function renderNotes(items) {
            sectionNotes.innerHTML = items.map(item => `
                <div class="section-row">
                    <strong>${item.title}</strong>
                    <span>${item.note}</span>
                </div>`).join('');
        }

        function renderDashboard(report) {
            const dataset = report.dataset || {};
            const sectionsReport = report.sections || {};
            const attrition = sectionsReport.attrition || {};
            const hiring = sectionsReport.hiring_effectiveness || {};
            const training = sectionsReport.training_development || {};
            const project = sectionsReport.project_performance || {};

            metrics.innerHTML = [
                makeMetric('Rows', numberOrText(dataset.row_count), 'Employees and project records in the dataset.'),
                makeMetric('Columns', numberOrText(dataset.column_count), 'Signals available for analysis.'),
                makeMetric('Missing cells', numberOrText(dataset.missing_cells), 'Gaps removed or handled in the dashboard logic.'),
                makeMetric('Resignation rate', attrition.resignation_rate ? (Number(attrition.resignation_rate) * 100).toFixed(1) + '%' : '—', 'Share of employees marked as resigned.'),
                makeMetric('Training risk cases', numberOrText(training.training_did_not_translate_count), 'High training scores without strong performance.'),
                makeMetric('Top hiring source', hiring.ranked_sources && hiring.ranked_sources[0] ? hiring.ranked_sources[0].source : '—', 'Best combined retention and performance.'),
            ].join('');

            narrativeTitle.textContent = 'Executive narrative';
            narrativeBody.innerHTML = `
                <p>${report.sections.performance_skills.summary}</p>
                <p>${report.sections.training_development.summary}</p>
                <p>${report.sections.project_performance.summary}</p>
                <ul>
                    <li>${report.sections.attrition.summary}</li>
                    <li>${report.sections.salary_benefits.summary}</li>
                    <li>${report.sections.hiring_effectiveness.summary}</li>
                </ul>`;

            renderSignals([
                'Performance', 'Training', 'Behavior', 'Projects', 'Attrition', 'Salary', 'Hiring'
            ]);

            renderMiniBars([
                ['Resignation', Number(attrition.resignation_rate || 0) * 100, 100],
                ['Training risks', Number(training.training_did_not_translate_count || 0), 100],
                ['Failed projects', Number(project.success_driver_differences && project.success_driver_differences.length ? project.success_driver_differences.length : 0), 10],
            ]);

            renderNotes([
                { title: 'Performance', note: report.sections.performance_skills.recommendation },
                { title: 'Training', note: report.sections.training_development.recommendation },
                { title: 'Behavior', note: report.sections.behavioral_soft_skills.recommendation },
                { title: 'Projects', note: report.sections.project_performance.recommendation },
                { title: 'Attrition', note: report.sections.attrition.recommendation },
                { title: 'Salary', note: report.sections.salary_benefits.recommendation },
                { title: 'Hiring', note: report.sections.hiring_effectiveness.recommendation },
            ]);
        }

        function renderSection(sectionName, payload) {
            const report = payload.report || payload;
            const title = report.headline || sectionName.replaceAll('_', ' ');
            narrativeTitle.textContent = title;
            const summary = report.summary || 'No summary available.';
            const hypotheses = Array.isArray(report.hypotheses) ? report.hypotheses : [];
            const recommendation = report.recommendation || 'No recommendation available.';
            const extra = report.thresholds || report.mentor_comparison || report.program_comparison || report.role_success || report.source_summary || {};

            narrativeBody.innerHTML = `
                <p>${summary}</p>
                <p><strong>Recommendation:</strong> ${recommendation}</p>
                ${hypotheses.length ? `<h4>Hypotheses</h4><ul>${textList(hypotheses)}</ul>` : ''}
                ${report.driver_differences ? `<h4>Top signals</h4><ul>${textList(report.driver_differences.slice(0, 3).map(item => `${item.metric}: ${item.left_mean} vs ${item.right_mean}`))}</ul>` : ''}
                ${report.group_differences ? `<h4>Attrition gap signals</h4><ul>${textList(report.group_differences.slice(0, 4).map(item => `${item.metric}: ${item.left_mean} vs ${item.right_mean}`))}</ul>` : ''}
                ${report.ranked_sources ? `<h4>Top hiring sources</h4><ul>${textList(report.ranked_sources.slice(0, 3).map(item => `${item.source}: retention ${item.retention_rate}, performance ${item.avg_performance}`))}</ul>` : ''}
                ${report.program_comparison ? `<h4>Training programs</h4><ul>${textList(Object.entries(report.program_comparison).slice(0, 3).map(([name, stats]) => `${name}: perf ${stats.avg_performance}, training ${stats.avg_training_score}`))}</ul>` : ''}
                ${report.difficulty_by_complexity ? `<h4>Project complexity</h4><ul>${textList(Object.entries(report.difficulty_by_complexity).slice(0, 3).map(([name, stats]) => `${name}: success rate ${stats.success_rate}`))}</ul>` : ''}
            `;

            signalChips.innerHTML = [];
            if (sectionName === 'attrition') {
                renderSignals(['Resignation', 'Retention', 'Work-life balance', 'Overtime']);
                renderMiniBars([
                    ['Resigned', Number(report.resignation_rate || 0) * 100, 100],
                    ['Risk score', report.top_risk_employees && report.top_risk_employees[0] ? Number(report.top_risk_employees[0].attrition_risk_score || 0) * 100 : 0, 100],
                ]);
            } else if (sectionName === 'salary_benefits') {
                renderSignals(['Compensation', 'Benefits', 'Fairness', 'Retention']);
                renderMiniBars([
                    ['Underpaid high performers', Number(report.underpaid_high_performer_count || 0), 20],
                    ['Compensation proxy', Number(report.compensation_proxy_median || 0), 10000],
                ]);
            } else if (sectionName === 'hiring_effectiveness') {
                renderSignals(['Source quality', 'Speed', 'Cost', 'Retention']);
                renderMiniBars([
                    ['Sources', Object.keys(report.source_summary || {}).length, 10],
                    ['Top retention', report.ranked_sources && report.ranked_sources[0] ? Number(report.ranked_sources[0].retention_rate || 0) * 100 : 0, 100],
                ]);
            } else if (sectionName === 'training_development') {
                renderSignals(['Learning transfer', 'Mentorship', 'Growth potential', 'Training fit']);
                renderMiniBars([
                    ['Bad training-to-performance cases', Number(report.training_did_not_translate_count || 0), 100],
                    ['High-potential candidates', (report.advanced_training_candidates || []).length, 10],
                ]);
            } else {
                renderSignals(['Performance', 'Behavior', 'Projects', 'Insight']);
                renderMiniBars([
                    ['Summary length', String(summary || '').length, 600],
                    ['Hypotheses', hypotheses.length, 5],
                ]);
            }

            renderNotes([
                { title: 'Status', note: `Loaded ${sectionName.replaceAll('_', ' ')}.` },
                { title: 'Focus', note: recommendation },
                { title: 'Text view', note: 'The API output is being translated into readable text blocks instead of showing JSON.' },
            ]);
        }

        async function fetchJson(url) {
            setStatus('Loading ' + url + ' ...');
            const response = await fetch(url);
            const payload = await response.json();
            if (!response.ok) {
                throw new Error(payload.detail || 'Request failed');
            }
            setStatus('Loaded ' + url);
            return payload;
        }

        async function loadHealth() {
            try {
                const payload = await fetchJson('/health');
                narrativeTitle.textContent = 'System status';
                narrativeBody.innerHTML = `<p>The service is healthy and responding normally.</p><p><strong>Status:</strong> ${payload.status}</p>`;
                renderSignals(['Healthy', 'Online']);
                renderMiniBars([['Health', 100, 100]]);
                renderNotes([{ title: 'Backend', note: 'FastAPI service is up and serving the dashboard.' }]);
            } catch (error) {
                setStatus(error.message);
            }
        }

        async function loadInsights() {
            try {
                const payload = await fetchJson('/insights');
                renderDashboard(payload);
            } catch (error) {
                setStatus(error.message);
            }
        }

        async function showSection(section) {
            try {
                const payload = await fetchJson('/insights/' + section);
                renderSection(section, payload);
            } catch (error) {
                setStatus(error.message);
            }
        }

        sections.forEach(([section, label]) => {
            const button = document.createElement('button');
            button.textContent = label;
            button.onclick = () => showSection(section);
            sectionButtons.appendChild(button);
        });

        window.loadHealth = loadHealth;
        window.loadInsights = loadInsights;
        window.showSection = showSection;

        loadInsights();
    </script>
</body>
</html>"""


@lru_cache(maxsize=2)
def _load_report(dataset_path: str) -> dict[str, object]:
    frame = load_employee_data(Path(dataset_path))
    return build_full_report(frame)


def create_app(dataset_path: str | Path | None = None) -> FastAPI:
    settings = load_settings(dataset_path)
    app = FastAPI(title=settings.app_name, version="0.1.0")
    # RAG manager will be lazily initialized on first /rag request to avoid heavy imports at startup
    rag_manager = None

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        return _ui_html()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/insights")
    def insights() -> dict[str, object]:
        report = _load_report(str(settings.dataset_path))
        return report

    @app.get("/rag")
    def rag(q: str, top_k: int = 3) -> dict[str, object]:
        """Query the dataset using RAG (retrieval + Ollama). Returns answer, sources, and the prompt used.

        Lazily initializes the RAG manager on first use. If initialization fails, returns a 503.
        """
        nonlocal rag_manager
        if rag_manager is None:
            try:
                from app.rag import RAGManager
                frame_for_rag = load_employee_data(Path(settings.dataset_path))
                rag_manager = RAGManager(frame_for_rag)
            except FileNotFoundError as fnf:
                raise HTTPException(status_code=503, detail=f"Dataset not found: {fnf}")
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"RAG initialization failed: {exc}")

        try:
            result = rag_manager.query_and_answer(q, top_k=top_k)
            return result
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.get("/insights/{section}")
    def insight(section: str) -> dict[str, object]:
        report = _load_report(str(settings.dataset_path))
        sections = report["sections"]
        if section not in sections:
            raise HTTPException(status_code=404, detail=f"Unknown section: {section}")
        return {"section": section, "report": sections[section]}

    return app


app = create_app()
