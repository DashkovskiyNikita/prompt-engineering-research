"""Сборка HTML-отчёта из накопительной базы оценок.

Читает evaluation_results/evaluated_samples.csv и пишет
evaluation_results/report.html — один самодостаточный файл
(картинки встроены base64), никаких внешних зависимостей.
"""
import base64
from datetime import datetime
from pathlib import Path

import pandas as pd

OUT = Path("evaluation_results")
MASTER = OUT / "evaluated_samples.csv"
REPORT = OUT / "report.html"

METRICS = [
    ("answer_correctness", "Точность"),
    ("semantic_similarity", "Схожесть"),
    ("answer_relevancy", "Релевантность"),
    ("faithfulness", "Анти-галлюц."),
]
METRIC_COLS = [c for c, _ in METRICS]

DOMAIN_RU = {
    "math": "Математика",
    "summarization": "Суммаризация",
    "code": "Код",
    "qa": "Вопросы-ответы",
}
DOMAIN_ORDER = ["math", "summarization", "code", "qa"]


def heat(value) -> str:
    """Фон по значению 0..1: красный -> жёлтый -> зелёный."""
    if pd.isna(value):
        return "background:#f1f3f5;color:#adb5bd"
    v = max(0.0, min(1.0, float(value)))
    hue = int(4 + v * 132)  # 4deg (красный) .. 136deg (зелёный)
    light = 88 - int(v * 18)
    return f"background:hsl({hue},72%,{light}%);color:#212529"


def fmt(value) -> str:
    return "—" if pd.isna(value) else f"{value:.3f}"


def build_table(df, metric_cols, labels, row_label="Метод", best_row=False):
    """Таблица со цветовой шкалой и подсветкой лучшего значения в колонке."""
    best = {}
    for c in metric_cols:
        if c in df.columns and df[c].notna().any():
            best[c] = df[c].max()

    head = "".join(f"<th class='num'>{labels[c]}</th>" for c in metric_cols)
    rows = []
    for name, row in df.iterrows():
        cells = []
        for c in metric_cols:
            v = row.get(c)
            mark = " best" if (c in best and not pd.isna(v) and abs(v - best[c]) < 1e-12) else ""
            cells.append(f"<td class='num{mark}' style='{heat(v)}'>{fmt(v)}</td>")
        label = DOMAIN_RU.get(name, name)
        rows.append(f"<tr><td class='rowhead'>{label}</td>{''.join(cells)}</tr>")

    n_col = ""
    if "n" in df.columns:
        n_col = "<th class='num'>Семплов</th>"
        for i, (name, row) in enumerate(df.iterrows()):
            rows[i] = rows[i].replace(
                "</tr>", f"<td class='num muted'>{int(row['n'])}</td></tr>"
            )

    return (
        "<table><thead><tr>"
        f"<th>{row_label}</th>{head}{n_col}"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def embed_png(path: Path) -> str:
    if not path.exists():
        return "<p class='muted'>график не найден</p>"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"<img src='data:image/png;base64,{data}' alt='{path.name}'>"


CSS = """
:root { --ink:#1a1d21; --muted:#6b7280; --line:#e5e7eb; --bg:#f8f9fa; }
* { box-sizing: border-box; }
body {
  margin:0; padding:32px 20px 64px;
  font-family: -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  color:var(--ink); background:var(--bg); line-height:1.55;
}
.wrap { max-width:1180px; margin:0 auto; }
h1 { font-size:28px; margin:0 0 6px; letter-spacing:-0.4px; }
h2 { font-size:19px; margin:36px 0 12px; padding-bottom:8px; border-bottom:2px solid var(--line); }
.sub { color:var(--muted); font-size:14px; margin:0 0 24px; }
.cards { display:flex; gap:12px; flex-wrap:wrap; margin:20px 0 8px; }
.card {
  flex:1 1 150px; background:#fff; border:1px solid var(--line);
  border-radius:10px; padding:14px 16px;
}
.card .k { font-size:12px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); }
.card .v { font-size:22px; font-weight:650; margin-top:4px; }
.note {
  background:#fff8e6; border:1px solid #f0d9a8; border-left:4px solid #d9a406;
  border-radius:8px; padding:14px 18px; margin:18px 0; font-size:14px;
}
.note b { color:#8a6500; }
.note ul { margin:8px 0 0; padding-left:20px; }
.note li { margin:5px 0; }
table { border-collapse:collapse; width:100%; background:#fff;
        border:1px solid var(--line); border-radius:10px; overflow:hidden; font-size:14px; }
thead th { background:#f1f3f5; font-weight:600; font-size:12.5px; text-transform:uppercase;
           letter-spacing:.04em; color:#495057; padding:10px 12px; text-align:left;
           border-bottom:1px solid var(--line); }
td { padding:8px 12px; border-bottom:1px solid #f1f3f5; }
td.num, th.num { text-align:center; font-variant-numeric:tabular-nums; width:112px; }
td.rowhead { font-weight:600; }
td.best { font-weight:700; box-shadow: inset 0 0 0 2px #2f9e44; }
td.muted { color:var(--muted); background:#fff; }
tbody tr:last-child td { border-bottom:none; }
.rank { counter-reset: r; }
img { max-width:100%; border:1px solid var(--line); border-radius:10px; background:#fff; margin:10px 0; }
.footer { margin-top:40px; padding-top:14px; border-top:1px solid var(--line);
          color:var(--muted); font-size:12.5px; }
code { background:#eef1f4; padding:1px 5px; border-radius:4px; font-size:12.5px; }
"""


def main() -> None:
    if not MASTER.exists():
        raise SystemExit("Нет базы evaluation_results/evaluated_samples.csv")

    df = pd.read_csv(MASTER, encoding="utf-8")
    for c in METRIC_COLS:
        if c not in df.columns:
            df[c] = pd.NA

    labels = dict(METRICS)
    methods = sorted(df["method"].unique())
    domains = [d for d in DOMAIN_ORDER if d in set(df["domain"].unique())]
    missing_domains = [d for d in DOMAIN_ORDER if d not in domains]

    # --- сводка по методам ---
    overall = df.groupby("method")[METRIC_COLS].mean()
    overall["n"] = df.groupby("method").size()
    overall = overall.sort_values("answer_correctness", ascending=False)
    overall.index = [m.replace("_", " ") for m in overall.index]
    table_overall = build_table(overall, METRIC_COLS, labels)

    # --- по доменам ---
    domain_blocks = []
    for d in domains:
        sub = df[df["domain"] == d]
        agg = sub.groupby("method")[METRIC_COLS].mean()
        agg["n"] = sub.groupby("method").size()
        agg = agg.sort_values("answer_correctness", ascending=False)
        agg.index = [m.replace("_", " ") for m in agg.index]
        domain_blocks.append(
            f"<h2>{DOMAIN_RU[d]} <span class='muted'>({len(sub)} семплов)</span></h2>"
            + build_table(agg, METRIC_COLS, labels)
        )

    # --- пропуски ---
    gaps = int(df[METRIC_COLS].isna().any(axis=1).sum())

    warn = ""
    if missing_domains:
        names = ", ".join(DOMAIN_RU[d] for d in missing_domains)
        warn = f"""
        <div class='note'>
          <b>Отчёт неполный — это промежуточный результат.</b>
          <ul>
            <li>Посчитано {len(domains)} домена из 4: {", ".join(DOMAIN_RU[d] for d in domains)}.
                <b>Не хватает: {names}</b> — прогон прерван лимитом API-ключа.</li>
            <li>Строка «Анти-галлюц.» в сводной таблице занижена: у математики
                контекста нет, поэтому метрика там структурно равна нулю.
                Смотрите её только в разрезе домена.</li>
            <li>Методы в пределах ~0.01 друг от друга (structured / zero_shot /
                role_prompting) — это шум, а не различие.</li>
          </ul>
        </div>"""

    gap_note = ""
    if gaps:
        gap_note = (
            f"<p class='muted'>У {gaps} строк из {len(df)} часть метрик отсутствует "
            "(обрыв по лимиту API); средние считаются по оставшимся.</p>"
        )

    html = f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Оценка промптов — Ragas</title>
<style>{CSS}</style>
</head>
<body>
<div class="wrap">

  <h1>Оценка методов промптинга</h1>
  <p class="sub">
    Судья <b>gemini-4-hydrogen</b> · метрики Ragas ·
    отчёт собран {datetime.now().strftime("%d.%m.%Y %H:%M")}
  </p>

  <div class="cards">
    <div class="card"><div class="k">Оценено ответов</div><div class="v">{len(df)}</div></div>
    <div class="card"><div class="k">Методов</div><div class="v">{len(methods)}</div></div>
    <div class="card"><div class="k">Доменов</div><div class="v">{len(domains)} из 4</div></div>
    <div class="card"><div class="k">Метрик на ответ</div><div class="v">{len(METRIC_COLS)}</div></div>
  </div>

  {warn}

  <h2>Сводка по методам</h2>
  {table_overall}
  {gap_note}
  <p class="muted">Зелёная рамка — лучшее значение в столбце. Строки отсортированы по точности.</p>

  {''.join(domain_blocks)}

  <h2>Графики</h2>
  {embed_png(OUT / "evaluation_all_metrics.png")}
  {embed_png(OUT / "heatmap_metrics.png")}

  <div class="footer">
    Источник данных: <code>evaluation_results/evaluated_samples.csv</code>,
    полная выгрузка: <code>full_evaluation.csv</code>.<br>
    Пересобрать отчёт без обращения к API:
    <code>$env:REPORT_ONLY=1; .\\.venv\\Scripts\\python.exe llm_as_judge.py</code>
  </div>

</div>
</body>
</html>
"""

    REPORT.write_text(html, encoding="utf-8")
    print(f"Отчёт: {REPORT.resolve()}")
    print(f"Семплов: {len(df)} | домены: {', '.join(domains)} | методов: {len(methods)}")


if __name__ == "__main__":
    main()
