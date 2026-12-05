"""Сборка DOCX-отчёта по результатам эксперимента с промптами."""
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

OUT = "evaluation_results/prompt_methods_report.docx"

INK = RGBColor(0x1A, 0x1D, 0x21)
MUTED = RGBColor(0x6B, 0x72, 0x80)
GOOD = "D8F3DC"
BAD = "FFE5E5"
HEAD = "EEF1F4"


def shade(cell, hex_color):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def cell_text(cell, text, bold=False, size=9, center=False, color=None):
    cell.text = ""
    p = cell.paragraphs[0]
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(1)
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = "Segoe UI"
    if color is not None:
        run.font.color.rgb = color


def add_table(doc, header, rows, best=None, worst=None, widths=None):
    """best/worst: dict колонка->значение для подсветки."""
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    for i, h in enumerate(header):
        c = table.rows[0].cells[i]
        cell_text(c, h, bold=True, size=8.5,
                  center=(i > 0))
        shade(c, HEAD)

    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            bold = False
            fill = None
            if best and i in best and value == best[i]:
                bold, fill = True, GOOD
            if worst and i in worst and value == worst[i]:
                bold, fill = True, BAD
            cell_text(cells[i], str(value), bold=bold,
                      size=9, center=(i > 0))
            if fill:
                shade(cells[i], fill)

    if widths:
        for r in table.rows:
            for i, w in enumerate(widths):
                r.cells[i].width = Cm(w)
    doc.add_paragraph()
    return table


def h(doc, text, level=1, space_before=14):
    p = doc.add_heading(text, level=level)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    for run in p.runs:
        run.font.name = "Segoe UI"
        run.font.color.rgb = INK
        run.font.size = Pt(14 if level == 1 else 11)
    return p


def para(doc, text, size=10, space_after=6, italic=False, muted=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.25
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.font.name = "Segoe UI"
    run.italic = italic
    if muted:
        run.font.color.rgb = MUTED
    return p


def rich(doc, parts, size=10, space_after=6):
    """parts: список (текст, bold)."""
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.25
    for text, bold in parts:
        run = p.add_run(text)
        run.bold = bold
        run.font.size = Pt(size)
        run.font.name = "Segoe UI"
    return p


def bullet(doc, text, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.2
    if bold_prefix:
        r = p.add_run(bold_prefix)
        r.bold = True
        r.font.size = Pt(10)
        r.font.name = "Segoe UI"
    r2 = p.add_run(text)
    r2.font.size = Pt(10)
    r2.font.name = "Segoe UI"
    return p


def callout(doc, title, text):
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    cell = table.rows[0].cells[0]
    shade(cell, "FFF8E1")
    cell.text = ""
    p1 = cell.paragraphs[0]
    p1.paragraph_format.space_after = Pt(3)
    r = p1.add_run(title)
    r.bold = True
    r.font.size = Pt(10)
    r.font.name = "Segoe UI"
    p2 = cell.add_paragraph()
    p2.paragraph_format.space_after = Pt(2)
    r2 = p2.add_run(text)
    r2.font.size = Pt(9.5)
    r2.font.name = "Segoe UI"
    doc.add_paragraph()


# ---------------------------------------------------------------- документ
doc = Document()

style = doc.styles["Normal"]
style.font.name = "Segoe UI"
style.font.size = Pt(10)

sec = doc.sections[0]
sec.top_margin = Cm(1.8)
sec.bottom_margin = Cm(1.8)
sec.left_margin = Cm(1.9)
sec.right_margin = Cm(1.9)

# --- заголовок
t = doc.add_paragraph()
t.paragraph_format.space_after = Pt(2)
r = t.add_run("Сравнение методов промптинга")
r.bold = True
r.font.size = Pt(20)
r.font.name = "Segoe UI"
r.font.color.rgb = INK

para(doc, "Отчёт по эксперименту: пять стилей промпта на четырёх типах задач",
     size=11, space_after=2, muted=True)
para(doc, "500 ответов · 4 домена · модель-судья gemini-4-hydrogen · метрики Ragas",
     size=8.5, space_after=12, muted=True)

# --- постановка
h(doc, "Постановка эксперимента")
para(doc,
     "Взято 400 задач в четырёх доменах: математика, суммаризация, генерация кода "
     "и вопросы-ответы. Каждую задачу модель решила пять раз — пятью разными стилями "
     "промпта при неизменных модели и параметрах:")
bullet(doc, "— только условие задачи, без подсказок. Базовая линия.", "zero_shot ")
bullet(doc, "— условие плюс два-три готовых примера «задача → ответ».", "few_shot ")
bullet(doc, "— требование рассуждать пошагово, показав ход мысли.", "chain_of_thought ")
bullet(doc, "— модель получает роль эксперта в предметной области.", "role_prompting ")
bullet(doc, "— ответ по жёсткому шаблону с фиксированными разделами.", "structured ")
doc.add_paragraph()

para(doc,
     "Полученные ответы оценивались второй моделью (LLM-as-judge) по четырём метрикам: "
     "точность — совпадение по смыслу с эталоном; схожесть — семантическая близость "
     "к эталону; релевантность — отвечает ли текст на заданный вопрос, а не уходит "
     "в сторону; анти-галлюцинации — опираются ли утверждения на исходный контекст.")
para(doc,
     "Объём выборки — 25 заданий на каждый домен, по пять методов на задание, итого "
     "500 оценённых ответов (25% полного датасета). Этого достаточно для разрывов "
     "порядка 0,15–0,20 балла.")

# --- результаты по методам
h(doc, "Результаты по методам")
add_table(
    doc,
    ["Метод", "Точность", "Схожесть", "Релевантность", "Анти-галл."],
    [
        ["few_shot", "0.629", "0.782", "0.682", "0.225"],
        ["chain_of_thought", "0.582", "0.702", "0.837", "0.223"],
        ["zero_shot", "0.576", "0.713", "0.817", "0.239"],
        ["role_prompting", "0.570", "0.712", "0.823", "0.236"],
        ["structured", "0.551", "0.705", "0.845", "0.235"],
    ],
    best={1: "0.629", 2: "0.782", 3: "0.845"},
    worst={1: "0.551", 3: "0.682"},
    widths=[3.4, 2.4, 2.4, 2.8, 2.4],
)
para(doc, "Зелёным — лучшее значение в столбце, красным — худшее. Градация: 0 — худший "
          "результат, 1 — лучший.", size=8, italic=True, muted=True)

# --- по доменам
h(doc, "Точность по доменам")
add_table(
    doc,
    ["Метод", "math", "summarization", "code", "qa"],
    [
        ["few_shot", "0.662", "0.482", "0.551", "0.823"],
        ["chain_of_thought", "0.871", "0.429", "0.484", "0.543"],
        ["role_prompting", "0.867", "0.439", "0.389", "0.585"],
        ["zero_shot", "0.864", "0.415", "0.392", "0.635"],
        ["structured", "0.858", "0.428", "0.455", "0.463"],
    ],
    best={1: "0.871", 2: "0.482", 3: "0.551", 4: "0.823"},
    worst={1: "0.858", 2: "0.415", 3: "0.389", 4: "0.463"},
    widths=[3.4, 2.2, 3.2, 2.2, 2.2],
)

callout(doc, "Главный вывод",
        "Универсально лучшего метода промптинга нет. Разброс по доменам (0,39–0,87) "
        "многократно превышает разброс по методам (0,55–0,63). Тип задачи определяет "
        "результат сильнее, чем выбранный стиль промпта.")

# --- что где лучше
h(doc, "Что где лучше")

h(doc, "Математика — выигрывает пошаговое рассуждение", level=2)
para(doc,
     "Лучший результат у chain_of_thought (0,871). Практически с ним равны "
     "role_prompting (0,867), zero_shot (0,864) и structured (0,858) — эти четыре "
     "метода в пределах шума. Резко проигрывает few_shot (0,662).")

h(doc, "Вопросы-ответы — выигрывают примеры", level=2)
para(doc,
     "few_shot даёт 0,823 против 0,463–0,635 у остальных — самый большой разрыв "
     "во всём эксперименте, почти вдвое относительно худшего метода.")

h(doc, "Код — тоже примеры", level=2)
para(doc,
     "few_shot лидирует (0,551), далее chain_of_thought (0,484), structured (0,455), "
     "zero_shot (0,392) и role_prompting (0,389).")

h(doc, "Суммаризация — методы почти неразличимы", level=2)
para(doc,
     "Точность всех методов лежит в узком коридоре 0,415–0,482, разница на уровне шума. "
     "Осмысленно различаются только анти-галлюцинации: лучший — zero_shot (0,956), "
     "худший — chain_of_thought (0,892).")

h(doc, "Релевантность — где few_shot стабильно проигрывает", level=2)
para(doc,
     "0,682 против 0,831 у остальных. Провал повторяется в трёх доменах из четырёх: "
     "qa (0,602 против ~0,87), суммаризация (0,550 против ~0,70), "
     "математика (0,711 против ~0,89).")

# --- почему
h(doc, "Почему получились такие результаты")

h(doc, "few_shot", level=2)
para(doc,
     "Примеры работают как образец формата ответа. Там, где формат и есть половина "
     "задачи — короткий факт в вопросах-ответах, структура решения в коде — модель "
     "просто повторяет образец и резко прибавляет в точности. На математике тот же "
     "механизм вредит: вместо вывода решения модель копирует форму примера, и цепочка "
     "рассуждения теряется. Отсюда провал до 0,662.")

h(doc, "chain_of_thought", level=2)
para(doc,
     "Помогает только там, где ответ нужно вывести, а не вспомнить, — то есть на "
     "математике. На фактических вопросах пошаговое рассуждение не даёт ничего: "
     "ответ либо известен, либо нет, и лишние шаги только добавляют риск ошибки.")

h(doc, "structured", level=2)
para(doc,
     "Жёсткий шаблон держит ответ в рамках вопроса — отсюда лучшая релевантность "
     "(0,845). Но он же заставляет укладывать содержание в разделы, что на коротких "
     "фактологических вопросах размывает ответ и роняет точность до худшей (0,551).")

h(doc, "zero_shot и role_prompting", level=2)
para(doc,
     "Роль эксперта и её отсутствие дают практически одинаковый результат — разница "
     "0,006 по точности. Это шум: указание роли меняет тон ответа, но не его "
     "правильность.")

callout(doc, "Ключевое наблюдение: точность и релевантность расходятся",
        "У few_shot одновременно лучшая точность (+10% к среднему по остальным методам) "
        "и худшая релевантность (−18%). Причина в стиле ответа: примеры учат отвечать "
        "предельно коротко — «Sunset Boulevard» вместо развёрнутого ответа. Метрика "
        "точности такое поощряет, потому что короткий ответ совпадает с эталоном. "
        "Метрика релевантности наказывает, потому что из односложного ответа нельзя "
        "восстановить исходный вопрос, и судья помечает его как уклончивый. "
        "Вывод: few_shot меняет не качество ответа, а его форму, и две метрики дают "
        "противоположные знаки на одних и тех же данных.")

# --- рекомендации
h(doc, "Рекомендации по применению")
add_table(
    doc,
    ["Домен", "Метод", "Почему"],
    [
        ["Математика", "chain_of_thought", "нужен пошаговый вывод; few_shot противопоказан"],
        ["Вопросы-ответы", "few_shot", "примеры задают формат короткого точного ответа"],
        ["Генерация кода", "few_shot", "примеры задают синтаксис и структуру решения"],
        ["Суммаризация", "zero_shot", "методы равны по точности, но он меньше всех галлюцинирует"],
        ["Критична верность вопросу", "structured", "лучшая релевантность в эксперименте"],
    ],
    widths=[4.0, 4.0, 8.0],
)

# --- ограничения
h(doc, "Ограничения")
bullet(doc,
       "Исходный контекст есть только у задач суммаризации; у математики, кода и "
       "вопросов-ответов он пуст, поэтому метрика там структурно равна нулю и делит "
       "среднее на четыре. Осмысленна она только в разрезе суммаризации.",
       "Анти-галлюцинации в сводной таблице не интерпретировать. ")
bullet(doc,
       "Оценка идёт против эталонного пересказа, а два разных пересказа одного текста "
       "лексически не совпадают почти никогда. Сравнение методов между собой корректно, "
       "абсолютный уровень — нет.",
       "Абсолютные значения по суммаризации занижены самой метрикой. ")
bullet(doc,
       "Достаточно для разрывов 0,15–0,20, недостаточно для различий около 0,01. "
       "Поэтому zero_shot, role_prompting и structured на математике следует считать "
       "равными, а не ранжировать.",
       "Выборка — 25 заданий на домен (25% датасета). ")
bullet(doc,
       "Оценки LLM-as-judge коррелируют с человеческими суждениями, но не совпадают "
       "с ними; для метрик, где важна интонация ответа, возможна систематическая "
       "погрешность.",
       "Судья — тоже модель. ")

# --- футер
p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(10)
r = p.add_run(
    "Методика: Ragas (answer correctness, semantic similarity, answer relevancy, "
    "faithfulness). Судья gemini-4-hydrogen, эмбеддинги BAAI/bge-small-en-v1.5. "
    "Источник данных — 500 оценённых ответов из полного набора 2000 (400 заданий × 5 методов)."
)
r.font.size = Pt(8)
r.font.color.rgb = MUTED
r.font.name = "Segoe UI"

doc.save(OUT)
print("saved:", OUT)
