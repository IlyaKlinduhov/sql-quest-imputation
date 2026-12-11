"""Build the PDF report and a notebook from the saved experimental results."""

from __future__ import annotations

import base64
from pathlib import Path
import json

import matplotlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak


ROOT = Path(__file__).resolve().parent
LABELS = {"Median": "Медиана", "KNN": "KNN", "IterativeRF": "Iterative + RF"}


def build_pdf():
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DejaVu", str(font_dir / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(font_dir / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold")
    styles = getSampleStyleSheet()
    for style in styles.byName.values():
        style.fontName = "DejaVu"
    styles.add(ParagraphStyle("BodyRU", fontName="DejaVu", fontSize=10.2, leading=15, spaceAfter=8))
    styles.add(ParagraphStyle("SmallRU", fontName="DejaVu", fontSize=8.2, leading=11, spaceAfter=6))
    styles.add(ParagraphStyle("CellRU", fontName="DejaVu", fontSize=8.3, leading=11))
    styles.add(ParagraphStyle("HeadRU", fontName="DejaVu-Bold", fontSize=14, leading=19, spaceAfter=12))
    styles.add(ParagraphStyle("TitleRU", fontName="DejaVu-Bold", fontSize=19, leading=26, spaceAfter=16))
    styles.add(ParagraphStyle("CaptionRU", fontName="DejaVu", fontSize=8.6, leading=12, spaceAfter=10, alignment=TA_CENTER))
    summary = pd.read_csv(ROOT / "results_summary.csv")
    metadata = json.loads((ROOT / "metadata.json").read_text(encoding="utf-8"))
    baseline = pd.read_csv(ROOT / "baseline.csv").iloc[0]
    data = pd.read_csv(ROOT / "students.csv")
    story = []

    def p(text, style="BodyRU"):
        story.append(Paragraph(text, styles[style]))

    def h(text):
        p(text, "HeadRU")

    def table(rows, widths, font_size=8.3):
        items = [[Paragraph(str(c), styles["CellRU"]) for c in r] for r in rows]
        result = Table(items, colWidths=widths, repeatRows=1, hAlign="LEFT")
        result.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9eff3")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c8d1d8")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fa")]),
        ]))
        story.append(result)
        story.append(Spacer(1, 10))

    def figure(name, caption, max_height=235):
        picture = Image(str(ROOT / "figures" / f"{name}.png"))
        ratio = min(491 / picture.imageWidth, max_height / picture.imageHeight)
        picture.drawWidth = picture.imageWidth * ratio
        picture.drawHeight = picture.imageHeight * ratio
        story.append(picture)
        p(caption, "CaptionRU")

    p("Сравнительный анализ методов импутации пропущенных данных в телеметрии адаптивного SQL-квеста", "TitleRU")
    p("Экспериментальная часть проекта. Декабрь 2026 года.", "SmallRU")
    h("1. Цель и структура данных")
    p("Сравнить восстановление недоступных значений учебной телеметрии тремя методами "
      "и проверить, как выбор метода связан с качеством дерева решений, определяющего "
      "состояние освоения темы SQL. Все численные результаты получены запуском кода; данные синтетические.")
    p(f"Выборка: <b>{len(data)} строк</b>. Одна строка соответствует независимой сессии решения задания. "
      "Исходный файл <b>students.csv</b> содержит пять признаков и целевой класс, пропусков в нём нет.")
    table([
        ["Поле", "Содержание"],
        ["difficulty", "Порядковая сложность задания: 1, 2 или 3"],
        ["time_sec", "Время решения в секундах, допустимый диапазон 20–1800"],
        ["attempts", "Число отправок решения: 1–10"],
        ["errors", "Число неудачных отправок: 0–attempts"],
        ["hints_used", "Число использованных подсказок: 0–6"],
        ["target_class", "освоено / нужна практика / повторить тему"],
    ], [106, 385])
    counts = data.target_class.value_counts()
    p("Распределение классов: " + "; ".join(f"«{name}» — {int(counts[name])}" for name in ["освоено", "нужна практика", "повторить тему"]) + ".")
    p("Навык и сложность порождают связанные попытки, ошибки и подсказки; время зависит также от этих показателей. "
      "Метки созданы до внесения пропусков по условной экспертной формуле с небольшим шумом. "
      "Формула и seed=42 приведены в README и experiment.py. Это модель предметной области, а не экспертно проверенная педагогическая шкала.")

    story.append(PageBreak())
    h("2. Протокол и параметры моделей")
    p("Разбиение 80/20 со стратификацией и seed=42 фиксирует <b>720 обучающих и 180 тестовых строк</b>. "
      "Для всех методов, уровней и повторов состав теста один и тот же. Преобразования обучаются только на train; "
      "в тесте используется transform. Целевой класс импутерам не передаётся.")
    p("В пяти повторах (seed маски 1000–1004) независимо от значений выбираются ячейки пяти признаков. "
      "Из 4500 ячеек скрываются ровно 450, 900 и 1350 — <b>MCAR 10%, 20%, 30%</b>. "
      "Маски уровней вложены; все методы получают одинаковые маски. Это случайная выборка ячеек без возвращения с фиксированным размером; доли в столбцах и в train/test могут отличаться от номинальных.")
    table([
        ["Модель", "Параметры"],
        ["SimpleImputer", "strategy='median'"],
        ["KNNImputer", "k=5, weights='distance', nan_euclidean"],
        ["IterativeImputer", "max_iter=10, tol=0.001, initial_strategy='median', sample_posterior=False"],
        ["RandomForestRegressor", "60 деревьев, max_depth=10, min_samples_leaf=3, n_jobs=1, seed 42–46"],
        ["DecisionTreeClassifier", "Gini, max_depth=5, min_samples_leaf=8, random_state=42"],
    ], [145, 346])
    p("Перед импутацией StandardScaler оценивает масштаб по наблюдаемым значениям неполного train и сохраняет NaN. "
      "Это предотвращает доминирование секунд в расстояниях KNN. После восстановления возвращается исходный масштаб; "
      "дробные оценки не округляются, наблюдаемые ячейки сохраняются точно.")
    p("<b>MAE</b> — среднее абсолютное отклонение; <b>RMSE</b> — корень из среднего квадрата отклонения. "
      "Основные ошибки вычисляются <b>только по искусственно скрытым ячейкам test</b>. "
      "Дополнительные столбцы *_all_hidden оценивают все скрытые ячейки train+test. "
      "NMAE/NRMSE делят отклонение каждого признака на его σ по наблюдаемому train.")
    p("Время: perf_counter для fit_transform(train) + transform(test) импутера. "
      "Масштабирование, файлы и классификатор в него не включены; CPU-пулы ограничены одним потоком. "
      "Accuracy и F1 macro оцениваются по всем 180 тестовым строкам. Гиперпараметры заданы заранее.")

    story.append(PageBreak())
    h("3. Качество восстановления")
    figure("01_imputation_errors", "Рисунок 1. MAE и RMSE в исходных единицах, среднее ± SD по пяти маскам.")
    p("Общие MAE/RMSE усредняют признаки разных единиц и потому преимущественно отражают ошибку времени решения. "
      "Нормированные ошибки ниже учитывают масштаб всех пяти признаков.")
    figure("02_normalized_errors", "Рисунок 2. Нормированные ошибки; σ рассчитана только на наблюдаемом train.")
    p("Линии показывают средние значения, отрезки — выборочное стандартное отклонение. "
      "Это вариация масок и seed леса при фиксированных данных и тесте, а не доверительный интервал. "
      "Различие средних само по себе не доказывает статистическую значимость.")

    story.append(PageBreak())
    h("4. Время и ошибки по отдельным признакам")
    figure("03_runtime", "Рисунок 3. Время обучения и применения импутера, логарифмическая шкала.", max_height=245)
    figure("05_errors_by_feature", "Рисунок 4. Средняя NRMSE каждого признака; меньше — лучше.", max_height=245)
    p("Число деревьев и раундов IterativeImputer ограничивают вычислительный бюджет. "
      f"Предупреждение о недостижении критерия ранней остановки зарегистрировано в {metadata['n_convergence_warnings']} запусках. "
      "В этих случаях использован результат после десяти раундов; сходимость не предполагается. "
      "IterativeImputer с лесом — последовательная модельная импутация, без заявления о полном совпадении с исходным missForest.")

    story.append(PageBreak())
    h("5. Качество классификации")
    p(f"Контроль на полных данных: <b>Accuracy={baseline.accuracy:.3f}</b>, "
      f"<b>F1 macro={baseline.f1_macro:.3f}</b>. Дерево решений и split одинаковы во всех сравнениях. "
      "F1 macro — равное среднее F1 трёх классов, zero_division=0; F1 weighted дополнительно сохранён в CSV.")
    figure("04_classification", "Рисунок 5. Accuracy и F1 macro; пунктир — данные без пропусков.")
    figure("06_confusion_matrices", "Рисунок 6. Один иллюстративный повтор при MCAR 30%, а не усреднение матриц.")
    p("Уменьшение ошибки восстановления не гарантирует максимальный F1: импутер оптимизирует значения признаков, "
      "а дерево — разделение классов. Матрицы показывают распределение ошибок между учебными состояниями; "
      "основной вывод о классификации следует делать по средним пяти повторов.")

    story.append(PageBreak())
    h("6. Итоговые результаты и воспроизведение")
    rows = [["MCAR", "Метод", "MAE", "RMSE", "NRMSE", "Время, с", "Acc.", "F1 macro"]]
    for _, r in summary.sort_values(["missing_rate", "method"]).iterrows():
        rows.append([f"{r.missing_rate:.0%}", LABELS[r.method], f"{r.mae_mean:.2f}", f"{r.rmse_mean:.2f}",
                     f"{r.nrmse_mean:.3f}", f"{r.runtime_sec_mean:.4f}", f"{r.accuracy_mean:.3f}", f"{r.f1_macro_mean:.3f}"])
    table(rows, [44, 96, 50, 52, 56, 65, 60, 67])
    p("Таблица 1. Средние значения по пяти повторам. SD и подробные замеры — в results_summary.csv и results.csv.", "SmallRU")
    for level in [0.1, 0.2, 0.3]:
        selected = summary[summary.missing_rate == level]
        recovery = selected.loc[selected.nrmse_mean.idxmin()]
        predictive = selected.loc[selected.f1_macro_mean.idxmax()]
        p(f"При MCAR {level:.0%} минимальная средняя NRMSE у <b>{LABELS[recovery.method]}</b> "
          f"({recovery.nrmse_mean:.3f}), максимальная средняя F1 macro у <b>{LABELS[predictive.method]}</b> "
          f"({predictive.f1_macro_mean:.3f}).")
    p("<b>Ограничения.</b> Данные и разметка синтетические; проверены один датасет, один split и только MCAR. "
      "Разметка задана формулой, поэтому результаты не подтверждают педагогическую валидность и не переносятся напрямую "
      "на реальных студентов, MAR/MNAR, повторные сессии и временной дрейф. Замеры времени зависят от компьютера и фоновой нагрузки.")
    p("<b>Файлы.</b> students.csv — исходная выборка; missing_data/ — пропуски и маски; imputed_data/ — примеры "
      "восстановления; results.csv — 45 запусков; results_per_feature.csv — ошибки по признакам; predictions.csv — "
      "прогнозы; split.csv — единый состав train/test; figures/ — шесть PNG и шесть SVG.")
    p("<b>Запуск.</b> Python 3.12: установить зависимости из requirements.txt, выполнить experiment.py, затем "
      "verify_results.py. Проверка повторно вычисляет ошибки по сохранённым восстановленным значениям и Accuracy/F1 "
      "по сохранённым прогнозам. Для пересборки этого PDF используется make_report.py.")
    p("Из учебных референсов использованы предметная область SQL-квеста, структура выборки, дерево решений, "
      "контроль без пропусков и матрицы ошибок. Сценарий MCAR отражает недоступность отдельных значений телеметрии. "
      "Технические источники: <link href='https://scikit-learn.org/stable/modules/impute.html' color='#176b8c'>" 
      "scikit-learn, Imputation of missing values</link>; <link href='https://scikit-learn.org/stable/common_pitfalls.html#data-leakage' "
      "color='#176b8c'>Common pitfalls, Data leakage</link>.", "SmallRU")

    def footer(canvas, doc):
        canvas.setFont("DejaVu", 8)
        canvas.setFillColor(colors.HexColor("#667780"))
        canvas.drawString(18 * mm, 12 * mm, "Адаптивный SQL-квест. Эксперимент на синтетических данных")
        canvas.drawRightString(A4[0] - 18 * mm, 12 * mm, str(doc.page))

    doc = SimpleDocTemplate(str(ROOT / "report.pdf"), pagesize=A4,
                            rightMargin=18*mm, leftMargin=18*mm, topMargin=18*mm,
                            bottomMargin=20*mm, title="Импутация телеметрии SQL-квеста",
                            author="", subject="Сравнительный эксперимент MCAR")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def build_notebook():
    import nbformat as nbf
    from nbformat.v4 import new_code_cell, new_markdown_cell, new_output
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.12"}}
    data = pd.read_csv(ROOT / "students.csv")
    summary = pd.read_csv(ROOT / "results_summary.csv")
    cells = [new_markdown_cell(
        "# Импутация телеметрии адаптивного SQL-квеста\n\n"
        "900 синтетических строк, пять признаков, три класса. MCAR 10/20/30%, три метода, пять повторов. "
        "Ниже уже сохранены результаты выполненного эксперимента. Для повторного запуска измените RUN_EXPERIMENT на True. "
        "Запускайте notebook из корня проекта после установки requirements.txt. Подробный протокол — в README.md."),
        new_code_cell("from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image\n"
                      "from experiment import run_experiment\nfrom threadpoolctl import threadpool_limits\n\nROOT = Path.cwd()\n"
                      "assert (ROOT / 'experiment.py').exists(), 'Откройте notebook из корня проекта'",
                      execution_count=1),
        new_code_cell("RUN_EXPERIMENT = False  # True: заново выполнить все 45 запусков\n"
                      "if RUN_EXPERIMENT:\n    with threadpool_limits(limits=1):\n        run_experiment(ROOT, n_rows=900, repeats=5)\n"
                      "else:\n    print('Показаны сохранённые результаты реального запуска; повторный запуск отключён.')",
                      execution_count=2, outputs=[new_output("stream", name="stdout", text="Показаны сохранённые результаты реального запуска; повторный запуск отключён.\n")]),
        new_markdown_cell("## Исходные данные\n\nРазметка фиксируется до внесения пропусков и не участвует в импутации."),
        new_code_cell("students = pd.read_csv(ROOT / 'students.csv')\ndisplay(students.head())\nprint(students.shape)\nprint(students.target_class.value_counts())",
                      execution_count=3, outputs=[new_output("display_data", data={"text/html": data.head().to_html(index=False), "text/plain": data.head().to_string(index=False)}),
                                                  new_output("stream", name="stdout", text=f"{data.shape}\n{data.target_class.value_counts().to_string()}\n")]),
        new_markdown_cell("## Сравнение методов\n\nОшибки только по скрытым ячейкам теста; Accuracy/F1 — по всем 180 строкам фиксированного теста. "
                          "Общие MAE/RMSE имеют смешанные единицы; NRMSE и таблица по признакам учитывают масштаб."),
        new_code_cell("summary = pd.read_csv(ROOT / 'results_summary.csv')\n"
                      "display(summary[['missing_rate', 'method', 'mae_mean', 'rmse_mean', 'nrmse_mean', 'runtime_sec_mean', 'accuracy_mean', 'f1_macro_mean']])",
                      execution_count=4, outputs=[new_output("display_data", data={"text/html": summary[["missing_rate", "method", "mae_mean", "rmse_mean", "nrmse_mean", "runtime_sec_mean", "accuracy_mean", "f1_macro_mean"]].to_html(index=False),
                                                                                 "text/plain": summary.to_string(index=False)})])]
    figure_titles = ["MAE и RMSE", "Нормированные ошибки", "Время импутации", "Accuracy и F1 macro", "Ошибка по признакам", "Матрицы ошибок"]
    for index, (picture, title) in enumerate(zip(sorted((ROOT / "figures").glob("*.png")), figure_titles), start=5):
        cells.append(new_markdown_cell(f"## {title}"))
        cells.append(new_code_cell(f"display(Image(filename=str(ROOT / 'figures' / '{picture.name}'), width=760))",
                                   execution_count=index, outputs=[new_output("display_data", data={"image/png": base64.b64encode(picture.read_bytes()).decode(), "text/plain": title})]))
    cells += [new_markdown_cell("## Проверка и выводы\n\n"
                               "Проверяем точные доли пропусков, одинаковые маски, сохранность наблюдаемых значений, "
                               "ошибки по скрытым ячейкам и метрики по прогнозам. Выводы и ограничения — в REPORT.md и report.pdf."),
              new_code_cell("from verify_results import main\nmain(ROOT)", execution_count=None)]
    nb.cells = cells
    nbf.validate(nb)
    nbf.write(nb, ROOT / "experiment.ipynb")


if __name__ == "__main__":
    build_pdf()
    build_notebook()
    print("Created report.pdf and experiment.ipynb from saved results.")
