from pathlib import Path
import nbformat

root = Path(__file__).resolve().parents[1]
source = (root / "outputs/dpo_experiment.py").read_text()
source = source.rsplit('if __name__ == "__main__":', 1)[0]
requirements = (root / "outputs/requirements.txt").read_text().splitlines()
notebook = nbformat.v4.new_notebook()
notebook.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}, "colab": {"name": "DPO_dataset_size.ipynb"}}
notebook.cells = [
    nbformat.v4.new_markdown_cell("# Размер preference dataset при DPO\n\nЭксперимент: 250, 500, 1000, 2000 пар; Qwen2.5-0.5B-Instruct + LoRA. "
                                "Результаты появятся после обучения. В Colab выберите среду с GPU и выполните все ячейки."),
    nbformat.v4.new_markdown_cell("## Метод\n\nНаборы вложены друг в друга; 256 validation-пар одинаковы во всех запусках и не пересекаются с train по prompt. "
                                "Каждый адаптер обучается с исходной модели, одна эпоха, lr=1e-5, beta=0.1, LoRA rank=8. "
                                "Длинные примеры и пары с равными оценками исключаются, ответы не обрезаются. "
                                "Поэтому вывод относится к коротким парам UltraFeedback с выраженным предпочтением.\n\n"
                                "При одинаковом числе эпох большие наборы дают больше шагов: это сравнение объёма данных при фиксированных эпохах, "
                                "а не при одинаковых затратах вычислений. Один seed даёт предварительный результат; для устойчивости задайте [42, 43, 44]. "
                                "Preference accuracy означает долю пар с положительной разницей DPO rewards и не равна качеству ответов по оценке человека.\n\n"
                                "Источники: [DPOTrainer](https://huggingface.co/docs/trl/v0.23.1/dpo_trainer), "
                                "[модель](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), "
                                "[данные](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized)."),
    nbformat.v4.new_markdown_cell("## Установка"),
    nbformat.v4.new_code_cell("%pip install -q " + " ".join(requirements)),
    nbformat.v4.new_markdown_cell("## Сохранение результатов\n\nВ Colab результаты сохраняются на Google Drive, чтобы пережить отключение среды. "
                                "Подключение Drive требует подтверждения вашего аккаунта. Локально используется папка dpo_results."),
    nbformat.v4.new_code_cell("import os\nfrom pathlib import Path\ntry:\n    from google.colab import drive\nexcept ImportError:\n    RESULT_DIR = Path(os.environ.get('DPO_RESULTS_DIR', 'dpo_results'))\nelse:\n    drive.mount('/content/drive')\n    RESULT_DIR = Path('/content/drive/MyDrive/dpo_dataset_size_results')"),
    nbformat.v4.new_markdown_cell("## Реализация"),
    nbformat.v4.new_code_cell(source),
    nbformat.v4.new_markdown_cell("## Обучение\n\nЗавершённые запуски пропускаются при повторном запуске. Если меняете параметры, используйте новую папку результатов."),
    nbformat.v4.new_code_cell("args = argparse.Namespace(sizes=[250, 500, 1000, 2000], seeds=[42], epochs=1.0,\n"
                             "                          validation_pairs=256, max_length=384, max_prompt_length=128, output=RESULT_DIR)\n"
                             "results = run(args)"),
    nbformat.v4.new_markdown_cell("## Результаты"),
    nbformat.v4.new_code_cell("import pandas as pd\nfrom IPython.display import display, Image\n"
                             "display(pd.DataFrame(results))\ndisplay(Image(filename=str(RESULT_DIR / 'comparison.png')))"),
    nbformat.v4.new_markdown_cell("## Интерпретация\n\nСравните validation DPO loss (меньше лучше) и preference accuracy (больше лучше). "
                                "Не предполагается, что рост числа пар обязательно улучшит обе метрики. "
                                "При нескольких seed сравнивайте средние и разброс; один запуск не позволяет сделать уверенный вывод о закономерности. "
                                "CSV, график, параметры, точные версии модели и датасета, выборка и LoRA-адаптеры сохраняются в папке результатов."),
]
notebook.cells[0].source = (
    "> Историческая серия при одной эпохе: объём данных и шаги меняются вместе. "
    "Для контроля при одинаковых обновлениях и парной статистики см. "
    "[DPO_revision_analysis.ipynb](DPO_revision_analysis.ipynb) и "
    "[исправленный отчёт](latex_report/report.pdf).\n\n" + notebook.cells[0].source
)
nbformat.validate(notebook)
nbformat.write(notebook, root / "outputs/DPO_dataset_size.ipynb")
