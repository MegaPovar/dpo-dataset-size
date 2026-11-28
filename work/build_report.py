import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if (root / "outputs/revision_results/statistics.json").exists():
    import runpy
    runpy.run_path(str(root / "work/build_revision_report.py"), run_name="__main__")
    raise SystemExit(0)
folder = root / "outputs/local_results"
rows = sorted(json.loads((folder / "results.json").read_text()), key=lambda x: x["pairs"])
assert [row["pairs"] for row in rows] == [250, 500, 1000, 2000]
assert all(row["validation_pairs"] == 256 for row in rows)
assert all(abs(row["preference_accuracy"] * 256 - round(row["preference_accuracy"] * 256)) < 1e-5 for row in rows)
table = "| Train pairs | Validation DPO loss | Preference accuracy | Steps | Minutes |\n|---:|---:|---:|---:|---:|\n"
for row in rows:
    table += f"| {row['pairs']} | {row['eval_loss']:.6f} | {row['preference_accuracy']:.2%} | {row['optimizer_steps']} | {row['seconds']/60:.1f} |\n"
best_loss = min(rows, key=lambda x: x["eval_loss"])
best_accuracy = max(rows, key=lambda x: x["preference_accuracy"])
text = f"""# Размер preference dataset при DPO

Эксперимент выполнен локально на MacBook Pro, Apple M2 Max, 64 ГБ памяти.
Модель Qwen2.5-0.5B-Instruct, TRL DPOTrainer, PEFT LoRA.
Все четыре запуска завершены; seed 42, одна эпоха на каждом наборе.

## Полученные результаты

{table}

В этом запуске validation DPO loss последовательно снижался с ростом
числа пар. Preference accuracy менялась немонотонно и выросла между
250 и 2000 парами всего на {(rows[-1]['preference_accuracy']-rows[0]['preference_accuracy'])*100:.2f} процентного пункта.
При одной эпохе увеличение набора улучшило loss заметнее, чем accuracy.

Время приведено справочно, а не как контролируемый тест скорости:
при длительном запуске оптимизировалась очистка GPU-кэша.

![Метрики DPO](local_results/comparison.png)

Минимальный validation DPO loss получен на {best_loss['pairs']} парах:
{best_loss['eval_loss']:.6f}. Максимальная preference accuracy получена
на {best_accuracy['pairs']} парах: {best_accuracy['preference_accuracy']:.2%}.

Это результат одного seed на одной validation-выборке. Он не доказывает,
что найденный объём оптимален для других моделей, датасетов или запусков.
Preference accuracy измеряет относительные DPO rewards на выбранных парах,
а не качество ответов по человеческой оценке.

## Протокол

Train-наборы вложены друг в друга. 256 validation-пар одинаковы во всех
запусках и не пересекаются с train по prompt. Каждый запуск начинает
обучение с исходной модели и нового адаптера. lr=1e-5, beta=0.1,
LoRA rank=8, alpha=16, target_modules=q_proj/v_proj. Батч 1 пара,
накопление градиентов 8 шагов; float32, GPU MPS.

Источник: trl-lib/ultrafeedback_binarized, train split. Из потока с seed
2026 и shuffle buffer 5000 выбираются 2256 подходящих уникальных prompt.
Первые 256 пар выделяются в validation, остальные 2000 в train.
Равные оценки, одинаковые и пустые ответы исключены. Prompt не длиннее
128 токенов; prompt + любой ответ + EOS не длиннее 384 токенов.
Обрезки ответов нет. Вывод относится к коротким парам с выраженным
предпочтением, а не ко всему исходному датасету.

При фиксированных эпохах больше пар означает больше шагов обучения.
Результат отражает совместное изменение объёма данных и числа шагов.
Для сравнения при одинаковом вычислительном бюджете нужен отдельный
эксперимент с фиксированным числом шагов.

## Воспроизводимость

Точные ревизии источников, версии библиотек и параметры сохранены в
local_results/config.json. Выборка сохранена в local_results/data.json.
Числа доступны в local_results/results.csv. Адаптеры и журналы сохранены
в папках local_results/pairs_N_seed_42.

Для повторения используйте dpo_experiment.py и requirements.txt
или DPO_dataset_size.ipynb в Colab. Ноутбук подготовлен для повторного
запуска; приведённые здесь результаты получены локальным скриптом.

## Источники

- [TRL DPOTrainer](https://huggingface.co/docs/trl/v0.23.1/dpo_trainer)
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [UltraFeedback](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized)
"""
(root / "outputs/results_report.md").write_text(text, encoding="utf-8")
