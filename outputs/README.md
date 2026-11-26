# Эксперимент: размер preference dataset при DPO

Модель: Qwen/Qwen2.5-0.5B-Instruct. Метод: TRL DPOTrainer + LoRA.
Train: 250 / 500 / 1000 / 2000 пар. Validation: 256 одинаковых пар.

## Colab

Откройте DPO_dataset_size.ipynb через https://colab.research.google.com/:
«Файл → Загрузить блокнот». Выберите «Среда выполнения → Сменить среду
выполнения → GPU». Выполните все ячейки. Подтвердите подключение Google
Drive, чтобы результаты сохранялись между сессиями.

Ноутбук сам устанавливает библиотеки, получает модель и данные, обучает
четыре независимых адаптера, сохраняет CSV и график. Платный Colab
не обязателен, но доступность и время работы бесплатного GPU не гарантированы.

## Локально

Для этого Mac создана среда в work/venv. Из корня рабочей папки:

```bash
work/venv/bin/python outputs/dpo_experiment.py --output outputs/local_results
```

На другом компьютере с Python 3.11-3.13:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python dpo_experiment.py --output dpo_results
```

Скрипт автоматически выбирает CUDA, MPS или CPU. Используется float32,
без CUDA-специфичной квантизации. Обычный CPU пригоден для проверки кода,
но обучение на нём может занять существенно больше времени.

Короткая проверка, отдельно от основного эксперимента:

```bash
work/venv/bin/python outputs/dpo_experiment.py --sizes 8 --validation-pairs 4 --output work/quick_check_results
```

## Условия сравнения

- Наборы вложены: первые 250 пар входят в 500, затем в 1000 и 2000.
- Validation отделяется до обучения; дубли prompt исключаются.
- Каждый запуск начинает с одной исходной модели, отдельного LoRA-адаптера.
- Одна эпоха, постоянный learning rate 1e-5, beta 0.1, LoRA rank 8.
- Сохраняются точные ревизии модели и датасета, параметры, версии библиотек.
- Завершённые запуски пропускаются при повторном запуске с теми же параметрами.
- Незавершённый запуск начинается заново; промежуточные checkpoints не сохраняются.

Из UltraFeedback выбираются пары с score_chosen > score_rejected.
Пустые и одинаковые ответы исключаются. Prompt не длиннее 128 токенов,
prompt + любой ответ + EOS не длиннее 384 токенов. Ответы не обрезаются.
Следовательно, результат характеризует эту выборку коротких пар,
а не весь исходный датасет и не только русскоязычные задачи.

При фиксированном числе эпох рост объёма данных увеличивает число шагов
обучения. Этот протокол не отделяет эффект разнообразия данных от эффекта
большего количества вычислений. Для более надёжного результата:

```bash
work/venv/bin/python outputs/dpo_experiment.py --seeds 42 43 44 --output outputs/three_seed_results
```

Один seed даёт предварительный результат; три seed дают сравнение разброса,
но сами по себе не доказывают статистическую значимость.

## Результаты

В папке результатов появятся:

- results.csv / results.json: pairs, eval_loss, preference_accuracy, число шагов и время;
- comparison.png: графики двух метрик;
- config.json: параметры, версии библиотек и ревизии источников;
- data.json: точные train/validation-пары и хэши prompt;
- pairs_N_seed_S/: LoRA-адаптер, tokenizer, метрики и журнал обучения.

Validation DPO loss: меньше лучше. Preference accuracy: доля validation-пар,
в которых reward chosen выше reward rejected относительно исходной модели.
Это метрика DPO, а не человеческая оценка качества сгенерированных ответов.
Зависимость не обязана быть монотонной; вывод пишется после получения чисел.

## Источники

- https://huggingface.co/docs/trl/v0.23.1/dpo_trainer
- https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized
