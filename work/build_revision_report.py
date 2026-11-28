"""Build revised public report/charts from measured outputs; preserve local private title/team."""
from pathlib import Path
import json
import re
import shutil

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'outputs'


def section(text, name, replacement):
    pattern = r'\\section\{' + re.escape(name) + r'\}.*?(?=\\section\{|\\begin\{spacing\}\{1\}\n\\begin\{thebibliography\}|\Z)'
    result, count = re.subn(pattern, lambda _: '\\section{' + name + '}\n' + replacement.strip() + '\n\n', text, flags=re.S)
    assert count == 1, (name, count)
    return result


def number(x, n=6):
    return f'{x:.{n}f}'.replace('.', ',')


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    old = json.loads((OUT / 'local_results/results.json').read_text())
    rev = OUT / 'revision_results'
    control = json.loads((rev / 'pairs_250_repeat_8_seed_42/result.json').read_text())
    stats = json.loads((rev / 'statistics.json').read_text())
    audit = json.loads((rev / 'selection_audit.json').read_text())
    assert audit['verified_exact_replay']
    primary, original, extra = stats['contrasts']
    ac = primary['correct']
    lc = primary['loss']
    ci_accuracy = 'от ' + number(ac['ci95'][0] * 100, 2) + ' до ' + number(ac['ci95'][1] * 100, 2)
    ci_loss = 'от ' + number(lc['ci95'][0]) + ' до ' + number(lc['ci95'][1])
    p = primary['mcnemar']['exact_two_sided_p']
    accuracy_supported = ac['ci95'][0] > 0 and p < .05
    loss_supported = lc['ci95'][1] < 0
    if accuracy_supported:
        accuracy_conclusion = 'На этой validation-выборке обнаружено преимущество 2000 уникальных пар по accuracy при равном числе обновлений.'
    else:
        accuracy_conclusion = 'Статистически убедительное преимущество 2000 уникальных пар по accuracy при равном числе обновлений не установлено.'
    if loss_supported:
        loss_conclusion = 'Парный интервал разности loss целиком ниже нуля: при фиксированном бюджете на выбранной validation loss ниже у варианта с 2000 уникальных пар.'
    else:
        loss_conclusion = 'Парный интервал разности loss не подтверждает снижение loss у варианта с 2000 уникальных пар при фиксированном бюджете.'
    conclusion = accuracy_conclusion + ' ' + loss_conclusion
    summary_rows = [{**r, 'regime': 'one_epoch', 'presentations': r['pairs'], 'unique_pairs': r['pairs']} for r in old]
    summary_rows.append({'regime': 'fixed_updates_control', 'unique_pairs': 250,
                         'presentations': 2000, 'optimizer_steps': 250,
                         'eval_loss': control['eval_loss'], 'preference_accuracy': control['preference_accuracy'], 'seed': 42})
    pd.DataFrame(summary_rows).to_csv(rev / 'summary.csv', index=False)

    # Panel 1 explicitly displays the confounded original protocol; panel 2 the controlled contrast.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout='constrained')
    x = [r['pairs'] for r in old]
    axes[0].plot(x, [r['eval_loss'] for r in old], 'o-', color='#20594f', label='Original: one epoch')
    axes[0].scatter([250], [control['eval_loss']], marker='s', s=80, color='#a3384c', label='250 unique, repeated 8x')
    axes[0].plot([250, 2000], [control['eval_loss'], old[-1]['eval_loss']], '--', color='#a3384c', label='250 updates / 2000 presentations')
    axes[0].set(xlabel='Unique training pairs', ylabel='Validation DPO loss', xticks=x,
                title='Data diversity and training budget')
    axes[0].legend(fontsize=8)
    changes = [ac['difference'] * 100, lc['difference'] * 100]
    cis = [np.array(ac['ci95']) * 100, np.array(lc['ci95']) * 100]
    for i, (value, ci) in enumerate(zip(changes, cis)):
        axes[1].errorbar(value, i, xerr=[[value-ci[0]], [ci[1]-value]], fmt='o', capsize=6,
                         color=['#a3384c', '#20594f'][i])
    axes[1].axvline(0, color='gray', linewidth=1)
    axes[1].set(yticks=[0, 1], yticklabels=['Accuracy (percentage points)', 'DPO loss (x 0.01)'],
                xlabel='2000 unique minus 250 unique (repeated)',
                title='Equal 250 updates: paired 95% intervals', ylim=(-.6, 1.6))
    for a in axes:
        a.grid(alpha=.2)
    fig.savefig(rev / 'controlled_comparison.png', dpi=190)
    plt.close(fig)
    shutil.copy2(rev / 'controlled_comparison.png', OUT / 'latex_report/images/controlled_comparison.png')

    texpath = OUT / 'latex_report/main.tex'
    text = texpath.read_text()
    text = section(text, 'Исследовательский вопрос', r'''
Как число уникальных пар chosen/rejected влияет на DPO-адаптацию Qwen2.5-0.5B-Instruct? Исходная серия на 250, 500, 1000 и 2000 парах при одной эпохе дополнена контролем при фиксированных 250 обновлениях оптимизатора и 2000 предъявлениях пар. Исследуются validation DPO loss и preference accuracy; оценка неопределённости проводится попарно на общей validation из 256 запросов.
''')
    text = section(text, 'Гипотеза', r'''
Более разнообразный набор предпочтений может улучшить обобщение при одинаковом числе обновлений. Исходное сравнение при одной эпохе одновременно меняет объём данных и число шагов и само по себе не проверяет эту гипотезу. Основное дополнительное сравнение: 250 уникальных пар с восемью повторениями против 2000 уникальных пар с одним предъявлением каждой. Гипотеза оценивается отдельно по loss и accuracy; отсутствие значимого различия не трактуется как доказательство равенства.
''')
    counts = audit['rejected_first_failure']
    reasons = [
        ('score_not_strictly_higher', 'Оценка chosen не выше rejected'),
        ('context_mismatch_or_short_conversation', 'Несовпадающий или короткий контекст'),
        ('final_role_not_assistant', 'Последняя роль не assistant'),
        ('empty_or_identical_answers', 'Пустые или одинаковые ответы'),
        ('prompt_over_128_tokens', 'Prompt длиннее 128 токенов'),
        ('sequence_over_384_tokens', 'Полная последовательность длиннее 384 токенов'),
        ('duplicate_accepted_prompt', 'Повтор ранее принятого prompt'),
    ]
    count_rows = '\n'.join(label + ' & ' + str(counts.get(key, 0)) + r'\\' for key, label in reasons)
    data_section = r'''
Использован готовый набор UltraFeedback binarized, split \texttt{train}~\cite{binary}. Идентификатор источника:
\begin{quote}\small\ttfamily trl-lib/ultrafeedback\_binarized\end{quote}
UltraFeedback содержит ответы языковых моделей с автоматическими оценками GPT-4~\cite{ultra}; новые ответы в проекте не генерировались. Это не независимая человеческая разметка.

\textbf{Алгоритм формирования выборки} в Datasets 4.1.1:
\begin{enumerate}
\item Загружается поток \texttt{train} из зафиксированной ревизии; вызывается \texttt{shuffle} с seed 2026 и буфером 5000. Далее записи обрабатываются строго в выдаваемом порядке. Это буферное, а не полное равномерное перемешивание корпуса.
\item Отклоняется запись с \texttt{score\_chosen <= score\_rejected}. Аудит дополнительно подтвердил конечность всех просмотренных оценок.
\item Требуется не менее двух сообщений в chosen и полное равенство списков сообщений chosen/rejected до последнего сообщения. Оба последних сообщения должны иметь роль \texttt{assistant}.
\item Общий контекст преобразуется chat template исходного tokenizer. Включён параметр \texttt{add\_generation\_}\allowbreak\texttt{prompt=True}. Последние сообщения дают тексты ответов. Пустые после \texttt{strip()} либо точно одинаковые ответы отклоняются; сохраняемые тексты не изменяются.
\item Prompt и ответы токенизируются раздельно с \texttt{add\_special\_tokens=False}. Отклоняются prompt длиннее 128 токенов, затем пары, для которых длина prompt плюс максимальная длина ответа плюс один EOS превышает 384. Обрезка не применяется.
\item Для прошедшего фильтры prompt вычисляется SHA-256 точного текста. Если этот хэш уже был среди принятых записей, пара отклоняется; иначе добавляется в конец списка. Фильтры применяются с остановкой на первой неудаче.
\item Отбор прекращается немедленно после 2256 принятых записей. Первые 256 становятся validation, последующие 2000 --- train. Повторного перемешивания, стратификации или случайного разбиения после этого нет. Train-поднаборы --- первые 250, 500, 1000 и 2000 строк.
\end{enumerate}
Повторный проход по потоку точно воспроизвёл все тексты и хэши исходного \texttt{data.json}: просмотрено 9338 записей, принято 2256, исключено 7082. Ниже указана первая причина исключения, поэтому категории не пересекаются.
\begin{table}[H]\centering\small
\caption{Аудит последовательного отбора}
\begin{tabular}{p{11.8cm}r}\toprule
Причина исключения & Записей\\\midrule
''' + count_rows + r'''
\bottomrule\end{tabular}\end{table}
Точный манифест содержит позицию каждой принятой записи в перемешанном потоке, её порядковый номер, хэш, длины и назначение train/validation. Пересечений точных prompt между частями нет; семантические дубли не проверялись. Отдельного test нет. Отбор по длине и буферное перемешивание ограничивают выводы этой популяцией коротких пар.
'''
    text = section(text, 'Данные', data_section)
    text = section(text, 'Методика эксперимента', r'''
\subsection*{Общие настройки}
Исходная серия включает четыре запуска при одной эпохе и seed 42. Каждый начинается с одних базовых весов и нового LoRA-адаптера. Постоянны validation, float32, eager attention, sigmoid DPO loss, $\beta=0{,}1$, learning rate $10^{-5}$ без warmup, \texttt{adamw\_torch}, LoRA $r=8$, $\alpha=16$, \texttt{q\_proj}/\texttt{v\_proj}, \texttt{bias=none}. Микробатч --- одна пара, накопление градиента --- восемь. Gradient checkpointing выключен. Заданный LoRA dropout 0,05 фактически отключается параметром TRL \texttt{disable\_dropout=True}. Reference log probabilities вычисляются заранее, батчем 4. Ускоритель --- MPS на Apple M2 Max, 64 ГБ памяти.

\subsection*{Дополнительный контроль}
Первые 250 train-пар конкатенируются восемь раз: получается виртуальный набор из 2000 строк и 250 уникальных запросов. DPOTrainer перемешивает этот набор стандартным sampler и проходит его одну эпоху. Каждая исходная пара предъявляется восемь раз; ровно 2000 микробатчей дают 250 полных обновлений. Все общие настройки и seed сохраняются. Сравнивается сохранённый исходный запуск на 2000 уникальных парах: он также имеет 2000 предъявлений и 250 обновлений. Поэтому дополнительное обучение отделено от изменения числа уникальных примеров на этом бюджете. Стоимость предварительного расчёта reference не является целевой величиной сравнения.

\begin{table}[H]\centering\small
\caption{Разделение разнообразия данных и числа обновлений}
\begin{tabular}{lrrr}\toprule
Режим & Уникальных пар & Предъявлений & Обновлений\\\midrule
Одна эпоха & 250 & 250 & 32\\
Одна эпоха & 500 & 500 & 63\\
Одна эпоха & 1000 & 1000 & 125\\
Одна эпоха & 2000 & 2000 & 250\\
Контроль: $250\times8$ & 250 & 2000 & 250\\\bottomrule
\end{tabular}\end{table}
В исходных запусках 250 и 500 пар последнее обновление использует неполную группу микробатчей. В основном контролируемом сравнении обе группы полные. Это контроль двух крайних объёмов при одном бюджете, а не полная факторная сетка всех объёмов и шагов. Новый запуск сохраняет checkpoints каждые 50 обновлений; это не меняет функцию оптимизации.
''')
    metrics_add = r'''
\subsection*{Неопределённость различий}
Для каждого сохранённого адаптера повторно вычислены policy/reference log probabilities, margin, loss и бинарный результат каждой validation-пары средствами того же DPOTrainer. Средние проверены против исходных агрегатов: accuracy совпадает точно, расхождение loss меньше $2\cdot10^{-5}$.

Основной контраст задаётся как результат 2000 уникальных пар минус результат 250 уникальных пар с восемью повторениями. Для разностей accuracy и loss построены парные 95\%-интервалы percentile bootstrap: 20000 повторных выборок по 256 индексам с возвращением, RNG seed 2026. Одинаковые индексы используются для обеих моделей. Для accuracy дополнительно применён точный двусторонний тест Мак-Немара: биномиальный тест $p=0{,}5$ на несовпадающих бинарных исходах~\cite{scipyboot,scipybinom,mcnemar}.

Интервалы условны относительно обученных моделей, seed 42, выбранного разбиения и предположения независимости запросов. Они оценивают неопределённость по validation-парам, но не разброс обучения между seed и не смещение отбора из корпуса. Основной контраст один; сравнение исходных крайних точек и эффекта дополнительных шагов --- разведочные, без поправки за множественность.
'''
    # Idempotent: keep formula definitions, replace previous uncertainty subsection if present.
    start = text.index('\\section{Метрики}')
    end = text.index('\\section{Результаты}', start)
    metric_body = text[start + len('\\section{Метрики}'):end].split('\\subsection*{Неопределённость различий}')[0]
    text = section(text, 'Метрики', metric_body + metrics_add)
    oldrows = '\n'.join(f"{r['pairs']} & {r['optimizer_steps']} & {number(r['eval_loss'])} & {number(r['preference_accuracy']*100,2)} & {round(r['preference_accuracy']*256)}/256" + r'\\' for r in old)
    controlrow = f"$250\\times8$ & 250 & {number(control['eval_loss'])} & {number(control['preference_accuracy']*100,2)} & {round(control['preference_accuracy']*256)}/256" + r'\\'
    discord = primary['mcnemar']
    results = r'''
\begin{table}[H]\centering\small
\caption{Фактически измеренные результаты на общих 256 validation-парах}
\label{tab:results}
\begin{tabular}{lrrrr}\toprule
Train, пар & Шагов & DPO loss & Accuracy, \% & Успешных пар\\\midrule
''' + oldrows + '\n\\midrule\n' + controlrow + r'''
\bottomrule\end{tabular}\end{table}
Верхние четыре строки --- исходная серия с одной эпохой; последняя --- новый контроль с 250 уникальными парами. Для главного вывода сопоставляются строки 2000 и $250\times8$.

\begin{table}[H]\centering\small
\caption{Основное сравнение: 2000 уникальных минус $250\times8$, 250 обновлений}
\begin{tabular}{lrr}\toprule
Метрика & Разность & Парный 95\%-интервал\\\midrule
Accuracy, п.п. & ''' + number(ac['difference']*100, 2) + ' & ' + ci_accuracy + r'\\' + '\nDPO loss & ' + number(lc['difference']) + ' & ' + ci_loss + r'''\\
\bottomrule\end{tabular}\end{table}
''' + f"Точный тест Мак-Немара: $p={number(p,4)}$. Только у контроля правильны {discord['only_a_correct']} пар, только у варианта 2000 --- {discord['only_b_correct']}; оба правильны на {discord['both_correct']}, оба ошибаются на {discord['both_incorrect']}." + r'''

\begin{figure}[H]\centering
\includegraphics[width=\textwidth]{images/controlled_comparison.png}
\caption{Слева --- исходная серия и контроль при равных обновлениях. Справа --- разности метрик основного контраста с парными 95\%-интервалами; отрицательная разность loss благоприятна для 2000 пар. Масштаб loss справа умножен на 100. Один seed, условная неопределённость по validation.}
\end{figure}
'''
    text = section(text, 'Результаты', results)
    text = section(text, 'Анализ результатов', f'''
В исходной серии loss снизился с 0,688075 до 0,648402 (около 5,77\\%), а accuracy выросла на 1,5625 п.п.: число положительных margins изменилось с 161 до 165. Это чистая разность числа успехов; она не означает, что изменились ответы ровно на четырёх конкретных парах. Исходный эффект смешивает размер данных и число обновлений.

Для исходного сравнения крайних объёмов парный 95\\%-интервал разности accuracy составляет от {number(original['correct']['ci95'][0]*100,2)} до {number(original['correct']['ci95'][1]*100,2)} п.п., точный тест Мак-Немара даёт $p={number(original['mcnemar']['exact_two_sided_p'],4)}$. Это разведочная оценка с неопределённостью по validation, без контроля числа шагов. Сравнение 250 пар за 32 обновления с теми же 250 парами за 250 обновлений также сохранено как разведочное; оно не является полной факторной оценкой взаимодействия размера и шагов.

В дополнительном контроле на 250 уникальных парах получены loss {number(control['eval_loss'])} и accuracy {number(control['preference_accuracy']*100,2)}\\% при 250 обновлениях. Разность основного контраста составляет {number(ac['difference']*100,2)} п.п. по accuracy и {number(lc['difference'])} по loss. {conclusion}

Преимущество по одному критерию нельзя переносить на другой: loss учитывает величину margins, accuracy --- только знак. Обнаруженный эффект, если он поддержан интервалом, относится к этому seed, бюджету, модели и популяции коротких пар. Отсутствие значимого роста accuracy не доказывает эквивалентность методов. Насыщение и оптимальный размер набора не определялись.
''')
    text = section(text, 'Ограничения эксперимента', r'''
Обучение по-прежнему выполнено при одном seed 42: bootstrap по validation не заменяет повторы обучения. Выборка мала (256 пар), собрана из буферно перемешанного потока и отфильтрована по длине; автоматические оценки могут содержать шум. Дополнительный контроль проверяет только 250 против 2000 уникальных пар на бюджете 250 шагов. Между seed, моделями, бюджетами и независимыми выборками обобщение не проверялось. Отдельного test и человеческой оценки свободных генераций нет; validation использовалась для анализа и потому не является независимым итоговым тестом.

Исходные времена 7,3; 7,8; 10,8 и 34,2 минуты не являются контролируемым benchmark: при настройке менялась очистка GPU-кэша. Контроль фиксирует обновления и предъявления пар; число токенов и FLOPs не выравнивались, равное настенное время не гарантируется. Побитовая воспроизводимость между разными ускорителями не обещается.
''')
    text = section(text, 'Выводы', r'''
\begin{enumerate}
\item Исходное снижение loss при одной эпохе сопровождается увеличением шагов; его нельзя целиком приписать объёму данных.
\item Выполнен дополнительный контроль: 250 уникальных пар с восемью повторениями и 2000 уникальных пар сопоставлены при 250 обновлениях и 2000 предъявлениях.
\item ''' + conclusion + r'''
\item Построены парные интервалы неопределённости и выполнен точный тест для accuracy. Подтверждение устойчивости между seed, независимый test и оценка генераций остаются следующими проверками.
\item Алгоритм отбора описан пошагово и проверен точным воспроизведением всех 2256 принятых пар из 9338 просмотренных записей.
\end{enumerate}
''')
    text = section(text, 'Воспроизводимость', r'''
Публичные исходники и анонимный отчёт:
\begin{quote}\small\url{https://github.com/MegaPovar/dpo-dataset-size}\end{quote}
В папке \nolinkurl{outputs/local_results/} сохранены исходные данные, ревизии, четыре адаптера и агрегаты; они не перезаписаны.

В папке \nolinkurl{outputs/revision_results/} находятся протокол и результат контроля, новый адаптер, журналы, \texttt{per\_pair/}, \texttt{statistics.json}, \texttt{selection\_audit.json}, \texttt{selection\_manifest.json}, \texttt{summary.csv}. Промежуточные checkpoints не входят в публикуемый комплект, конечный адаптер сохранён.

Зафиксированы PyTorch 2.8.0, Transformers 4.56.2, TRL 0.23.1, PEFT 0.17.1, Datasets 4.1.1, NumPy 2.2.6 и SciPy 1.16.2. Ревизии:
\begin{quote}\small\ttfamily
model: \detokenize{7ae557604adf67be50417f59c2c2f167def9a775}\\
dataset: \detokenize{47124cb5778f5d50de1c7676a412828f3ea7c555}
\end{quote}
После установки \texttt{outputs/requirements.txt} из корня репозитория:
\begin{quote}\small\ttfamily
python outputs/audit\_selection.py\\
python outputs/revision\_experiment.py
\end{quote}
Первый скрипт повторяет и проверяет отбор. Второй использует сохранённые исходные данные и ревизии, обучает новый контроль при отсутствии его результата, затем оценивает все адаптеры и строит статистику. Готовые результаты повторно используются; для нового обучения контроля нужно предварительно переместить \texttt{outputs/revision\_results/} в архив. Для пересчёта per-pair оценок удаляют только соответствующие JSON в \texttt{per\_pair/}. Параметр \texttt{--evaluate-only} запускает оценку без обучения при наличии контрольного адаптера. Исходный ноутбук сохраняет историческую серию; отдельный ноутбук доработки показывает контроль и статистику. Сборка отчёта и графика: \texttt{work/build\_revision\_report.py}.
''')
    if '\\bibitem{scipyboot}' not in text:
        text = text.replace('\\end{thebibliography}', r'''
\bibitem{scipyboot} SciPy. Парный bootstrap, percentile confidence intervals.\\
\url{https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html}.
\bibitem{scipybinom} SciPy. Точный биномиальный тест.\\
\url{https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html}.
\bibitem{mcnemar} Statsmodels. Определение точного теста Мак-Немара.\\
\url{https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html}.
\end{thebibliography}''')
    text = text.replace('\\begin{spacing}{1}\n\\begin{thebibliography}',
                        '\\clearpage\n\\begin{spacing}{1}\n\\begin{thebibliography}')
    text = text.replace('\\clearpage\n\\clearpage\n', '\\clearpage\n')
    texpath.write_text(text)
    private = OUT / 'named_report/main.tex'
    if private.exists():
        previous = private.read_text()
        private_title = previous[previous.index('\\begin{titlepage}'):previous.index('\\end{titlepage}') + len('\\end{titlepage}')]
        private_team = previous[previous.index('\\section{Вклад участников команды}'):previous.index('\\begin{spacing}{1}\n\\begin{thebibliography}')]
        named = re.sub(r'\\begin\{titlepage\}.*?\\end\{titlepage\}', lambda _: private_title, text, flags=re.S)
        named = section(named, 'Вклад участников команды', private_team.split('\\section{Вклад участников команды}',1)[1])
        named = named.replace('\\begin{spacing}{1}\n\\begin{thebibliography}',
                              '\\clearpage\n\\begin{spacing}{1}\n\\begin{thebibliography}')
        named = named.replace('\\clearpage\n\\clearpage\n', '\\clearpage\n')
        private.write_text(named)
        shutil.copy2(rev / 'controlled_comparison.png', private.parent / 'images/controlled_comparison.png')

    lines = ['# Размер preference dataset при DPO: доработка', '',
             'Исходная серия сохранена. Дополнительно выполнен контроль при одинаковых 250 обновлениях и 2000 предъявлениях пар. Seed обучения 42, validation 256 пар.', '',
             '| Уникальных пар | Повторений | Шагов | DPO loss | Accuracy |',
             '|---:|---:|---:|---:|---:|']
    for r in old:
        lines.append(f"| {r['pairs']} | 1 | {r['optimizer_steps']} | {r['eval_loss']:.6f} | {r['preference_accuracy']:.2%} |")
    lines.append(f"| 250 | 8 | 250 | {control['eval_loss']:.6f} | {control['preference_accuracy']:.2%} |")
    lines += ['', '## Главное сравнение: 2000 уникальных против 250 × 8', '',
              f"Разность accuracy: {number(ac['difference']*100,2)} п.п., парный 95%-интервал {ci_accuracy} п.п.; точный McNemar p={p:.4f}.",
              f"Разность loss: {number(lc['difference'])}, парный 95%-интервал {ci_loss}.", '', conclusion, '',
              'Интервалы получены парным percentile bootstrap, 20000 повторов, RNG=2026. Это условная неопределённость по validation-парам, без разброса обучения между seed. Дополнительные сравнения в statistics.json разведочные, без поправок за множественность.', '',
              '![Контроль и интервалы](revision_results/controlled_comparison.png)', '',
              '## Формирование выборки', '',
              'Поток train фиксированной ревизии перемешан через shuffle(seed=2026, buffer_size=5000). Записи обрабатываются последовательно, с остановкой на первом неудачном фильтре: score chosen выше rejected; общий контекст совпадает и chosen содержит минимум два сообщения; последние роли assistant; ответы непустые и различаются; prompt ≤128 токенов; prompt + максимальный ответ + EOS ≤384 токенов; SHA-256 prompt отсутствует среди принятых. Тексты не обрезаются. Отбор прекращается на 2256 принятой паре: первые 256 — validation, следующие 2000 — train. Поднаборы train вложены по первым N строкам.', '',
              'Повторный проход точно воспроизвёл 2256 пар из 9338 просмотренных записей. Причины исключения и позиции принятых записей доступны в selection_audit.json и selection_manifest.json.', '',
              '## Вывод и ограничения', '',
              'Исходные +1,5625 п.п. accuracy — чистый прирост четырёх успехов на 256 парах при одновременном росте шагов. Они не доказывали самостоятельный эффект размера данных. Контроль исправляет это сравнение на одном бюджете. Нет отдельного test, человеческой оценки генераций и повторов обучения по seed; результаты относятся к одной модели и отобранным коротким парам.', '',
              '## Воспроизводимость', '',
              'Из корня: `python outputs/audit_selection.py`, затем `python outputs/revision_experiment.py`. Зависимости в requirements.txt; точные ревизии в local_results/config.json. Исходный набор и адаптеры в local_results/, дополнение и per-pair результаты в revision_results/. Подробности — в LaTeX/PDF отчёте.', '',
              'Методические источники: [TRL 0.23.1](https://huggingface.co/docs/trl/v0.23.1/dpo_trainer), [SciPy bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html), [SciPy binomtest](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html).']
    (OUT / 'results_report.md').write_text('\n'.join(lines) + '\n')
    (rev / 'conclusion.json').write_text(json.dumps({'conclusion': conclusion, 'accuracy_supported': accuracy_supported,
                                                  'loss_supported': loss_supported}, ensure_ascii=False, indent=2))
    readme = ROOT / 'README.md'
    root_text = readme.read_text()
    root_text = root_text.replace('Четыре независимых запуска выполнены локально на Apple M2 Max, 64 ГБ памяти.',
        'Исходные четыре запуска дополнены контролем при фиксированных обновлениях.\nВсе вычисления выполнены локально на Apple M2 Max, 64 ГБ памяти.')
    root_text = root_text.replace('## Результаты\n', '## Исходная серия: одна эпоха\n')
    root_text = root_text.replace('Статистическая значимость и качество свободных генераций человеком не оценивались.',
        'Для исправленного сравнения и статистической проверки см. раздел ниже.\nКачество свободных генераций человеком не оценивалось.')
    root_text = root_text.replace('- [Выполненный Jupyter Notebook](outputs/DPO_dataset_size.ipynb)',
        '- [Ноутбук доработки: контроль и статистика](outputs/DPO_revision_analysis.ipynb)\n- [Исторический выполненный ноутбук](outputs/DPO_dataset_size.ipynb)')
    revision_block = f'''## Доработка: одинаковые обновления и парная статистика

250 уникальных пар повторены восемь раз и сопоставлены с 2000 уникальных пар.
В обоих случаях: **2000 предъявлений, 250 обновлений, seed 42**.

| Уникальных пар × повторов | DPO loss | Preference accuracy |
|---|---:|---:|
| 250 × 8 | {control['eval_loss']:.6f} | {control['preference_accuracy']:.2%} |
| 2000 × 1 | {old[-1]['eval_loss']:.6f} | {old[-1]['preference_accuracy']:.2%} |

Разность accuracy (2000 минус 250 × 8): **{number(ac['difference']*100,2)} п.п.**, 95% CI {ci_accuracy} п.п.;
точный McNemar p={p:.4f}. Разность loss: **{number(lc['difference'])}**, 95% CI {ci_loss}.

{conclusion}

Интервалы: парный percentile bootstrap, 20000 повторов, RNG=2026.
Они условны по validation и не оценивают разброс обучения между seed.
Точный повтор отбора подтвердил все 2256 пар из 9338 записей; алгоритм,
причины исключения и порядок train/validation описаны в исправленном отчёте.

![Контроль обновлений и интервалы](outputs/revision_results/controlled_comparison.png)

Повтор из корня после установки зависимостей:

```bash
.venv/bin/python outputs/audit_selection.py
.venv/bin/python outputs/revision_experiment.py
```

Скрипт доработки использует сохранённые данные и зафиксированные ревизии.
Готовый контроль и per-pair оценки повторно используются; `--evaluate-only`
пропускает обучение. Подробности: [инструкция](outputs/README.md),
[statistics.json](outputs/revision_results/statistics.json),
[аудит отбора](outputs/revision_results/selection_audit.json).

'''
    root_text = re.sub(r'## Доработка:.*?(?=## Запуск)', '', root_text, flags=re.S)
    root_text = root_text.replace('## Запуск\n', revision_block + '## Запуск\n')
    readme.write_text(root_text)

    guide = OUT / 'README.md'
    original_guide = guide.read_text().split('## Доработка по замечаниям')[0].rstrip()
    guide.write_text(original_guide + '''

## Доработка по замечаниям

Актуальные выводы находятся в `latex_report/report.pdf`, `results_report.md`
и выполненном `DPO_revision_analysis.ipynb`. Исходный ноутбук и исходные
результаты сохранены как историческая серия при одной эпохе.

Новый контроль: первые 250 train-пар повторены восемь раз до 2000 строк;
одна эпоха даёт 2000 предъявлений и 250 полных обновлений. Сравнение — с
сохранённым вариантом на 2000 уникальных парах при тех же счётчиках.
Используются те же модель, ревизии, seed, validation и гиперпараметры.

Из корня репозитория после установки `outputs/requirements.txt`:

```bash
python outputs/audit_selection.py
python outputs/revision_experiment.py
```

Первый скрипт строго воспроизводит отбор и сверяет все строки с исходным
data.json. Второй обучает контроль, если он ещё не завершён, затем сохраняет
per-pair оценки всех пяти адаптеров и парную статистику. Незавершённое
обучение продолжается с последнего checkpoint (каждые 50 шагов). Завершённые
результаты повторно используются. Для нового полного контроля предварительно
переместите revision_results/ в архив; для пересчёта только per-pair оценок
удалите соответствующие JSON из per_pair/. `--evaluate-only` пропускает
обучение и требует сохранённого контрольного адаптера.

В revision_results/: protocol/result.json, конечный адаптер и журнал контроля,
per_pair/ (log probabilities, margin, loss, бинарный исход), statistics.json,
selection_audit.json и selection_manifest.json, summary.csv и график.
Промежуточные checkpoints и evaluation_tmp не публикуются; конечный адаптер
достаточен для повторной оценки. Пересборка отчёта и графика:
`python work/build_revision_report.py`; ноутбука —
`python work/build_revision_notebook.py` (также нужны nbclient и ipykernel).

Основной контраст один: 2000 уникальных минус 250 × 8. Интервалы строятся
парным percentile bootstrap по 256 validation-запросам, 20000 повторов,
RNG=2026. Accuracy дополнительно проверяется точным тестом Мак-Немара.
Остальные контрасты разведочные, без поправки за множественность. Это оценка
неопределённости validation, а не повторов обучения между seed. Отдельного
test и человеческой оценки генераций нет.
''')
    print(conclusion)


if __name__ == '__main__':
    main()
