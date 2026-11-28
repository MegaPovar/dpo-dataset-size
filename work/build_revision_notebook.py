"""Create and execute a lightweight analysis notebook, preserving historical training outputs."""
from pathlib import Path
import json
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'outputs'
revision = OUT / 'revision_results'
summary = json.loads((revision / 'conclusion.json').read_text())['conclusion']
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md('# DPO: контроль бюджета обучения и неопределённость\n\n## tl;dr\n\n' + summary + '\n\nКонтроль: 250 уникальных пар × 8 против 2000 уникальных, по 250 обновлений и 2000 предъявлений. Seed обучения 42; validation 256 пар. Интервалы условны по validation и не заменяют повторов обучения.'),
    md('## Context & Methods\n\nИсходная серия при одной эпохе меняла и размер набора, и шаги. Дополнение фиксирует оба счётчика обучения. Точные данные, адаптеры и покомпонентные оценки сохранены рядом с ноутбуком.\n\n### Key Assumptions\n\nЕдиница bootstrap — уникальный validation-запрос; предполагается независимость запросов. Популяция ограничена отбором коротких пар. Основной контраст один: 2000 минус 250 × 8. Accuracy требует строго положительного DPO margin. Нет test-набора, оценки генераций и оценки разброса между seed.\n\nЗависимости: `pip install -r outputs/requirements.txt` из корня репозитория. Этот ноутбук пересчитывает статистику по сохранённым per-pair оценкам без обучения. Для повторного обучения и оценки: `python outputs/revision_experiment.py`; для аудита отбора: `python outputs/audit_selection.py`. Ревизии взяты из `local_results/config.json`. Методические источники: [TRL](https://huggingface.co/docs/trl/v0.23.1/dpo_trainer), [SciPy bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html), [binomtest](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html).'),
    code("from pathlib import Path\nimport json\nimport numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\nfrom scipy.stats import bootstrap, binomtest\n\nbase = Path.cwd()\nif not (base / 'revision_results').exists():\n    base = base / 'outputs'\nrevision = base / 'revision_results'\ncontrol_name = 'pairs_250_repeat_8_seed_42'\nload = lambda p: json.loads(p.read_text())\nplt.rcParams.update({'figure.figsize': (10, 4), 'font.size': 10})"),
    md('## Data\n\n### 1. Проверка происхождения и разбиения'),
    code("data = load(base / 'local_results/data.json')\naudit = load(revision / 'selection_audit.json')\nassert audit['verified_exact_replay'] and audit['inspected'] == 9338\nassert len(data['validation']) == 256 and len(data['train']) == 2000\nvalidation_hashes = [r['prompt_sha256'] for r in data['validation']]\nassert not set(validation_hashes) & {r['prompt_sha256'] for r in data['train']}\nassert sum(audit['rejected_first_failure'].values()) + audit['accepted'] == audit['inspected']\ndisplay(pd.Series(audit['rejected_first_failure'], name='First-failure exclusions').to_frame())"),
    md('Поток train перемешан `shuffle(seed=2026, buffer_size=5000)`. В выдаваемом порядке применены score → совпадение контекста → роль assistant → непустые разные ответы → prompt ≤128 → последовательность ≤384 → SHA-256 дубликаты. После 2256 принятых записей отбор остановлен. Первые 256 — validation, следующие 2000 — train; train-поднаборы — первые N строк. Буферное перемешивание не равно равномерной выборке из всего корпуса.'),
    md('## Results\n\n### 2. Измеренные метрики'),
    code("table = pd.read_csv(revision / 'summary.csv')\ndisplay(table[['regime', 'unique_pairs', 'presentations', 'optimizer_steps', 'eval_loss', 'preference_accuracy']].round(6))"),
    md('### 3. Независимый пересчёт основного контраста'),
    code("a = load(revision / 'per_pair' / (control_name + '.json'))\nb = load(revision / 'per_pair/pairs_2000_seed_42.json')\nassert [r['prompt_sha256'] for r in a['records']] == validation_hashes\nassert [r['prompt_sha256'] for r in b['records']] == validation_hashes\nfor result in (a, b):\n    margins = np.array([r['margin'] for r in result['records']])\n    assert np.isclose(np.logaddexp(0, -margins).mean(), result['loss'], atol=1e-6)\n    assert (margins > 0).mean() == result['accuracy']\ninterval_rows = []\nfor metric in ['correct', 'loss']:\n    delta = np.array([y[metric]-x[metric] for x,y in zip(a['records'], b['records'])])\n    ci = bootstrap((delta,), np.mean, n_resamples=20000, batch=1000, method='percentile', rng=np.random.default_rng(2026)).confidence_interval\n    interval_rows.append({'metric': metric, 'difference': delta.mean(), 'low': ci.low, 'high': ci.high})\nintervals = pd.DataFrame(interval_rows).set_index('metric')\nonly_a = sum(x['correct'] and not y['correct'] for x,y in zip(a['records'], b['records']))\nonly_b = sum(y['correct'] and not x['correct'] for x,y in zip(a['records'], b['records']))\np_value = binomtest(only_b, only_a+only_b, .5).pvalue if only_a+only_b else 1.0\nsaved = load(revision / 'statistics.json')['contrasts'][0]\nfor metric in ['correct', 'loss']:\n    assert np.allclose(intervals.loc[metric, ['low','high']], saved[metric]['ci95'])\nassert np.isclose(p_value, saved['mcnemar']['exact_two_sided_p'])\ndisplay(intervals)\nprint(f'Only control correct: {only_a}; only 2000 correct: {only_b}; exact McNemar p={p_value:.6f}')"),
    md('### 4. Сопоставление исходной серии и контроля'),
    code("fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout='constrained')\noriginal = table[table.regime == 'one_epoch']\ncontrol = table[table.regime == 'fixed_updates_control'].iloc[0]\naxes[0].plot(original.unique_pairs, original.eval_loss, 'o-', color='#20594f', label='Original: one epoch')\naxes[0].plot([250,2000], [control.eval_loss,original.iloc[-1].eval_loss], 's--', color='#a3384c', label='250 updates / 2000 presentations')\naxes[0].set(xlabel='Unique training pairs', ylabel='Validation DPO loss', title='Data diversity and training budget', xticks=[250,500,1000,2000])\naxes[0].legend(fontsize=8)\nfor i, metric in enumerate(['correct','loss']):\n    row = intervals.loc[metric] * 100\n    axes[1].errorbar(row['difference'], i, xerr=[[row['difference']-row['low']],[row['high']-row['difference']]], fmt='o', capsize=6, color=['#a3384c','#20594f'][i])\naxes[1].axvline(0, color='gray', linewidth=1)\naxes[1].set(yticks=[0,1], yticklabels=['Accuracy (percentage points)','DPO loss (x 0.01)'], xlabel='2000 unique minus 250 unique (repeated)', title='Equal updates: paired 95% intervals', ylim=(-.6,1.6))\nfor ax in axes:\n    ax.grid(alpha=.2)\nplt.show()"),
    md('## Takeaways\n\n' + summary + '\n\nЧетыре дополнительных успеха в исходном сравнении — чистая разность счётчиков, а не обязательно четыре изменившихся запроса. Перестановки отдельных исходов видны в парной таблице. Отсутствие значимости не доказывает равенство. Следующие проверки: несколько seed, независимый test, другие бюджеты и человеческая оценка генераций.'),
]
nb.metadata.kernelspec = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
nbf.validate(nb)
NotebookClient(nb, timeout=180, kernel_name='python3', resources={'metadata': {'path': str(OUT)}}).execute()
nbf.write(nb, OUT / 'DPO_revision_analysis.ipynb')

historical = OUT / 'DPO_dataset_size.ipynb'
old = nbf.read(historical, as_version=4)
notice = '> Историческая серия при одной эпохе: объём данных и шаги меняются вместе. Для доработанного контроля при 250 обновлениях, парных интервалов и пересмотренных выводов см. [DPO_revision_analysis.ipynb](DPO_revision_analysis.ipynb) и [исправленный отчёт](latex_report/report.pdf).'
if not old.cells[0].source.startswith(notice):
    old.cells[0].source = notice + '\n\n' + old.cells[0].source
nbf.validate(old)
nbf.write(old, historical)
print('Executed revision analysis notebook; preserved historical code/output cells.')
