# AGENT_GUIDE — оценка промптов

Операционный гайд по `prompt-engineering-research`. Код уже готов — ниже только что запускать и что проверять.

## Статус

- Данные, промпты и ответы готовы: 400 задач × 5 методов = 2000 промптов, 2000 ответов в `deepseek_results.json`.
- Осталось: оценка Ragas в `llm_as_judge.py` — 8000 вызовов (2000 ответов × 4 метрики).

## Модели

| Роль | Модель | Провайдер |
|---|---|---|
| Судья | `gemini-4-hydrogen` | TeamoRouter, $0.257 / $1.28 за 1M |
| Генератор ответов (перегон) | `deepseek-flash` | DeepSeek |

Запасной судья — `gpt-6.2-sol` (TeamoRouter, $0.32 / $1.60). DeepSeek судьёй не ставить: он оценивал бы свои же ответы.

## Установка

```powershell
python -m pip install datasets aiohttp pandas matplotlib seaborn ragas langchain-openai langchain-community sentence-transformers langchain-huggingface
$env:TEAMO_API_KEY="sk-teamo-..."
```

`OPENAI_API_KEY` не нужен: эмбеддинги для `answer_relevancy` локальные (`BAAI/bge-small-en-v1.5`, первый запуск скачает ~130 МБ).

## Запуск

Короткий прогон (20 ответов = 80 оценок):

```powershell
$env:TEST_LIMIT="20"
python llm_as_judge.py
```

Проверить:

- код выхода 0, без traceback;
- нет `ValueError: DataFrame constructor not properly called!` — Ragas 0.2 возвращает `EvaluationResult`, скрипт уже конвертирует через `to_dataframe()`;
- в `evaluation_results/` появились `raw_metrics.csv`, `raw_metrics.pkl`, `chunks/`, 4 CSV и 2 PNG;
- `faithfulness` не нулевой и нет «0 statements were generated».

Только после этого — полный прогон без `TEST_LIMIT`. Начать заново = удалить `evaluation_results/chunks/`, `llm_cache.db` и (для генератора) `deepseek_results.partial.jsonl`.

## Кэш и скорость

- `MAX_WORKERS` — параллелизм Ragas (по умолчанию 12); при 429 снизить.
- `CHUNK_SIZE` — размер чанка (250). Каждый чанк сохраняется в `evaluation_results/chunks/` и пропускается при перезапуске.
- `evaluation_results/llm_cache.db` — LLM-кэш, повторные вызовы не оплачиваются.
- Генератор пишет каждый ответ в `deepseek_results.partial.jsonl` и пропускает готовые `(task_id, method)`.

## Стоимость

- Полный прогон на Hydrogen ≈ **$9**; на sol ≈ $11–12.
- Для сравнения: 2945 оценок на luna через OpenRouter стоили $1.30.
- Минимальный депозит TeamoRouter — $5.

## Частые ошибки

- `DataFrame constructor not properly called!` — значит, где-то снова `pd.DataFrame(evaluation_result)`; использовать `to_dataframe()`.
- «0 statements were generated» — faithfulness не разбирает ответ; проверить версию Ragas и формат вывода судьи до полного прогона.
- `plt.show()` не блокирует: в скрипте `matplotlib.use("Agg")`.

## Чеклист

1. `TEAMO_API_KEY` задан.
2. `TEST_LIMIT=20` — прогон дошёл до конца без traceback.
3. Метрики не `NaN`, `faithfulness` > 0.
4. Полный прогон без `TEST_LIMIT`.
5. В `evaluation_results/`: 4 CSV, 2 PNG и `raw_metrics.csv`.
