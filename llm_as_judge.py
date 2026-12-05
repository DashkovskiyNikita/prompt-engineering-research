import json
import os
import pickle

from dotenv import load_dotenv

load_dotenv()

import matplotlib

matplotlib.use("Agg")  # headless: plt.show() не должен блокировать прогон
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pathlib import Path

from ragas import evaluate
from ragas.metrics import (
    answer_correctness,
    answer_relevancy,
    answer_similarity,
    faithfulness
)
from ragas.dataset_schema import SingleTurnSample, EvaluationDataset

DATASET_PATH = "public_dataset.json"
RESULTS_PATH = "deepseek_results.json"
OUTPUT_DIR = "evaluation_results"

# Судья: Gemini 4 Hydrogen через TeamoRouter (см. AGENT_GUIDE.md, п. 2)
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-4-hydrogen")
JUDGE_BASE_URL = os.getenv("JUDGE_BASE_URL", "https://api.teamorouter.com/v1")
JUDGE_API_KEY = os.getenv("TEAMO_API_KEY") or os.getenv("JUDGE_API_KEY", "")

# Эмбеддинги нужны только для answer_relevancy.
# По умолчанию — локальная модель, никакого OPENAI_API_KEY не требуется.
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local").lower()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "")

# 0 — весь датасет; для smoke-теста: TEST_LIMIT=20
TEST_LIMIT = int(os.getenv("TEST_LIMIT", "0"))
# Стратифицированная выборка: N заданий на КАЖДЫЙ домен, все 5 методов.
# Нужна потому, что файл результатов отсортирован по доменам, и обычный
# TEST_LIMIT дал бы только один домен (math). 0 — выключено.
SAMPLE_PER_DOMAIN = int(os.getenv("SAMPLE_PER_DOMAIN", "0"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "250"))
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "12"))

# 1 — не звать судью вообще, построить отчёты по тому, что уже в базе.
# Полезно, когда лимит ключа исчерпан, а посмотреть результаты хочется.
REPORT_ONLY = os.getenv("REPORT_ONLY", "0").strip().lower() in ("1", "true", "yes")

METRICS = [answer_correctness, answer_similarity, answer_relevancy, faithfulness]

# Колонки метрик в том виде, в каком их отдаёт Ragas
# (answer_similarity кладёт результат в semantic_similarity).
METRIC_COLS = [
    "answer_correctness",
    "semantic_similarity",
    "answer_relevancy",
    "faithfulness",
]

# Накопительная база оценённых семплов. Ключ — (task_id, method), поэтому
# допрогон не зависит от размера чанка и формы выборки: уже посчитанное
# просто пропускается, а не оплачивается заново.
MASTER_NAME = "evaluated_samples.csv"
KEY_COLS = ["task_id", "method"]

def extract_reference(task: dict) -> str:
    domain = task["domain"]
    if domain == "math":
        return task.get("metadata", {}).get("full_solution", task["ground_truth"])
    return task["ground_truth"]

def extract_context(task: dict) -> list:
    context = task.get("context")
    if context:
        return [context]
    return []

def _select_tasks(dataset: dict, per_domain: int) -> set:
    """Берём первые N заданий каждого домена (детерминированно).

    Файл результатов отсортирован по доменам, поэтому обычный TEST_LIMIT
    дал бы выборку из одного домена. Здесь домены представлены поровну.
    """
    buckets = {}
    for item in dataset.values():
        buckets.setdefault(item["domain"], []).append(item["id"])

    chosen = set()
    for domain, ids in buckets.items():
        take = ids[:per_domain]
        chosen.update(take)
        print(f"  {domain}: {len(take)} из {len(ids)} заданий")
    return chosen


def load_and_prepare_data(limit: int = 0):
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = {item["id"]: item for item in json.load(f)}

    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        results = json.load(f)

    chosen = None
    if SAMPLE_PER_DOMAIN > 0:
        print(f"Стратифицированная выборка: по {SAMPLE_PER_DOMAIN} заданий на домен")
        chosen = _select_tasks(dataset, SAMPLE_PER_DOMAIN)
        limit = 0  # выборка по доменам заменяет общий лимит

    samples = []
    metadata = []
    skipped = 0

    for r in results:
        if limit and len(samples) >= limit:
            break
        if r["status"] == "failed":
            skipped += 1
            continue
        if chosen is not None and r["task_id"] not in chosen:
            continue

        task = dataset.get(r["task_id"])
        if not task:
            skipped += 1
            continue

        samples.append(SingleTurnSample(
            user_input=task["input"],
            retrieved_contexts=extract_context(task),
            reference=extract_reference(task),
            response=r["response"]
        ))

        metadata.append({
            "task_id": r["task_id"],
            "method": r["method"],
            "domain": task["domain"],
            "difficulty": task["difficulty"],
            "attempts": r["attempts"]
        })

    print(f"Подготовлено семплов: {len(samples)}, пропущено: {skipped}")
    return samples, metadata

def to_dataframe(evaluation_result) -> pd.DataFrame:
    """Ragas >=0.2 возвращает EvaluationResult с методом to_pandas(),
    а не список словарей. Поддерживаем оба варианта, чтобы не падать
    уже после оплаченного прогона."""
    if isinstance(evaluation_result, pd.DataFrame):
        return evaluation_result

    to_pandas = getattr(evaluation_result, "to_pandas", None)
    if callable(to_pandas):
        return to_pandas()

    try:
        return pd.DataFrame(evaluation_result)
    except ValueError as exc:
        raise ValueError(
            "Не удалось привести результат Ragas к DataFrame. "
            f"Тип результата: {type(evaluation_result).__name__}. "
            "Ожидался EvaluationResult (метод to_pandas) или список словарей."
        ) from exc


def setup_llm_cache() -> None:
    """Постоянный кэш LLM-вызовов LangChain: повтор не платит дважды."""
    try:
        from langchain_core.globals import set_llm_cache
        from langchain_community.cache import SQLiteCache

        cache_dir = Path(OUTPUT_DIR)
        cache_dir.mkdir(exist_ok=True)
        set_llm_cache(SQLiteCache(database_path=str(cache_dir / "llm_cache.db")))
        print(f"LLM-кэш включён: {cache_dir / 'llm_cache.db'}")
    except Exception as exc:
        print(f"LLM-кэш недоступен ({exc}); продолжаем без него")


def make_judge():
    from langchain_openai import ChatOpenAI

    if not JUDGE_API_KEY:
        raise RuntimeError(
            "Не задан TEAMO_API_KEY (или JUDGE_API_KEY) для судьи TeamoRouter"
        )
    kwargs = {}
    effort = os.getenv("JUDGE_REASONING_EFFORT", "")
    if effort:
        kwargs["model_kwargs"] = {"reasoning_effort": effort}
    return ChatOpenAI(
        model=JUDGE_MODEL,
        base_url=JUDGE_BASE_URL,
        api_key=JUDGE_API_KEY,
        temperature=0,
        **kwargs,
    )


def make_embeddings():
    if EMBEDDING_PROVIDER == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=EMBEDDING_MODEL or "text-embedding-3-small",
            api_key=os.getenv("OPENAI_API_KEY") or JUDGE_API_KEY,
            base_url=os.getenv("OPENAI_BASE_URL") or None,
        )

    # Локальные эмбеддинги: без ключей и без оплаты. Первый запуск скачает
    # небольшую модель (~130 МБ) с Hugging Face.
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain_community.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL or "BAAI/bge-small-en-v1.5"
    )


def evaluate_chunk(chunk_samples, judge, embeddings):
    kwargs = {}
    try:
        from ragas import RunConfig

        kwargs["run_config"] = RunConfig(
            max_workers=MAX_WORKERS, timeout=180, max_retries=3
        )
    except ImportError:
        pass
    return evaluate(
        dataset=EvaluationDataset(samples=chunk_samples),
        metrics=METRICS,
        llm=judge,
        embeddings=embeddings,
        **kwargs,
    )


def master_path() -> Path:
    return Path(OUTPUT_DIR) / MASTER_NAME


def load_master() -> pd.DataFrame:
    """Читаем накопительную базу: что уже оценено в прошлых прогонах."""
    path = master_path()
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except Exception as exc:
        print(f"Не удалось прочитать {path} ({exc}); считаем базу пустой")
        return pd.DataFrame()
    if not set(KEY_COLS).issubset(df.columns):
        print(f"В {path} нет колонок {KEY_COLS}; считаем базу пустой")
        return pd.DataFrame()
    return df


def save_master(df: pd.DataFrame) -> None:
    path = master_path()
    path.parent.mkdir(exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")


def merge_master(master: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Склеиваем без дублей по (task_id, method)."""
    if new.empty:
        return master
    if master.empty:
        return new.drop_duplicates(subset=KEY_COLS, keep="last").reset_index(drop=True)
    both = pd.concat([master, new], ignore_index=True)
    return both.drop_duplicates(subset=KEY_COLS, keep="last").reset_index(drop=True)


def failed_ratio(df_chunk: pd.DataFrame) -> float:
    """Максимальная доля пропусков среди метрик в чанке.

    Так выглядит исчерпанный лимит ключа: часть метрик считается, часть
    падает, и Ragas молча пишет NaN. Смотрим каждую метрику отдельно,
    потому что semantic_similarity считается локально и не падает никогда —
    из-за неё строка никогда не бывает «полностью пустой»."""
    cols = [c for c in METRIC_COLS if c in df_chunk.columns]
    if not cols or df_chunk.empty:
        return 0.0
    return float(max(df_chunk[c].isna().mean() for c in cols))


def worst_metric(df_chunk: pd.DataFrame) -> str:
    cols = [c for c in METRIC_COLS if c in df_chunk.columns]
    if not cols or df_chunk.empty:
        return "—"
    return max(cols, key=lambda c: df_chunk[c].isna().mean())


def evaluate_dataset(samples, metadata, master):
    """Оценка чанками с записью в накопительную базу после каждого чанка.

    Прерывание безопасно: посчитанное лежит в базе, а повторные LLM-вызовы
    отдаются из llm_cache.db и не оплачиваются второй раз."""
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    setup_llm_cache()
    judge = make_judge()
    embeddings = make_embeddings()

    total = len(samples)
    df_meta = pd.DataFrame(metadata).reset_index(drop=True)

    for start in range(0, total, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, total)
        print(f"[{start + 1}-{end} из {total}] оценка...", flush=True)
        result = evaluate_chunk(samples[start:end], judge, embeddings)
        df_chunk = to_dataframe(result).reset_index(drop=True)

        ratio = failed_ratio(df_chunk)
        if ratio > 0.15:
            print(
                f"ОСТАНОВ: {ratio:.0%} значений в метрике {worst_metric(df_chunk)} "
                "не посчитаны. Обычно это исчерпанный лимит ключа.\n"
                "Чанк не сохранён. Уже оценённое осталось в базе, "
                "повторный запуск продолжит с этого места."
            )
            raise SystemExit(2)

        meta_chunk = df_meta.iloc[start:end].reset_index(drop=True)
        n = min(len(meta_chunk), len(df_chunk))
        if n != len(df_chunk):
            print(f"  внимание: metadata {len(meta_chunk)} != metrics {len(df_chunk)}, беру {n}")
        combined = pd.concat(
            [meta_chunk.iloc[:n], df_chunk.iloc[:n]], axis=1
        )
        master = merge_master(master, combined)
        save_master(master)
        print(f"  готово. В базе: {len(master)} семплов", flush=True)

    return master

def plot_results(df):
    metrics_cols = ["answer_correctness", "semantic_similarity", "answer_relevancy", "faithfulness"]
    df_grouped = df.groupby(["method", "domain"])[metrics_cols].mean().reset_index()

    plt.figure(figsize=(20, 10))
    sns.set_theme(style="whitegrid")

    melted_df = df_grouped.melt(
        id_vars=["method", "domain"],
        value_vars=metrics_cols,
        var_name="metric",
        value_name="score"
    )

    metric_labels = {
        "answer_correctness": "Точность",
        "semantic_similarity": "Схожесть",
        "answer_relevancy": "Релевантность",
        "faithfulness": "Отсутствие галлюцинаций"
    }
    melted_df["metric_ru"] = melted_df["metric"].map(metric_labels)

    g = sns.catplot(
        data=melted_df,
        x="method",
        y="score",
        hue="domain",
        col="metric_ru",
        kind="bar",
        height=5,
        aspect=1.1,
        palette="viridis",
        errorbar=None,
        col_wrap=2
    )

    g.set_titles("{col_name}")
    g.set_axis_labels("Метод промпта", "Средняя оценка (0-1)")
    g.set(ylim=(0, 1))

    for ax in g.axes.flat:
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    plt.tight_layout()
    plt.savefig(Path(OUTPUT_DIR) / "evaluation_all_metrics.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(14, 7))
    avg_by_method = df.groupby("method")[metrics_cols].mean()
    avg_by_method.columns = [metric_labels[c] for c in avg_by_method.columns]

    sns.heatmap(avg_by_method, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=1, cbar_kws={"label": "Средняя оценка"})
    plt.title("Средние метрики по методам промптинга")
    plt.xlabel("Метрика")
    plt.ylabel("Метод промпта")
    plt.tight_layout()
    plt.savefig(Path(OUTPUT_DIR) / "heatmap_metrics.png", dpi=300, bbox_inches="tight")
    plt.close()

    return df_grouped

def save_reports(df, df_grouped):
    output = Path(OUTPUT_DIR)
    output.mkdir(exist_ok=True)

    df.to_csv(output / "full_evaluation.csv", index=False, encoding="utf-8")
    df_grouped.to_csv(output / "metrics_by_method_domain.csv", index=False, encoding="utf-8")

    overall = df.groupby("method")[["answer_correctness", "semantic_similarity", "answer_relevancy", "faithfulness"]].mean()
    overall.to_csv(output / "overall_by_method.csv", encoding="utf-8")

    by_domain = df.groupby("domain")[["answer_correctness", "semantic_similarity", "answer_relevancy", "faithfulness"]].mean()
    by_domain.to_csv(output / "overall_by_domain.csv", encoding="utf-8")

    print(f"\nОтчеты сохранены в {output}/")

def main():
    print("Загрузка и подготовка данных...")
    samples, metadata = load_and_prepare_data(limit=TEST_LIMIT)

    if not samples:
        print("Нет данных для оценки")
        return

    master = load_master()
    done = set()
    if not master.empty:
        # «Готово» — только строки, где посчитаны ВСЕ метрики. Строки с
        # частичными пропусками (обрыв по лимиту) уходят в повторную оценку.
        have_cols = [c for c in METRIC_COLS if c in master.columns]
        complete = master[have_cols].notna().all(axis=1)
        partial = int((~complete).sum())
        done = set(zip(master.loc[complete, "task_id"], master.loc[complete, "method"]))
        if partial:
            print(f"Неполных строк в базе: {partial} — переоценим их заново")

    todo = [
        (s, m)
        for s, m in zip(samples, metadata)
        if (m["task_id"], m["method"]) not in done
    ]
    already = len(samples) - len(todo)
    print(
        f"В базе: {len(master)} | в выборке: {len(samples)} | "
        f"уже оценено: {already} | к оценке: {len(todo)}"
    )

    if REPORT_ONLY:
        print("REPORT_ONLY: судью не вызываем, строим отчёты по уже собранной базе")
    elif todo:
        print(
            f"Судья: {JUDGE_MODEL} | к оценке: {len(todo)} | "
            f"chunk={CHUNK_SIZE} | workers={MAX_WORKERS}"
        )
        print("Запуск оценки через Ragas (это может занять несколько минут)...")
        master = evaluate_dataset([t[0] for t in todo], [t[1] for t in todo], master)
    else:
        print("Новых семплов нет — только отчёты по уже собранным данным")

    if master.empty:
        print("Нет результатов для отчёта")
        return

    df = master
    df.to_csv(Path(OUTPUT_DIR) / "raw_metrics.csv", index=False, encoding="utf-8")
    with open(Path(OUTPUT_DIR) / "raw_metrics.pkl", "wb") as f:
        pickle.dump(df, f)

    print(f"\nПостроение графиков по {len(df)} семплам...")
    df_grouped = plot_results(df)

    save_reports(df, df_grouped)

    print("\n=== Средние метрики по методам ===")
    metric_labels = {
        "answer_correctness": "Точность",
        "semantic_similarity": "Схожесть",
        "answer_relevancy": "Релевантность",
        "faithfulness": "Отсутствие галлюцинаций"
    }
    overall = df.groupby("method")[["answer_correctness", "semantic_similarity", "answer_relevancy", "faithfulness"]].mean()
    overall.columns = [metric_labels[c] for c in overall.columns]
    print(overall.round(3).to_markdown())

    print("\n=== Детализация по методам и доменам ===")
    print(df_grouped.to_markdown(index=False))

if __name__ == "__main__":
    main()
