"""Measure lexical and local embedding recall on Russian paraphrases."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from uuid import uuid4

from metagraph_memory import AsyncMetagraphClient, Memory
from metagraph_memory.models import MemoryScopeDto
from metagraph_memory.semantic import OllamaEmbedder, semantic_search

FACTS = {
    "coding": "Для практикумов выбирает Python: знакомый синтаксис, удобно писать скрипты.",
    "morning": "Планёрки лучше назначать рано утром, после обеда студент на занятиях.",
    "notifications": "Предупреждения об изменениях отправляйте в Telegram, почту проверяет редко.",
    "graphics": "Для диаграмм подходит SVG: рисунок можно масштабировать без потери качества.",
    "documents": "Отчёты оформляет в LibreOffice и сдаёт итоговые материалы в PDF.",
    "network": "В аудитории нестабильный интернет, демонстрация должна запускаться офлайн.",
    "language": "Читать справку предпочитает по-русски, программные имена оставляет английскими.",
    "schedule": "Семинары по алгоритмам идут по вторникам; консультации удобно проводить в пятницу.",
}
CASES = [
    ("На чём участник обычно программирует учебные решения?", "coding"),
    ("Какой интерпретатор понадобится для сдачи практических заданий?", "coding"),
    ("В какое время дня лучше собрать команду на короткую встречу?", "morning"),
    ("Когда участник свободнее для обсуждений, до обеда или позже?", "morning"),
    ("Через какой мессенджер лучше сообщить о переносе?", "notifications"),
    ("Что выбрать для схемы, которую придётся увеличить на проекторе?", "graphics"),
    ("Какого типа нужен векторный рисунок для печати?", "graphics"),
    ("В каком формате преподаватель получит готовый документ?", "documents"),
    ("Каким редактором пользуется студент для текстовых работ?", "documents"),
    ("Сработает ли показ при обрыве связи с сетью?", "network"),
    ("На каком языке студенту удобнее изучать документацию?", "language"),
    ("В какой день недели лучше попросить преподавателя о разборе?", "schedule"),
]


async def evaluate(url, ollama_url, model):
    scope = MemoryScopeDto(agent_id=f"semantic-{uuid4().hex}", user_id="test")
    async with AsyncMetagraphClient(url, trust_env=False) as client:
        memory = Memory(client)
        for key, text in FACTS.items():
            await memory.put(scope, key, {"text": text})
        # Same fixed query candidates; reuse the embeddings for unchanged fact text.
        backend = OllamaEmbedder(model, url=ollama_url)
        cache = {}

        async def embed(texts):
            missing = list(dict.fromkeys(text for text in texts if text not in cache))
            if missing:
                cache.update(zip(missing, await backend(missing), strict=True))
            return [cache[text] for text in texts]

        rows = []
        for query, expected in CASES:
            lexical = await memory.search(scope, query, limit=1)
            semantic = await semantic_search(memory, scope, query, embed, limit=1, min_score=-1)
            rows.append(
                {
                    "query": query,
                    "expected": expected,
                    "lexical": lexical[0].key if lexical else None,
                    "embedding": semantic[0].key if semantic else None,
                    "cosine": round(semantic[0].score, 4) if semantic else None,
                }
            )
    return {
        "model": model,
        "candidate_count": len(FACTS),
        "cases": rows,
        "top1": {
            method: sum(row[method] == row["expected"] for row in rows)
            for method in ("lexical", "embedding")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:5080")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="bge-m3")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = json.dumps(
        asyncio.run(evaluate(args.url, args.ollama_url, args.model)), ensure_ascii=False, indent=2
    )
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
