# Metagraph Agent Memory

Python SDK и долговременная память для LangGraph. Проект команды SuperPuper, ИУ5-31Б, для кейс-чемпионата по метаграфовой платформе.

Агент запоминает, что пользователь предпочитает Python. В следующем процессе он читает факт через HTTP и использует его, чтобы выбрать язык решения. Ещё один сценарий показывает вложенность задач, многомерный срез, согласование изменений и чтение по старой ревизии.

## Запуск

Python 3.12+ и Docker Compose. Из корня репозитория:

```bash
docker compose up --build --wait
docker compose exec -T sandbox metagraph-demo solve --user new-user
docker compose exec -T sandbox metagraph-demo learn
docker compose restart sandbox
docker compose up --wait
docker compose exec -T sandbox metagraph-demo solve
docker compose exec -T sandbox metagraph-demo graph
```

Первый вызов просит уточнить язык. После записи и перезапуска контейнера `solve` выдаёт решение на Python и ключ `preferred-language`. Для новой демонстрации задайте своё значение `--user` в командах сохранения и чтения. Данные живут в томе Compose. Для работы после сборки образа интернет и ключи LLM не требуются. Код решения в демонстрации выдаёт детерминированный узел LangGraph.

Без Docker:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[langgraph]'
metagraph-sandbox --db demo.sqlite
```

В другом терминале того же окружения запустите `metagraph-demo learn`, `metagraph-demo solve` и `metagraph-demo graph`. На Windows активация в PowerShell выполняется через `.\.venv\Scripts\Activate.ps1`. Если порт 5080 занят, укажите, например, `--port 15080` у сервера и `--url http://127.0.0.1:15080` у демо. Для Compose можно задать `METAGRAPH_PORT` перед сборкой.

## SDK

```python
import asyncio

from metagraph_memory import AsyncMetagraphClient, Memory
from metagraph_memory.models import MemoryScopeDto

async def main():
    scope = MemoryScopeDto(agent_id="tutor", user_id="alice")
    async with AsyncMetagraphClient("http://127.0.0.1:5080") as client:
        memory = Memory(client)
        old = await memory.put(scope, "language", {"text": "Python"}, source="profile")
        await memory.update(scope, "language", {"text": "Rust"}, source="user")
        print((await memory.get(scope, "language", revision=old.revision)).value)
        print((await memory.get(scope, "language")).value)
        print([event.item.revision for event in await memory.history(scope, "language")])

asyncio.run(main())
```

Подключение адаптера к графу:

```python
from metagraph_memory import AsyncMetagraphClient
from metagraph_memory.langgraph import MetagraphStore

store = MetagraphStore(AsyncMetagraphClient, root=("tutor", "alice"))
# builder - настроенный StateGraph. В узле объявите аргумент *, store: BaseStore.
graph = builder.compile(store=store)
```

Простой текстовый запрос переводится в Structured Query API:

```python
result = await client.query_text(
    'for $s in elements("Student") where $s.Course >= 2 '
    'return {studentId: $s.Id, name: $s.Name}',
    revision=12,
)
print(result.rows)
```

SDK описывает все 16 HTTP-операций из выданного OpenAPI. Модели Pydantic используют snake_case в Python и поля контракта в JSON. Память поддерживает `put`, `get`, `search`, `update`, `delete`, `history`, три вида записей, источник, автора и чтение по ревизии.

## Автономный отчёт по всему сценарию

```bash
python -m pip install '.[langgraph]'
metagraph-showcase --output showcase.html --json showcase.json
```

Команда создаёт временную SQLite-базу, поднимает локальный HTTP-сервер,
вызывает LangGraph в отдельных процессах Python и перезапускает сам сервер.
Файл `showcase.html` содержит наблюдаемые ответы, источники фактов, ревизии
и журнал HTTP из этого прогона. Его можно открыть без интернета и запущенного
бэкенда. Для показа используются синтетические пользователи. Тела и адреса
HTTP-запросов в журнал не записываются.

Для одного чтения с трассировкой:

```python
recall = await memory.recall(scope, "language")
print(recall.evidence())
if recall.state == "found":
    print(recall.record.value)
```

SDK закрепляет ревизию, к которой относится результат. В метаданных доступны
ключ, запись, источник и одно из состояний `found`, `missing`, `deleted`.
В LangGraph вызов доступен через `MetagraphStore.get_with_evidence` и его
асинхронный аналог.

## Дополнительные сценарии

```bash
python scripts/replay.py --output replay.html
metagraph-demo learn --user local-model --language Python
metagraph-demo solve --user local-model --model qwen3:8b
python scripts/evaluate_semantic.py --model bge-m3
```

Первая команда снимает три ревизии через HTTP и собирает файл для браузера. Готовый пример лежит в [docs/replay.html](docs/replay.html). Проверьте в нём запись, исправление и удаление. Поле «Источник» относится к выбранной ревизии.

Для примера с генерацией и поиска по смыслу нужен локальный Ollama с уже установленными моделями. По умолчанию используется порт 11434. Параметр `--ollama-url` позволяет изменить адрес. Генератор передаёт модели задачу и язык, который LangGraph прочитал из памяти. Выданный код остаётся черновиком. Обычный `metagraph-demo solve` запускается без Ollama.

## Проверки

```bash
python -m pip install '.[dev]'
python -m pytest -q
ruff check src tests scripts
python -m build --wheel
python scripts/evaluate.py --output /tmp/metagraph-evaluation.json
```

- [План и использованные материалы](PLAN.md)
- [Устройство SDK, интеграция и границы контракта](docs/architecture.md)
- [Методика и результаты поиска](docs/evaluation.md)
- [Сценарий защиты и демонстрации](docs/defense.md)
- [Выбор подхода и доработки по результатам проверок](docs/decisions.md)
