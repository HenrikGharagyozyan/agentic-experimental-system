# Установка на лабораторном ПК (без uv)

На лабораторном ПК нет `uv`, поэтому там работают **два независимых Python**:

| Что | Python | Как ставится |
|---|---|---|
| Основная система (агенты, `expsys`) | 3.12.4, отдельный venv `.venv` в репозитории | `pip` из `requirements-lab.txt` + сам проект без зависимостей |
| Lab executor (приборы) | `myenv` лаборатории, CPython 3.9.19 | **ничего не ставится**: код подключается через `PYTHONPATH` |

Приборами управляет только executor. Основная система к приборам не обращается, а в
`myenv` мы не меняем ни одного пакета: в нём уже есть SDK и драйверы лаборатории
(`alkusb3`, `pyvisa`, `pyserial`, numpy 1.26.4).

## 1. Код

```bat
cd C:\path\to
git clone <адрес репозитория> agentic-experimental-system
cd agentic-experimental-system
```

Секреты (`.env`) в git не попадают. Скопируйте `.env.example` в `.env` и заполните на
месте: ключ OpenRouter и переменные `EXPSYS_LAB_*` (см.
[lab_executor/README.md](../lab_executor/README.md#два-режима)).

## 2. Основная система: venv на Python 3.12

Обычная консоль Windows (`cmd`), не Anaconda: `myenv` здесь не нужен. Из корня
репозитория:

```bat
C:\Users\Dell\AppData\Local\Programs\Python\Python312\python.exe -m venv .venv
.venv\Scripts\activate
python --version
pip install -r requirements-lab.txt
pip install -e . --no-deps
expsys scenarios
```

- `python --version` должен показать `3.12.4`.
- `requirements-lab.txt` — точные версии всех зависимостей из `uv.lock`, без пакетов
  разработчика (pytest, ruff, mypy). Пакеты скачиваются с PyPI.
- `pip install -e . --no-deps` ставит сам проект и команду `expsys` в режиме
  редактирования. Зависимости уже стоят, поэтому `--no-deps`: pip не будет их менять.
- `expsys scenarios` печатает список сценариев. Так видно, что установка работает.

Проверка без ключей и сети (FakeLLM):

```bat
expsys run --scenario ising_ground_state
```

Если pip пишет, что для пакета нет сборки под эту версию Python или Windows, ничего не
подбирайте вручную. Сохраните вывод: это вопрос разработчику.

## 3. Lab executor: ничего не устанавливается

Executor запускается из консоли Anaconda с `myenv` от имени администратора, с
`PYTHONPATH` на свой код. Всё описано в [lab_executor/README.md](../lab_executor/README.md)
(раздел «Запуск»). Первая проверка ПК:

```bat
python -m lab_executor doctor
```

Порядок первой сессии у стенда — [lab_executor/BENCH_CHECKLIST.md](../lab_executor/BENCH_CHECKLIST.md).

## 4. Обновление

```bat
cd C:\path\to\agentic-experimental-system
git status
git pull
```

- `git status` перед `pull`: локальных изменений быть не должно. Результаты прогонов
  (`runs/`, `lab_executor/state/`) в git не входят и при `pull` не трогаются.
- Если в `git pull` изменился `requirements-lab.txt`, в консоли основной системы
  (`.venv\Scripts\activate`) выполните `pip install -r requirements-lab.txt`.
- Если изменился `pyproject.toml` (например, новая команда), выполните ещё раз
  `pip install -e . --no-deps`.
- Executor обновляется самим `git pull`: в `myenv` ставить нечего.
- После обновления реестра (`lab_executor/registry/lab.json`) — снова
  `python -m lab_executor doctor`.

## Для разработчика: как обновить `requirements-lab.txt`

После любого изменения зависимостей (`uv add`, `uv lock`) в корне репозитория:

```bash
uv export --no-dev --no-hashes --no-emit-project --format requirements-txt -o requirements-lab.txt
```

Закоммитьте файл вместе с `uv.lock`: на лабораторном ПК pip ставит ровно эти версии.
