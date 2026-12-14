# Agentic Experimental System

Мультиагентная система для автономных научных экспериментов. Сейчас работает в режиме
**симуляции** оптической установки «лазер → SLM → рассеивающая среда → камера»:
Изинг-машина на оптике (Delloye et al. 2023), калибровка матрицы передачи по одним
интенсивностям (GGS, Huang et al. 2021) и фазовое восстановление GS (Zhao & Chi 2020).

Целевой стенд — лаборатория PhotonicsAI (ЕГУ): SLM → жидкокристаллическая ячейка (LCC),
управляемая напряжением → камера. Основная задача лаборатории — **оптический reservoir
computing** (прогноз хаоса Курамото–Сивашинского); ключевая процедура — восстановление
матрицы передачи при разных напряжениях. Их знания уже в системе (карточки `lab`, каталог
типов экспериментов); работа с железом ещё впереди.

```
TaskRequest → Scientist → Experiment → Runner → Safety Validator → Simulation Backend
  (быстрый цикл в Python) → Scientific Core (метрики) → Analyst → DONE / REPLAN / REMODEL / ABORT
```

LLM никогда не считают числа и не управляют устройствами напрямую: все числа — из
детерминированного `scientific_core`, все команды проходят Safety Validator по Device
Registry. Подробности — в [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), история решений —
в [docs/DEVLOG.md](docs/DEVLOG.md).

## Быстрый старт

Требования: Python 3.12+, [uv](https://docs.astral.sh/uv/). Все команды — из корня репозитория.
Лабораторный ПК без uv: [docs/INSTALL_LAB_PC.md](docs/INSTALL_LAB_PC.md).

```bash
uv sync                      # окружение и зависимости
uv run pytest                # тесты (live-тесты пропускаются)
uv run expsys scenarios      # список демо-сценариев
```

### Офлайн-демо (FakeLLM, без ключей и сети)

```bash
uv run expsys run --scenario ising_ground_state       # слабый план → REPLAN → успех
uv run expsys run --scenario tm_calibration_focusing  # GGS 2-1 (γ=4) + фокусировка
uv run expsys run --scenario two_foci_coupling        # тонкая среда, overlap реплик
uv run expsys run --scenario runner_out_of_range      # валидатор отклоняет 500 мВт
uv run expsys run --scenario low_signal_diagnostics   # мало света → низкий snr → 10 мВт → успех
uv run expsys run --scenario tm_single_point_lab_protocol  # протокол TM лаборатории: joint gate → 9 кадров → успех
uv run expsys run --scenario lc_cell_qualification_dwell   # двойник LCC: dwell 5 с не хватает → 300 с → settled
uv run expsys run --scenario tm_voltage_sweep_hysteresis   # двойник LCC: TM вверх и вниз 1–12 Vpp, гистерезис D
uv run expsys run --scenario voltage_history_stability     # двойник LCC: 1,5 Vpp снизу и сверху (как retry02)
uv run expsys run --scenario lab_ising_twin                # Изинг лаборатории: 16 зон маски, 3 Vpp, окно 5 → REPLAN → разрыв ≤ 2%
uv run expsys show <experiment_id>                    # сводка прогона
uv run expsys report <experiment_id>                  # пересобрать рисунки и отчёт
```

Результаты: `runs/<experiment_id>/` — `state.json`, `iterations/`, `arrays/*.npy`,
`llm_calls.jsonl`, `figures/*.png`, `final_report.md` (отчёт на русском: таблицы и
рисунки; под каждым рисунком — что показано, как читать и вывод с числами). Рисунки строит
детерминированный код, не LLM; `EXPSYS_REPORT_FIGURES=false` их отключает.

Те же рисунки TM и регистрации по реальным точкам лаборатории (нужна локальная папка
`data/lab/`, в git её нет):

```bash
uv run python scripts/lab_tm_figures.py   # → runs/lab_figures/README.md + PNG
```

### Научные знания (knowledge pack)

Scientist получает все карточки `data/knowledge/cards/*.md` целиком в системном промпте
(поиска нет). Посмотреть пакет ровно в том виде, в каком его видит Scientist:

```bash
uv run expsys knowledge          # только knowledge pack
uv run expsys knowledge --full   # весь системный промпт Scientist (роль + пакет)
```

Версия для проверки физиком — [docs/knowledge_pack_review.md](docs/knowledge_pack_review.md).
Точный текст пакета каждого прогона сохраняется в
`runs/<id>/knowledge_pack.md`. PDF статей лежат только локально (`data/papers/*.pdf` в
`.gitignore`) — это первоисточники для людей, система их не читает.

Карточки с тегом `lab` пересказывают **неопубликованные** материалы лаборатории. Сами
материалы (`docs/lab/*.md`, `data/lab/`, `lab_reference/`) лежат только локально и в git
не попадают. Их код управляет реальным железом: его только читают, никогда не запускают
и не импортируют. Наши заметки о лаборатории:
[docs/lab/OPEN_QUESTIONS.md](docs/lab/OPEN_QUESTIONS.md) (вопросы руководителю),
[docs/lab/LAB_ANSWERS.md](docs/lab/LAB_ANSWERS.md) (его ответы и что мы с ними делаем) и
[docs/lab/TM_PROTOCOL_NOTES.md](docs/lab/TM_PROTOCOL_NOTES.md) (алгоритм восстановления TM).

Алгоритм TM лаборатории повторён в `scientific_core/tm_protocol.py` (в калибровке —
`algorithm: lab_multistart`). Сверка с архивными данными лаборатории и с синтетикой
печатает только агрегаты и ничего не пишет:

```bash
uv run python scripts/tm_protocol_report.py   # уровень 2 пропускается, если нет data/lab
```

Двойник ЖК-ячейки (среда симуляции `lcc`, `scientific_core/lcc_twin.py`) подогнан к
таблицам лаборатории; параметры лежат в `configs/worlds/lcc_twin.yaml` (только наши
подобранные числа). Перекалибровать / сверить / напечатать отчёт двойник ↔ лаборатория:

```bash
uv run python scripts/calibrate_lcc_twin.py           # отчёт (только агрегаты)
uv run python scripts/calibrate_lcc_twin.py --check   # конфиг совпадает с новым fit?
uv run python scripts/calibrate_lcc_twin.py --write   # записать configs/worlds/lcc_twin.yaml
```

Время в симуляции виртуальное: выдержки (`dwell`) и кадры двигают часы backend, никто не
спит. Выдержка по умолчанию — 120 с; сброс ячейки по правилу лаборатории — процедура
`procedures.reset_cell` (OFF 120 с → напряжение → 120 с). Пути к конфигам относительны текущей папки — запускайте из корня репозитория.

Тесты, читающие `data/lab`, пропускаются, если папки нет (у других разработчиков и в CI).

### Типы экспериментов

Scientist выбирает `task_type` из каталога
[configs/experiment_types.yaml](configs/experiment_types.yaml). Это данные, а не код:
новый тип добавляется правкой YAML. У каждого типа есть цель, входы, выходы, критерии
(только метрики `scientific_core`), правило приёмки лаборатории, статус (`implemented`,
`simulation_only`, `planned`, `out_of_scope`) и приоритет (`main` / `low`). Тип вне
каталога допустим, если Scientist задал о нём open question; тип `out_of_scope`
(лаборатория решила его не делать) Scientist не выбирает. Основной цикл лаборатории:
захват → TM → Изинг. Из лабораторных типов работают (симуляция) `tm_single_point`
(`joint_gate ≥ 1`) и на двойнике LCC `tm_voltage_sweep`, а также `lc_cell_qualification`
и `voltage_history_stability` (`priority: low`, вне основного цикла). Проверка захвата —
`planned`; RC и «масштаб и другие задачи» — `out_of_scope`.

### С настоящей LLM (OpenRouter)

```bash
cp .env.example .env   # заполнить OPENROUTER_API_KEY и DEFAULT_MODEL (или модели по агентам)
uv run expsys run "Find the optical Ising ground state for N = 16 spins" --llm openrouter
uv run expsys run --scenario two_foci_coupling --llm openrouter   # мир сценария, реальные агенты
uv run expsys run --scenario tm_calibration_focusing --llm openrouter --approve
uv run expsys run --scenario ising_ground_state --llm openrouter --model <другая/модель>
```

`--scenario` с OpenRouter задаёт только «мир» симуляции (тип среды, seeds) и текст задачи;
ответы агентов генерирует модель. `--approve` — подтверждение перед каждым `execute()`.
Ограничители: `--max-iterations`, `EXPSYS_MAX_LLM_CALLS` (бюджет вызовов LLM на прогон).
`--model` разово заменяет модель всех агентов (`.env` не меняется). Модель и время каждого
вызова — в `final_report.md` и в `expsys show <id>`. Для моделей без `response_format`
(например, бесплатные reasoning-модели) поставьте `EXPSYS_LLM_STRUCTURED_MODE=text` и
увеличьте `EXPSYS_LLM_TIMEOUT_S`.

Офлайн-тесты не читают `.env` и переменные провайдера; только `@pytest.mark.live`.

## Разработка

```bash
uv run pytest                    # параллельно (pytest-xdist, -n auto), ~45 с на 4 ядрах
uv run pytest -n 0               # последовательно (~60 с): для отладки, pdb, print
uv run ruff check . && uv run ruff format --check .
uv run mypy                      # strict (src, tests, scripts)
EXPSYS_RUN_LIVE=1 uv run pytest -m live   # реальный OpenRouter (нужен ключ, платно)
```

Параллельный запуск задан в `addopts` (`-n auto --dist loadgroup`). Тесты, которым нужна
фикстура `scenario_run`, `conftest.py` отправляет на один воркер, иначе каждый воркер
прогонял бы сценарии заново. Ещё `conftest.py` делает OpenBLAS однопоточным: без этого
многопоточный BLAS в нескольких воркерах перегружает ядра, и прогон зависает.

## Структура

```
configs/devices/simulation.yaml   Device Registry (симуляция; генератор — история лаборатории, не подтверждено)
configs/scenarios/*.yaml          демо-сценарии: задача + мир симуляции + ответы FakeLLM
configs/experiment_types.yaml     каталог типов экспериментов (выбор task_type)
configs/worlds/lcc_twin.yaml      подобранные параметры двойника LCC (scripts/calibrate_lcc_twin.py)
data/knowledge/cards/*.md         карточки знаний: статьи + материалы лаборатории (тег lab)
docs/lab/                         наши заметки о лаборатории (материалы лаборатории — локально)
src/experimental_system/
  schemas/         Pydantic-контракты (extra="forbid")
  devices/         YAML-реестр + Safety Validator
  scientific_core/ оптика, модели T, Изинг, GGS/GS, протокол TM, двойник LCC, метрики
  optimization/    быстрый внутренний цикл (batch-flip, simulated annealing)
  backends/        интерфейс backend + SimulationBackend
  knowledge/       карточки → knowledge pack (проверка, лимит размера)
  experiment_types.py  загрузка каталога типов экспериментов
  llm/             LLMClient, OpenRouter, FakeLLM, логирование и бюджет
  agents/ prompts/ Scientist, Experiment, Runner, Analyst + системные промпты
  orchestrator/    граф LangGraph, отчёт
  figures/         рисунки отчёта: данные → подписи (RU) → PNG (matplotlib)
  storage/         runs/<id>/…
  app.py cli.py    сборка компонентов и CLI `expsys`
```
