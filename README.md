# Сравнительный анализ моделей решёточного газа HPP (D2Q4) и FHP (D2Q6)

## Результаты моделирования

![Сравнение изотропии HPP и FHP](fig1_isotropy_comparison.png)

![Роль трёхчастичных столкновений](fig3_three_body_invariant.png)

![Обтекание цилиндра](fig4_cylinder_flow.png)

## Ключевые особенности реализации

- Полная NumPy-векторизация операторов столкновений и переноса для квадратной (`HPPModel`) и гексагональной (`FHPModel`) решёток.
- Периодические и отражающие (`bounce-back`) граничные условия.
- Количественная оценка угловой анизотропии фронта давления.
- Исследование роли трёхчастичных столкновений в разрушении ложных (нефизических) инвариантов FHP.
- Сравнение макроскопических полей скоростей при обтекании цилиндра в канале.

## Структура проекта

```text
lga-hpp-fhp-hw/
├── .github/
│   └── workflows/
│       └── tests.yml
├── .gitignore
├── requirements.txt
├── models.py
├── cli.py
├── test_lga.py
└── README.md
```

## Установка и запуск

Требуется Python 3.9 или новее.

Клонирование репозитория и переход в папку проекта:

```bash
git clone https://github.com/golichnicov/lga-hpp-fhp-hw.git
cd lga-hpp-fhp-hw
python -m venv venv
```

Активация виртуального окружения:

**Windows (PowerShell):**
```powershell
venv\Scripts\Activate.ps1
```

**Windows (cmd):**
```bat
venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

Установка зависимостей:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Запуск тестов

```bash
pytest -v
```

## Автоматическая проверка через GitHub Actions

При каждом отправленном коммите в ветку `main` и при создании Pull Request в `main` GitHub Actions автоматически устанавливает зависимости и запускает `pytest -v`.

Результаты проверки можно посмотреть во вкладке **Actions** репозитория. При необходимости workflow также можно запустить вручную через **Actions → Tests → Run workflow**.

## Запуск вычислительных экспериментов через CLI

### Сравнение изотропии HPP и FHP

```bash
python cli.py isotropy --steps 48 --ensembles 12
```

Создаёт `fig1_isotropy_comparison.png` и выводит коэффициенты анизотропии кольца фронта.

### Влияние трёхчастичных столкновений

```bash
python cli.py three-body --steps 150
```

Создаёт `fig3_three_body_invariant.png`.

### Обтекание цилиндра

```bash
python cli.py obstacle --steps 200
```

Создаёт `fig4_cylinder_flow.png`.

Все графики сохраняются в текущей рабочей папке.
