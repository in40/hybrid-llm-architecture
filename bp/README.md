# BP-GDN — воспроизведение

Всё исследование воспроизводится из этого каталога **без внешних сервисов**:
синтетика рендерится на месте, модели обучаются с нуля, детекция экрана —
классический CV (не VLM).

## Карты файлов

Данные и обучение (главная ветка, RQ1):
- `bp_config.py` — обязательный арбитр конфигов (вся арифметика параметров только здесь)
- `bp_render2.py` + `aug_config.json` — рендер синтетики (train 10k + synval 5k)
- `freeze_manifest_bp.py` — merkle-манифест заморозки данных (→ `bp_manifest.json`)
- `bp_model.py` — BPNet: arms A0 (dense), A1 (GDN 3:1); i=480/472/670
- `bp_train.py` — обучение руки; сиды 42/123/456
- `bp_themeasure.py` — pre-measure B (RAM/латентность, протокол §7: соло, ABAB, медиана)

Прикладной трек (§13, foreknowledge):
- `bp_rows.py` — valley-локатор строк (детерминированный, без ML)
- `bp_screen.py` — **self-contained детектор экрана (Otsu+контур, без VLM)** —
  замена VLM-bbox для независимого воспроизведения
- `bp_pulse.py` — тренинг полосной модели (флаги `--locator`, `--persp`)
- `bp_finetune.py` / `bp_finetune_a0p.py` — дообучение гибрида / dense-контроля
- `bp_band_eval.py` — eval-only харнес полос (тот же split, флаги `--locator --fallback`)
- `eval_fresh2.py` — one-shot харнес замороженного теста (stack v2, batch 4)
- `bp_tta.py`, `bp_combined.py` — TTA-голосование
- `label_server.py` — UI ручной проверки меток (:8096)

Диагностика (история решений): `a0_*.py`, `diag_*.py`, `dev_rect_check.py`,
`validate_screen.py` (валидация self-детектора против VLM-bbox: IoU + локатор).

Хроника чисел и раундов ревью: `APPLIED-RESULTS.md`.
Текст предрега: `BP-GDN-prereg-text.md`. Статус-драфт: `BP-GDN-proposal-draft.md`.

## Порядок воспроизведения

1. `python3 bp_render2.py` → train/synval; `python3 freeze_manifest_bp.py` → манифест.
2. Обучение: `bp_train.py` для A0(i=480), A0p(i=670), A1(i=472), сиды 42/123/456.
3. Метрика: synval triple на полном synval 5000; пороги ≥0.90 / ≤0.05 (см. предрег §1).
4. Стоимость: `bp_themeasure.py` на остывшей машине соло.
5. Real-photo (будущая пачка 5): `bp_screen.py` → `bp_rows.py` → полосные модели →
   голосование большинства ≥5 кадров на измерение. Заморозка sha256 стека до съёмки.

## Известные зависимости от внешних сервисов (исторические)

- `label_archive*.py` — предзаполнение меток VLM через локальный diary-API;
  ground truth всегда подтверждался человеком (`labels_reviewed.json`), VLM —
  только ускоритель разметки.
- Замороженный стек batch 4 (0.511) использовал VLM-bbox как front-end —
  задекларировано в предреге §6.7; стек v3 для пачки 5 переходит на
  `bp_screen.py` (см. валидацию `validate_screen.py`).
