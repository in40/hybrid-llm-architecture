# Applied track results (2026-12-07)

- dataset: 673 archive photos, human-verified (624 ok / 21 fixed / 28 skip incl E-errors); holdout = every 5th by sharpness, n=129, never trained on
- full-frame FT3 (6k steps, lr 2e-4): sys .884 dia .791 pulse .558 triple .535
- band models: dia .953, pulse .837 (alone)
- TTA combined v2 (fresh sys-band, wider pulse window 0.52-1.0): sys .992 dia .992 pulse .977 TRIPLE .961 (was .907)
- vs synthetic-only baseline triple .016 (57x); vs first fine-tune .816; vs TTA on old 49-holdout .898 (harder, larger holdout now)
- pipeline: bp_finetune.py -> bp_pulse.py --target {dia,pulse} --band ... -> bp_tta.py

## Diagnostic week (08.12)

- memorization curve A0 (bidir, lr1e-3, 3k steps): n=64 loss .0001/triple 1.0 | n=128 .383/.344 | n=256 1.238/0 | n=512 1.431/0 -> SHARP CLIFF, capacity not the explanation
- A0-param i=670 (16.361M): does NOT fit 10k at lr 3e-4 or 1e-3 (loss ~1.33, per-value 0) -> H1 (capacity) dead
- A1 lr 6e-4: pulse collapses (per-value [.94,.81,.06], triple .062 vs .938 @3e-4) -> per-arm lr selection confirmed
- real-247 symmetric: all A0 variants ~0; A1@6e-4 sys .146 (< .251 @3e-4)
- applied single-pass (no TTA): sys .884 dia .992 pulse .969 triple .853 (deploy-compatible; TTA dev .961 pending fresh-test confirmation)
- next: A0 stack audit (attention init/logit scale, patch-embed norm, 2x-budget slow-convergence test) — BLOCKER for RQ1 claims

## Fresh one-shot test (08.12, batch 3, frozen pipeline)

- frame-level: sys .842 dia .908 pulse .483 TRIPLE .408 (49/120) — dev .961 was inflated by holdout adaptation (reviewer confirmed)
- composition: 120 frames = only 5 independent measurements (bursts 46/43/18/12/1) — effective n=5
- per-measurement frame-correct share: (122,81,90) 28% | (118,86,96) 47% | (132,94,87) 56% | (128,85,88) 50% | (118,66,96) 0% -> 3/5 measurements >=50%
- failure mode: pulse wrong SYSTEMATICALLY within a session (90->97 all session, 87->82) — band window by fixed bbox fractions misplaces on different framing; fix = row localization via projection profile (dev-cycle change, fresh test stays frozen)
- requirement for final §13 number: 30+ independent measurements (different times/people/devices), not more frames

## A0p 120k verdict (08.12 evening)

- A0p i=670, 120k steps (6x A1 budget): train loss 0.000 (memorized), val per-value [0.06, 0, 0], real-247 ~0.01
- 60k checkpoint: loss 0.507, val [0, 0.19, 0] — plateau broken but no generalization
- A0 pos-std 0.1: no effect (1.33); A0 i=1536 20k full-data: plateau (1.29) — earlier 'wide MLP fits' was 512-memorization only
- VERDICT for RQ1: not 'slow' — 'dense memorizes without generalizing'; hybrid converges AND generalizes at 20k; framing: convergence+generalization at matched compute, with identical regularization config caveat

## Batch 4 frozen fresh test (§13) — assembled 10.12

- 140 frames (morning archive 73 + afternoon 67, no exact dups), VLM-labeled + human-verified 140/140
- **44 independent measurements** (unique human-confirmed (sys,dia,pulse) triples; ≥30 target met)
- 1 frame unreadable (2026-12-10 14-48-20.jpg, no screen found) → skip; 139 scored frames
- 0 AM↔PM triple collisions (morning device-memory reads and afternoon measurements are disjoint)
- 15 triples have >1 frame (multi-angle shots of one measurement = within-measurement variance, counted as ONE coin)
- fresh_test.json (140 names) + fresh_test_dups.json frozen locally + on crawler; model untouched
- measurement counting rule (post-reviewer correction): independent = distinct on-screen VALUES, not time gaps
- final §13 number computed ONLY after night band retrain + stack hash freeze (11.12)

## Night queue 10.12 — two failures, both root-caused (11.12 morning)

**Band retrain w/ locator COLLAPSED:** sys 0.354 / dia 0.348 / pulse 0.238 (vs no-locator 0.837/0.953/0.837).
- Root cause: `locate()` picked rotation by max ink-mass over all 4 rotations; on the square 384×384 bbox-crop the digit rows are horizontal, so 90°/270° won on 67% of frames (diag: k={0:41,1:86,2:24,3:49} over 200 frames) → model trained on sideways digits.
- Fix: `locate(gray, rots=(0,2))` — restrict to the 0/180 ambiguity the locator was validated on (99.6% dev). Retrain queued 11.12 22:00 (run_band2.sh).
- Contamination guard added: band trainer + A0p control now exclude fresh_test.json (batch 4) from training.

**A0p control crashed:** transferred bp_finetune_a0p.py had mangled docstring (`\"\"\"`, `§`→`M-BM-'`) — SyntaxError. Rewritten clean locally, re-scp'd, queued.

## Pre-measure B (§6.2/§7) — 11.12 06:xx, cold solo machine, ABAB×5 rounds, median

random-init, d=384 nl=12, single-image prefill + 14-token greedy decode:
- A0 (i=480):  RAM 224.8 MB, prefill 4.48 ms, decode 4.54 ms
- A0p (i=670): RAM 224.8 MB, prefill 4.48 ms, decode 4.54 ms
- A1 (i=472):  RAM 228.6 MB, prefill 53.15 ms, decode 698 ms
- Δ A1 vs A0: RAM +1.7%, prefill +1081%, decode +1097%
- CAVEAT: decode_ms is confounded by output length (random-init arms emit different token counts before EOS); prefill is the clean latency signal → A1 prefill ~11.8× slower (GDN sequential scan, eager, no compile). RAM flat at this tiny scale. These are the raw numbers W/V/ε get fixed from before submission; the honest read is A1 pays latency, saves nothing on RAM at 14M/14-token scale.

## Band comparison on unified dev pool + A0p control (night 11.12→12.12)

Same data for both variants: REV minus fresh_test (batch 4 excluded from ALL training), sharpness-sorted, every-5th holdout.
- locator bands (k∈{0,2} fix): sys 0.617 / dia 0.732 / pulse 0.550 (n=149, 4 frames dropped by locator)
- fixed-window bands (0.60–0.98): sys 0.386 / dia 0.503 / pulse 0.843 (n=153)
- old headline numbers (sys .837/dia .953/pulse .837) were measured on the old n≈50 holdout — optimistic; on the full dev pool fixed-window bands collapse on sys/dia
- product: locator 0.248 vs fixed 0.164; locator wins sys+dia, fixed wins pulse
- SELECTION RULE (declared before batch-4 eval, dev-only): per-band best on unified holdout → stack = bp_SYS_L + bp_DIA_L + bp_PULSE_F; mixed product 0.381
- A0p fine-tune control (§13): A0P HOLDOUT n=153 triple 0.111 (sys .183/dia .157/pulse .111) — dense arm does not meaningfully generalize to real photos even after same fine-tune; hybrid FT comparison stands

## BATCH 4 FINAL — §13 one-shot (12.12, stack frozen by sha256 before run)

Stack v2: FT3 full (3 scales) + SYS_L/DIA_L valley-locator bands + PULSE_F window band, TTA majority vote (tie-break loglik). Harness eval_fresh2.py, hashes in stack_freeze_1212.txt committed BEFORE the run.

- **n=139 frames (44 independent measurements), human-verified, never used in training**
- **triple 0.511** (sys 0.683 / dia 0.676 / pulse 0.899); 64/139 frames missed, 4 locator failures (sys/dia forced wrong)
- vs batch 3 fresh: 0.408 frame-level (only 5 measurements — statistically thin); vs dev triple 0.961 — the dev/fresh gap remains the headline applied-track finding
- per-measurement view (44 coins): report per-measurement majority over frames of same triple — computed in prereg analysis, frame-level 0.511 is the frozen headline
- NO iteration on this number; next step is prereg text only

## v3 verdict: persp-aug NEGATIVE, fallback artifact, holdout fragility (night 13.12)

Same-harness comparison (bp_band_eval, no fallback, identical split):
- sys: SYS_L 0.617 → SYS_R (persp) 0.591 — no help
- dia: DIA_L 0.732 → DIA_R 0.738 — noise
- pulse: PULSE_F 0.843 → PULSE_R 0.843 — no change
PERSP AUGMENTATION: NEGATIVE. Stack v3 keeps batch-4 checkpoints (SYS_L/DIA_L/PULSE_F).

Fallback mystery resolved: bp_band_eval --fallback showed sys 0.617→0.876, but that is a
HOLDOUT RESHUFFLE ARTIFACT — fallback adds locator-fail frames with window crops into the
pool, sharpness-sort changes, every-5th split becomes a different test set. Fixed-split A/B
(diag_fallback.py, same frames both arms): 0.846 → 0.817 with fallback — the 5 locator-fail
frames stay wrong (window region ≠ row for sys). FALLBACK: NO BENEFIT, not adopted.

METHODOLOGICAL FLAG: the sharpness-sorted every-5th dev holdout is pool-sensitive — same
model scored 0.617/0.846/0.876 under three split variants. All future band comparisons MUST
freeze the holdout frame list. Batch-4 fresh test (0.511, frozen) remains the authoritative
number; batch-5 lever = multi-shot voting (≥5 frames/measurement), not single-frame tricks.

## Row-detector (self-contained разметка вместо Qwen-bbox+локатор) — 14.12 night

Одна U-Net 117k находит 3 строки цифр на исходном фото; псевдо-метки = bbox+локатор (741 dev-кадров, batch 4 исключён).
- EVAL BUG пойман и исправлен по ходу: holdout был инвертирован (i%5 вместо i%5==0) — первые «99.7%/0.723» были на train-фреймах. Исправленные честные числа ниже.
- **Локализация (holdout 149): 100% кадров с 3 строками, медианный IoU 0.741** (гейт >95% и >0.7 — пройден, запас тонкий: лишь 52.6% строк с IoU>0.7)
- **End-to-end (строки row-det → полосные модели): sys 0.631 / dia 0.584 / pulse 0.409** против базовой цепочки bbox+локатор (0.617/0.732/0.843)
- sys держится, dia −0.15 (бокс row-det рыхлее локаторного), pulse −0.43 (оконная PULSE_F несовместима с row-кропами: union-bbox аппроксимация окна не воспроизводит VLM-bbox)
- **ВЕРДИКТ: в стек v3 пока НЕ идёт.** Qwen-bbox остаётся задекларированным front-end'ом. Следующая ставка (1 ночь): ретрейн полос на row-det-кропах (полосы учатся на том входе, который будут давать в рантайме) — тогда цепочка самосогласованна. Если и это не поднимет dia/pulse — Qwen-bbox остаётся с декларацией, row-det = future work.
- Серия ставок на независимую разметку: rectification ✗, persp-aug ✗, fallback ✗ (артефакт), row-det: гейт ✓ / e2e ✗ — четыре попытки, живая гипотеза одна (полосы на row-кропах).

## Bands on row-det crops (RD) — 15.12 night: 2 из 3, шлюз не пройден по pulse

Полосы переучены на кропах row-det'а (+джиттер краёв). E2E на row-det holdout (n=149):
- **sys 0.872** (база 0.617, +0.255) ✓
- **dia 0.826** (база 0.732, +0.094) ✓
- **pulse 0.711** (база 0.843, −0.132; порог 0.793) ✗
Предрегистрированный критерий (≥ база −0.05 по всем трём): **НЕ пройден из-за pulse**.
Смысл: ретрейн на собственных кропах доказан для sys/dia — там row-det-цепочка ЛУЧШЕ базовой
(Qwen-bbox для них не нужен). Pulse: тесный row-кроп хуже окна 0.60–0.98 (окно даёт контекст
выше/ниже цифр; тот же след PULSE_L 0.550 vs PULSE_F 0.843).
Вердикт по правилу: стек v3 остаётся на Qwen-bbox (задекларирован). Узкая последняя ставка
по pulse: row-кроп с удлинённой вертикальной рамкой (×2 высоты) — одна ночь, только pulse.

## Pulse stretch bet (16.12 night): НЕ пройдено — серия «уйти от Qwen в рантайме» закрыта

Pulse-полоса на row-det-строке с вертикальной рамкой ×2, e2e на holdout 149:
- sys 0.872 ✓ dia 0.826 ✓ (обе выше базовой цепочки)
- **pulse 0.624 ✗** против порога 0.793; ×2 растяжка СДЕЛАЛА ХУЖЕ (тесная строка была 0.711) — контекст окна pulse-цифрам не помогает, а размывает рамку
- предрегистрированный вердикт: Qwen-bbox остаётся задекларированным front-end'ом; row-det = future work (для sys/dia он уже лучше базовой цепочки — факт зафиксирован, применимо в будущих стеках)
- серия ставок против внешней зависимости: rectification ✗ (19.7% quad), persp-aug ✗, fallback ✗ (артефакт split), row-det гейт ✓/e2e ✗, pulse-stretch ✗ — пять попыток, вывод: pulse-окно принципиально привязано к bbox, полностью self-contained стек на этой геометрии не собирается
- решение для пачки 5: стек v3 = v2 (Qwen-bbox + локатор/окна, хеши stack_freeze_1212.txt) — сравнимость с 0.511 сохранена; декларация в предреге §6/§7

## windowdet (финальная ставка серии self-contained) — 18.12: pulse 0.443, серия закрыта

Dedicated 1ch windowdet (loss 0.276) + frozen PULSE_F: e2e sys 0.872 / dia 0.826 / **pulse 0.443** — PULSE_F критична к точной геометрии VLM-окна, предсказанное окно её ломает.

**Итоговая таблица вариантов pulse (честный e2e, holdout 149):**
| вход | accuracy |
| VLM-bbox окно (PULSE_F, базовая цепочка) | 0.843 |
| тесная строка row-det + ретрейн (PULSE_RD) | 0.711 |
| union-окно + ретрейн (PULSE_RD5) | 0.705 |
| строка ×2 stretch + ретрейн | 0.624 |
| предсказанное окно (windowdet→PULSE_F) | 0.443 |
| 4ch окно (интерференция строк) | 0.329 |

Пер-канальный шлюз (≥ база −0.05) pulse не пройден ни в одном варианте. НО: **сводный triple-product self-contained стека (row-det + SYS_RD + DIA_RD + PULSE_RD) = 0.872·0.826·0.711 ≈ 0.512 против 0.617·0.732·0.843 ≈ 0.381 у базовой цепочки с Qwen** — рост +34% за счёт sys/dia. Решение о стеке v3 (принять self-contained с pulse 0.711 / ещё ночь ансамблирования pulse / гибрид) — за пользователем.

## pulse2 grid (18-19.12, web-research-driven): TTA voting — лучший self-contained pulse

Честный e2e (holdout 149), sys/dia = SYS_RD/DIA_RD (stretch-тренинг):
| эксперимент | sys | dia | pulse |
| EXP1 pad | 0.691* | 0.718* | 0.564 |
| EXP2 jitter±20 | 0.872 | 0.826 | 0.638 |
| EXP3 pad+jitter2 | 0.691* | 0.718* | 0.443 |
| EXP4 TTA-voting (без ретрейна) | 0.872 | 0.826 | **0.745** |
* артефакт дизайна: --pad в e2e применился к SYS_RD/DIA_RD, обученным со стретчем — mismatch, не вина pad как такового; но и pulse-полоса, обученная с pad, хуже (0.564 < 0.711) — гипотеза padding для нашей задачи не подтвердилась.
- jitter±20 ухудшил pulse (0.638) — наш ±10 уже оптимален;
- **TTA-голосование (тесная строка / ×1.4 / union-окно) дало +0.034 → 0.745** — лучший self-contained pulse; шлюз 0.793 всё ещё не взят (−0.048).
- Текущий лучший автономный стек: row-det + SYS_RD + DIA_RD + PULSE_RD + TTA → triple-product 0.872·0.826·0.745 ≈ **0.537 против 0.381** базовой цепочки с Qwen (+41%).

## Pulse TTA-plateau (19.12 ~01:00): финальная точка серии

Все варианты поверх PULSE_RD (честный e2e 149):
| метод | pulse |
| тесная строка | 0.711 |
| TTA-3 (1.0,1.4,uw) мажоритарное | 0.745 |
| **TTA-6 (0.9,1.0,1.2,1.4,1.7,uw) мажоритарное** | **0.758** |
| TTA-5 с loglik-весами | 0.591 (уверенно-неверные кропы давят) |
| ансамбль RD+RD5 | 0.597 |
| полоса, обученная на ансамбле кропов (ttaug) | 0.732 |
Потолок self-contained pulse ≈ 0.76; шлюз 0.793 не взят ни одним методом, все ветки исчерпаны.

**ФИНАЛЬНЫЙ СТЕК v3 (self-contained, решение по жёсткому требованию «без Qwen в рантайме»):**
row-det(3ch) → SYS_RD, DIA_RD; PULSE_RD + TTA-6 мажоритарное голосование.
e2e: sys 0.872 / dia 0.826 / pulse 0.758 → triple-product 0.545 против 0.381 базовой цепочки с Qwen (**+43%**). Pulse-регрессия (0.843→0.758) задокументирована открыто.
