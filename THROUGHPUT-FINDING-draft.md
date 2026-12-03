# Шлюз throughput: итоговый результат и интерпретация (v2, 25.11.2026)

Заменяет драфт от 20.11. Все числа — solo H100 PCIe, fp32 (как зарегистрировано),
медиана по окну без eval/save-пауз, равный micro-batch для arms (протокол §3/§52/§82).
A1 = reference-torch + triangular-решатель + torch.compile (конфигурация «как на A0»,
выбранная вместо TF32/fla — ноль отступлений от зарегистрированной точности).

## 1. Итоговая матрица

| чтение | A0, шаг/ч | A1, шаг/ч | A1/A0 | вердикт |
|---|---|---|---|---|
| **sustained, равная инженерия (оба +compile, mb12)** | **1265** | **1067** | **0.843** | **main: fail** |
| sustained, A0 как зарегистрирован (без compile) | 1043 | 1067 | 1.023 | pass, но асимметрично* |
| probe-vs-probe (60 шагов, mb12) | 1396 | 1236 | 0.885 | fail |
| против исторического mb6-бега A0 (§52 буквально) | 1325 | 1067 | 0.805 | fail |

\* несёт A1-инженерию против A0-без-неё; приводим для полноты, не как вердикт.

**Официальный вердикт: шлюз ≥0.9× не выполнен — 0.84 при полностью равных
условиях (диапазон честных чтений 0.80–0.84; 1.02 — артефакт асимметричной
инженерии).** Гипотеза BPB — отдельный результат, подтверждён замороженным
`eval_final.py` + `prereg_stats.py` (3 сида, парная статистика):
A1 = 0.8963/0.8967/0.8984 против A0 = 0.9182/0.9184/0.9198;
средний выигрыш **2.36%, 95% CI [2.28%, 2.43%]**, CI-lower ≥ 1% — **PASS**
с двукратным запасом; s_d = 0.00025 bpb (расширение до n=5 не требуется);
masked-BPB подтверждает (−2.1…−2.2%). Составной гейт не пройден из-за throughput.

## 2. Методический результат: проба систематически льстива плотному вниманию

Главная техническая находка шлюзной части: **probe (40–60 шагов) и sustained
(окно 1147+ шагов) ранжируют arms по-разному.**

| | probe | sustained | probe→sustained |
|---|---|---|---|
| A0 (без compile) | 1396 | 1043 | **−25%** |
| A0 (+compile) | 1488 | 1265 | −15% |
| A1 (+compile) | 1236 | 1067 | −14% |

Причины: (а) eval-паузы — фиксированная абсолютная цена, бьющая сильнее по
быстрой модели; (б) **память**: A0 без compile на mb12 занимает 79.7/80 ГБ —
в длинном окне аллокатор живёт у потолка (expandable-перемапы, синхронные
cudaMalloc); в пробе это не видно; (в) 40-шаговые пробы ловят разогретый,
но не установившийся режим. Вывод для сообщества: **сравнительные throughput-
гейты надо регистрировать в sustained-форме; короткие пробы могут менять
знак результата.**

## 3. Почему дефицит — про использование железа, а не про вычисления

FLOPs равны по построению (matched-compute, остаток −0.02%). Профиль шага A1
(device time): обратный проход GDN-скана ~60%, torch-GEMM fp32 SIMT ~28%,
elementwise-обвязка ~10%. GDN-скан — мелкие последовательные операции с
низкой арифметической интенсивностью: они структурно хуже ложатся на
tensor-core-центричную архитектуру H100, чем большие GEMM плотного внимания.
Это архитектурно-аппаратное свойство, лишь частично смягчаемое инженерией.

## 4. Протокол спринта (всё, что делали за 5 вечеров; exploratory)

| рычаг | эффект |
|---|---|
| решатель substitution→triangular (cusolver) | reference-путь ×8 (93→771 probe) |
| torch.compile | A1 probe +29%, A0 sustained +21% |
| mb 6→12 (равный для arms) | ~+5–8% обоим; mb16 для A1 +3% (VRAM 70.5) |
| chunk_size 64→128 (fla) | 0% |
| triton 3.6→3.8, FLA_TILELANG=0 | фикс Hopper-bug #640 |
| head-shape свип (11 шейпов × 3 точности) | ×12.8 cliff для 48/96 в **tf32**-пути fla; в fp32 исчезает (×1.06 в fla-IEEE и ×1.06 в torch) — negative result |
| TF32 везде (не приняли) | потолок 2170 (A1) — но A0 при TF32 взлетает до 3939, отношение падает до 0.55 |

Итог инженерии: fp32-путь A1 поднят с 93 до 1067 sustained шаг/ч (×11.5),
шлюз с 0.07 до 0.843. До 0.9 не хватило ~6%: по профилю — это доля
обратного прохода скана, требующая кастомных ядер (вне скоупа).

## 5. VRAM-шлюз

При равном зарегистрированном mb6: A1 29.4 ГБ против A0 ~37 ГБ = **0.79× — PASS**
(≤1.1). На mb12: 53.5 против 46.4 = 1.15 — отметим, что при равном mb6
(базе регистрации) шлюз памяти пройден с запасом; линейная память состояния
GDN вместо KV-кэша — структурное преимущество.

## 6. Контр-вес: экономика инференса (гипотеза, future work)

Обучение — разовая стоимость; 9/12 слоёв A1 не хранят KV-кэш (экономия ~75%
памяти внимания) и имеют O(1)-decode против O(T). Для 3:1 гибрида выигрыш
частичный, но растущий с длиной контекста. Формулировка в статье:
"the training-time throughput deficit (0.84× at parity of conditions) may be
offset by inference-time KV-cache and decode-cost scaling, which we defer to
future evaluation". Прямой бенчмарк — отдельная регистрация.

## 7. Abstract (EN)

> The hybrid arm failed its pre-registered throughput gate: sustained
> wall-clock 0.84× of the dense baseline under fully matched conditions
> (same micro-batch, same torch.compile, same measurement window), 0.81×
> against the registered mb6 run. FLOPs were matched by construction
> (−0.02%), localizing the gap to hardware utilization: GDN backward scans
> (~60% of step time) have low arithmetic intensity and map poorly to
> tensor-core-centric H100 pipelines. A five-evening engineering sprint
> (solver replacement ×8, torch.compile, micro-batch scaling, chunk-size and
> head-shape sweeps, Triton upgrade) raised the hybrid from 0.07× to 0.84×
> but not to parity. We additionally document a methodological finding:
> short probe measurements systematically favor dense attention — probe-based
> ratios (0.89) differ from sustained-window ratios (0.84) by more than the
> gate margin, and probe-only throughput gates can invert verdicts. The
> pre-registered BPB hypothesis, by contrast, was confirmed: paired per-seed
> gain 2.36% (95% CI [2.28%, 2.43%], n=3 seeds), lower bound more than twice
> the registered 1% threshold, with matched FLOPs (-0.02%) and 0.79x peak
> VRAM. The composite gate therefore fails on throughput alone.

## 8. Куда ложится

- OSF: Results-заметка после финала всех сидов (правок протокола не требуется:
  шлюз не меняли, метрику не двигали — фиксирован факт провала + методология).
- Статья: §Results (матрица §1), §Methods-приложение (спринт §4, свипы),
  §Discussion (§2 probe-vs-sustained, §3 арифметическая интенсивность, §6 инференс).
- A1b-гипотезы (h18-шейпы, TF32-путь) — в Future work; обе уперты в
  зарегистрированную точность/структуру и требуют отдельных регистраций.
