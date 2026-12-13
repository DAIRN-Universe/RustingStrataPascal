# RS09-C / RS09-D — Базовая аппаратная приёмка `v1.8.3` на Lenovo и продвижение в `main`

- **Кандидат:** `integration/pascal-v1.8.3`, SHA `c38557856b52d76f65e760ff860372e0024dbc21` (поверх `RustingStudio/RustingStrata v1.8.3` `6a41cfabe08c82b9ba312a4a8a28aeec0d45d13a`).
- **Целевой стенд:** Lenovo Home Server, NVIDIA GeForce GTX 1050 Mobile (Pascal, SM 6.1, `2,091,253,760` Б VRAM / `2,026,045,439` Б свободно после инициализации CUDA), драйвер `580.196.07`, CUDA runtime `13.0`, NVRTC `12.4.131`.
- **Локальные артефакты отчёта (Acer):** `/home/svininykh-av/DAIRN/reports/RustingStrataPascal/rs09-v183-c3855785/`.
- **Решение RS09-C:** **GO для продвижения в форковую ветку `main` по итогам базовой аппаратной приёмки.**
- **Статус RS09-D:** `integration/pascal-v1.8.3` (`c3855785`) продвинут в `main` без `--force`; исторические и рабочие ветки (включая `contrib/pascal-v1.8.3` = `e9b284fd`) сохранены.

## Происхождение исполняемого файла

Предварительно собранный на Acer бинарник (`f238624813829fbf90f574ef407817d61e551c8a5889f540ab5ca30ce683f46e`) отсутствовал на Lenovo при запуске RS09-C, поэтому на Lenovo был выполнен изолированный локальный билд того же самого коммита `c3855785`:

- Инструментарий: Rust `1.95.0`, `cargo build --release --locked --bin rustingstrata -j 2` (`CARGO_BUILD_JOBS=2`, `CARGO_INCREMENTAL=0`, время сборки `8m 35s`, exit `0`).
- Бинарник: `/home/svininykh/build/RustingStrata/rs09-v183-c3855785/target/release/rustingstrata` (`SHA256: 138077565ed27c67f5ea4f1fc9925b1b101461a6adf6ec8fe403cadfeb1f5eed`).
- Системная совместимость: glibc `2.43`, максимальный требуемый символ ELF — `GLIBC_2.39`, `ldd` без неразрешённых зависимостей, x86-64 (i5-8300H AVX2/FMA/`x86-64-v3`).

## Сводка тестов RS09-C и сравнение с RS08-B2 (`7dfcd36e`)

Общие параметры прогонов A–C: `STRATA_EXPERIMENTAL_PASCAL=1`, `STRATA_NO_GRAPH=1`, `--gpu --backend cuda --kv f16 --ctx 256 --chunk 32 --vram-margin 512`, greedy, prompt `"Why is the sky blue?"`.

| Прогон / модель | SHA256 модели | Результат | Prefill / decode tok/s (RS08-B2) | Пик VRAM | Пик RSS / system RAM | Макс. CPU / GPU; exit |
|---|---|---|---|---:|---:|---:|
| A — `Ternary-Bonsai-2-2B-PTQ1_0.gguf` (`--pascal-ptq-unpack`, 64 tok) | `36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa` | PASS (холодная NVRTC-компиляция `17,138,128` Б SM 6.1 cubin + PTQ1_0 unpacker, `5m19.07s`) | `39.86 / 54.53` (`41.59 / 54.89`) | `671 MiB` | `2,462,644 KiB` / `3,386 MiB` | `60.0°C / 47°C`; `0` |
| B — `Ternary-Bonsai-2-2B-Q2_0.gguf` (64 tok) | `c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650` | PASS (hit cubin-кеша, `2.52s`) | `38.59 / 54.10` (`38.75 / 54.35`) | `639 MiB` | `912,252 KiB` / `1,518 MiB` | `49.0°C / 51°C`; `0` |
| C — `Ternary-Bonsai-2-9B-Q2_0.gguf` (`--pascal-resident-layers 12`, `STRATA_PASCAL_VALIDATE_GEOMETRY=1`, 32 tok) | `1f884aa56aacd2bbbb2e4b7abaead2b1102b74a9c75a23fc33dab916813a384d` | PASS (dense streaming: `40,702,632,960` Б, `660` H2D-передач, буфер `61,089` КБ, `13.93s`) | `6.95 / 3.02` (`6.90 / 3.06`) | `1,215 MiB` | `4,079,908 KiB` / `2,682 MiB` | `58.0°C / 49°C`; `0` |

### Дополнительные проверки и термоконтроль

- **Test D (отрицательная проверка допуска):** запуск `Ternary-Bonsai-2-2B-Q2_0.gguf` со снятым `STRATA_EXPERIMENTAL_PASCAL` и `--backend cuda --gpu` завершился с exit `1` и явным отказом (`NVIDIA GeForce GTX 1050 is sm_61: the CUDA backend requires sm_70 or newer...`), без генерации токенов и без скрытого отката на CPU.
- **Интерактивный чат (`interactive-chat-direct.log`):** `Ternary-Bonsai-2-2B-PTQ1_0.gguf`, `--ctx 2048 --chunk 32 --vram-margin 512 --pascal-ptq-unpack --think false --system "Answer briefly and directly." -n 32`, 2 хода с сохранением контекста (`"Ada"`), decode `51.5 tok/s` (`16` tok) и `48.7 tok/s` (`9` tok), пик VRAM `685 MiB`, RSS `836,628 KiB`, max CPU/GPU `52.0°C / 50°C`, время `2.28s`, exit `0`.
- **Термозащита и состояние системы:** исходное состояние `no_turbo=1` не изменялось и подтверждено после завершения; максимальные температуры по всем прогонам составили `60.0°C` CPU / `55°C` GPU (промежуточный чат-повтор `-n 64`); swap не использовался; после завершения `nvidia-smi` показал `0 MiB` занятой VRAM.

## Границы выполненной приёмки (что подтверждено, а что остаётся pending)

- **Подтверждено:** загрузка и SM 6.1 NVRTC-компиляция/кеш на `v1.8.3`, явный отказ SM 6.1 без opt-in, резидентный инференс `2B PTQ1_0` / `2B Q2_0`, синхронный dense streaming `9B Q2_0` (`12/32` resident) в бюджете 2 GiB VRAM и 2-ходовой чат (`ctx 2048`).
- **Остаётся PENDING (не закрыто базовой приёмкой):**
  - **L2 / L3:** изолированные ядерные тесты на GPU и санитайзеры CUDA (`compute-sanitizer` memcheck/racecheck/synccheck) на базе `v1.8.3`;
  - **L4 / Issue #4:** полная пологитная (full-logit) проверка численного совпадения с CPU-эталоном (включая тест усечения контекста / prefix-cache miss для рекуррентного состояния DeltaNet/conv);
  - **L5 и внешние архитектуры:** расширенная длительная нагрузка, проверка отсутствия регрессий на реальном оборудовании SM 7.0+, HIP и Vulkan.
