# Changelog

## [0.4.0](https://github.com/rcgsheffield/stanage-llm/compare/v0.3.0...v0.4.0) (2026-12-23)


### Features

* **ollama:** support job arrays and resuming in the batch job ([#79](https://github.com/rcgsheffield/stanage-llm/issues/79)) ([c1c273c](https://github.com/rcgsheffield/stanage-llm/commit/c1c273cf730cea855bd1fb68c60d8142876f7db4))
* **snakemake-vllm:** run up to 12 shards at once and document queue times ([#80](https://github.com/rcgsheffield/stanage-llm/issues/80)) ([5285751](https://github.com/rcgsheffield/stanage-llm/commit/52857513006bb9f9ba081ff99f28c4bd97ce88d6))
* support RTX PRO 6000 (rtx6000) GPUs on Stanage ([#76](https://github.com/rcgsheffield/stanage-llm/issues/76)) ([0f035eb](https://github.com/rcgsheffield/stanage-llm/commit/0f035ebef180ea6a22a1a536dd0d75e1fadb9b15))


### Bug Fixes

* **deps:** bump container images ([#78](https://github.com/rcgsheffield/stanage-llm/issues/78)) ([a2b383c](https://github.com/rcgsheffield/stanage-llm/commit/a2b383c406e5c08d1235004f52d9189c5615768b))

## [0.3.0](https://github.com/rcgsheffield/stanage-llm/compare/v0.2.1...v0.3.0) (2026-12-18)


### Features

* add job-scoped vLLM OpenAI-compatible server example ([#61](https://github.com/rcgsheffield/stanage-llm/issues/61)) ([#71](https://github.com/rcgsheffield/stanage-llm/issues/71)) ([15bffea](https://github.com/rcgsheffield/stanage-llm/commit/15bffea6f5e403cdf80d06c897d5d0abcce4a56d))


### Bug Fixes

* **deps-dev:** bump snakefmt ([#74](https://github.com/rcgsheffield/stanage-llm/issues/74)) ([b527d2a](https://github.com/rcgsheffield/stanage-llm/commit/b527d2a53ac35f9a420e8d33489984eefa44a949))
* **deps:** bump container images ([#72](https://github.com/rcgsheffield/stanage-llm/issues/72)) ([65db6c0](https://github.com/rcgsheffield/stanage-llm/commit/65db6c07cbef7386ef94b36206136092e9659f00))

## [0.2.1](https://github.com/rcgsheffield/stanage-llm/compare/v0.2.0...v0.2.1) (2026-12-10)


### Bug Fixes

* **deps:** bump container images ([#65](https://github.com/rcgsheffield/stanage-llm/issues/65)) ([f920ff0](https://github.com/rcgsheffield/stanage-llm/commit/f920ff0621732dac2ea8acf659dfb3c31ca38018))
* **deps:** bump snakemake ([#64](https://github.com/rcgsheffield/stanage-llm/issues/64)) ([a44486a](https://github.com/rcgsheffield/stanage-llm/commit/a44486a004c0b75a18fc18a3923cd4ee0c36f4c9))

## [0.2.0](https://github.com/rcgsheffield/stanage-llm/compare/v0.1.3...v0.2.0) (2026-12-01)


### Features

* add Snakemake + vLLM batch-inference workflow ([#58](https://github.com/rcgsheffield/stanage-llm/issues/58)) ([433912f](https://github.com/rcgsheffield/stanage-llm/commit/433912f8db476d9a4aa945083d78b4a2cd3b7b20))

## [0.1.3](https://github.com/rcgsheffield/stanage-llm/compare/v0.1.2...v0.1.3) (2026-11-04)


### Bug Fixes

* request GPUs by type (--gres=gpu:a100:1) and drop non-existent H100 partitions ([#43](https://github.com/rcgsheffield/stanage-llm/issues/43)) ([#51](https://github.com/rcgsheffield/stanage-llm/issues/51)) ([7473858](https://github.com/rcgsheffield/stanage-llm/commit/7473858cd3f4216f87c89f7dda0424d7ec8d65e4))
* use documented per-GPU host RAM/CPU minimums in GPU examples ([#56](https://github.com/rcgsheffield/stanage-llm/issues/56)) ([6c1b006](https://github.com/rcgsheffield/stanage-llm/commit/6c1b00627ad765e4db2cd8dcc0dbd47545355342)), closes [#45](https://github.com/rcgsheffield/stanage-llm/issues/45)

## [0.1.2](https://github.com/rcgsheffield/stanage-llm/compare/v0.1.1...v0.1.2) (2026-11-04)


### Bug Fixes

* clone over HTTPS so new users don't need an SSH key ([#39](https://github.com/rcgsheffield/stanage-llm/issues/39)) ([875d0f7](https://github.com/rcgsheffield/stanage-llm/commit/875d0f7f4e63e673483566b507735a3dcd2aaa89)), closes [#38](https://github.com/rcgsheffield/stanage-llm/issues/38)
* run setup on a worker node, since Apptainer isn't on login nodes ([#42](https://github.com/rcgsheffield/stanage-llm/issues/42)) ([cf7ec73](https://github.com/rcgsheffield/stanage-llm/commit/cf7ec73d85d12a32bb2673ef6b98ce7c92f0879a)), closes [#41](https://github.com/rcgsheffield/stanage-llm/issues/41)
* scope stop_ollama (and the idle watchdog) to the current session's server ([#16](https://github.com/rcgsheffield/stanage-llm/issues/16)) ([abb2d02](https://github.com/rcgsheffield/stanage-llm/commit/abb2d0213e2d1f818d008edc96e174a59bd70abc))

## [0.1.1](https://github.com/rcgsheffield/stanage-llm/compare/v0.1.0...v0.1.1) (2026-07-28)


### Bug Fixes

* fastdata area was created world-readable; document who can see your data ([#35](https://github.com/rcgsheffield/stanage-llm/issues/35)) ([9c280b7](https://github.com/rcgsheffield/stanage-llm/commit/9c280b7860223f16c1f260631b6ffa2dad6b697e))
