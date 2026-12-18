# AGENTS.md: structure and composition of the eigo repository

This file is written for LLM agents (and humans) that need to understand, use or modify this
repository without reading all of it first. It describes what every file is for, how data flows
through the code, the contracts between components, the invariants that must not be broken, and
how to verify a change. The user-facing guide is [README.md](README.md); the full list of config
keys with defaults is [configs/reference.yaml](configs/reference.yaml).

---

## 1. Purpose in one paragraph

`eigo` (package `eigo`, version 3.1.0, Python ≥ 3.10, PyTorch) performs **inference-time
optimisation of prompt embeddings** for **frozen** text-to-image diffusion models. For a prompt, the
model's text encoder produces embeddings `E0`. A genotype `x ∈ R^d` is decoded into modified
embeddings `E(x) = E0 + s · scatter(B x)`; the frozen model renders an image from `E(x)` with a
**fixed, seeded initial noise**; one or more learned scorers (reward models) rate the image; the
scores are normalised and combined into a scalar **fitness that is maximised** by an optimiser
(evolutionary: CMA-ES, sep-CMA-ES, SNES, GA, CoSyNE, zero-order, random; or gradient-based: AdamW,
which back-propagates through the sampler and the scorers). `x = 0` reproduces the original image
exactly. No model weight is ever trained.

## 2. Repository map

```
.
├── README.md                    user guide: install, first run, recipes, config, reference tables
├── AGENTS.md                    this file
├── pyproject.toml               package metadata, dependencies, `eigo` console script, pytest config
├── .gitignore                   ignores runs/, comparison/, caches
├── LICENSE                      CC BY-NC-SA 4.0 (non-commercial, share-alike)
├── eigo/                        the package (≈ 5,000 lines)
│   ├── __init__.py              exports Config, load_config, __version__
│   ├── __main__.py              `python -m eigo` → cli.main()
│   ├── cli.py                   argparse CLI: run | batch | tune | report | compare | list
│   ├── config.py                typed dataclass config, strict YAML parsing, overrides, fingerprint
│   ├── registry.py              name → class registries: BACKENDS, OPTIMIZERS, OBJECTIVES
│   ├── utils.py                 slugify, JSON helpers, atomic writes, image saving, cuda_sync
│   ├── backends/                frozen text-to-image models
│   │   ├── __init__.py          build_backend(cfg.backend); imports modules to register them
│   │   ├── base.py              PromptEncoding, DiffusionBackend (seeded noise, chunking, padding, checkpointing)
│   │   ├── stable_diffusion.py  "sd" (SD 1.x/2.x) and "sdxl" (SDXL, SDXL-Turbo); own UNet loops; schedulers
│   │   └── sana_sprint.py       "sana_sprint" (Sana-Sprint 0.6B, 2-step sCM, Gemma-2 encoder)
│   ├── search/
│   │   └── prompt_embedding.py  PromptEmbeddingSpace: genotype ↔ embeddings (token selection, projection, scale, bound)
│   ├── objectives/              scorers (reward models) and their combination
│   │   ├── __init__.py          imports modules to register them; exports Objective, ObjectiveSuite
│   │   ├── base.py              Objective, ReferenceObjective, differentiable CLIP preprocessing, download cache
│   │   ├── aesthetic.py         "aesthetic": laion_v2 (default), laion_v1, sac
│   │   ├── alignment.py         "clipscore", "pickscore", "hpsv2", "imagereward" (+ transformers patch for BLIP)
│   │   ├── drift.py             "dino_similarity" / "drift": DINOv2 cosine to the baseline image
│   │   └── combined.py          ObjectiveSuite: loads scorers, normalises (zscore | range | none), combines
│   ├── optimizers/              all maximise; ask/tell (or step for gradients); exact checkpointing
│   │   ├── __init__.py          build_optimizer(cfg.optimizer, dim, x0, bound); imports modules to register them
│   │   ├── base.py              Optimizer, GradientOptimizer, rank_utilities, default_popsize
│   │   ├── cmaes.py             "cmaes" (pycma, full covariance), "sep_cmaes" (own diagonal implementation)
│   │   ├── snes.py              "snes"
│   │   ├── genetic.py           "ga", "cosyne", "cosyne_elitist"
│   │   ├── search.py            "random", "zero_order"
│   │   ├── noise.py             "noise_best_of_n": prompt unchanged, fresh noise per candidate (baseline)
│   │   └── adamw.py             "adamw": GradientOptimizer, loss-scaled backward for the gradient rescue
│   ├── experiment/              orchestration
│   │   ├── __init__.py          exports Context, PromptRun, run_prompt, run_batch, load_prompts, run_tuning
│   │   ├── evaluator.py         Evaluator: genotypes → embeddings → images → scores (batched or differentiable)
│   │   ├── runner.py            Context (models loaded once), PromptRun (one prompt: loop, checkpoint, resume, summary), cost model
│   │   ├── calibration.py       z-score statistics from baseline images of the prompt set (calibration.json, file lock)
│   │   ├── datasets.py          load_prompts: parti, drawbench (HF), diffusiondb (parquet), file
│   │   ├── batch.py             run_batch: one PromptRun per prompt, skip finished, sharding, n_runs
│   │   └── tuning.py            Optuna study over dotted config paths (study.db, heartbeat, best_config.yaml)
│   └── reporting/
│       ├── __init__.py          exports report_run, report_batch, compare_batches
│       ├── report.py            run/batch tables and markdown, best-so-far curves, compare at a common budget
│       ├── stats.py             bootstrap CI, Wilcoxon, Holm, Friedman, Vargha–Delaney A12
│       └── plots.py             matplotlib PNG charts
├── configs/
│   ├── reference.yaml           every key, default, meaning and allowed values (itself a valid config)
│   ├── sdxl_turbo_snes.yaml     example: SDXL-Turbo × SNES (quickest to run)
│   ├── sdxl_turbo_adamw.yaml    example: gradient-based baseline
│   ├── sd15_sepcma.yaml         example: SD 1.5 × sep-CMA-ES on raw embeddings
│   ├── sdxl_base_cmaes_projection.yaml  example: SDXL × full CMA-ES in a 256-d random subspace
│   ├── sana_sprint_ga.yaml      example: Sana-Sprint × GA
│   ├── tune_snes_turbo.yaml     example: Optuna tuning study
│   └── experiments/             18 files <model>_<optimizer>.yaml, models {sd15, sdxl_turbo, sana_sprint} ×
│                                optimisers {adamw, zero_order, cosyne, ga, sep_cmaes, snes}; within a model
│                                they share objectives, seeds, test seeds, dataset and an NFE-matched budget
└── tests/                       CPU-only pytest suite with a toy backend and toy objectives
    ├── conftest.py              registers backend "toy" and objectives "toy_target", "toy_bright", ...
    ├── test_configs.py          every shipped config loads; the experiments/ grid is complete and consistent
    ├── test_optimizers.py       optimiser behaviour, exact checkpoint/resume, bounds, registry, step-size adaptation
    ├── test_pipeline.py         config parsing, search space, end-to-end run/batch/compare/tuning on the toy
    │                            backend, resume and budget extension, DiffusionDB loader (mocked)
    ├── test_evaluation.py       held-out scorers and seeds, noise baseline, budgets, n_runs, stats, calibration, tuning separation
    └── test_nonfinite_gradient.py  AdamW gradient rescue and the non_finite_gradient stop
```

Generated at run time (ignored by git): `runs/` (results), `comparison/` (default `eigo compare`
output), `~/.cache/eigo` or `$EIGO_CACHE` (aesthetic heads), the Hugging Face cache (models, datasets).

## 3. Data flow of one prompt

```
cli.cmd_run / cmd_batch / run_tuning
  └─ load_config(yaml, overrides)                                  config.py → Config
  └─ Context(cfg)                                                  runner.py
       ├─ build_backend(cfg.backend)      → DiffusionBackend       loads the diffusers pipeline, freezes it
       └─ ObjectiveSuite(cfg.objectives)  → scorers                 loads every reward model once
  └─ calibrate(cfg, ctx, prompts, calibration.json)                calibration.py (zscore only; per batch)
  └─ PromptRun(cfg, prompt, out_dir, ctx).run()                    runner.py
       ├─ enc   = backend.encode_prompt(prompt)                    PromptEncoding (E0 + masks + fixed tensors)
       ├─ space = PromptEmbeddingSpace(enc, cfg.search_space)      dim d, zeros(), decode(X)
       ├─ ev    = Evaluator(backend, suite, space, enc, seeds)
       ├─ opt   = build_optimizer(cfg.optimizer, d, x0=zeros, bound)
       ├─ resume from checkpoint.pt if present (fingerprint must match) else evaluate baseline x = 0
       ├─ loop until a stop reason:
       │    evolutionary:   X = opt.ask(); batch = ev.evaluate(X, opt.candidate_seeds(S)); opt.tell(X, batch.fitness)
       │    gradient-based: x = opt.current(); f, batch = ev.evaluate_differentiable(x); opt.step(f)
       │                    (FloatingPointError → _rescue_gradient with loss scale 2^-k, k = 1..16)
       │    record history.csv / evaluations.csv rows, save images, checkpoint every N generations
       └─ _finish: test seeds re-render, files, summary.json, report_run()
  └─ report_batch(batch_dir)                                       reporting/report.py (batches only)
```

Evaluator internals (`evaluate`): genotypes are decoded in chunks of `batch_size // S` candidates,
each expanded to its `S` seeds (candidate-major), rendered by `backend.generate`, the baseline
reference images for reference scorers are ensured, `suite.evaluate(images, prompt, seeds)` returns
`(fitness (B,), raw {name: (B,)})`, and fitness/raw are averaged over seeds per candidate.
Non-finite fitness becomes `-inf` with a warning.

## 4. Configuration system (`eigo/config.py`)

- `Config` is a dataclass with nine sections: `experiment`, `backend`, `search_space`, `optimizer`,
  `objectives`, `budget`, `evaluation`, `dataset`, `tuning` (classes `ExperimentConfig`,
  `BackendConfig`, `SearchSpaceConfig`, `OptimizerConfig`, `ObjectivesConfig` with a list of
  `ObjectiveSpec`, `BudgetConfig`, `EvaluationConfig`, `DatasetConfig`, `TuningConfig`).
- `load_config(path, overrides)` → YAML → `apply_overrides` (`"a.b.c=value"`, value parsed as YAML)
  → `config_from_dict` → `_build` recursively. **Unknown keys raise `KeyError`**; types are
  coerced/checked from the type hints (`_coerce`).
- `optimizer.params` and `backend.extra` are free dicts; the optimiser validates its params against
  its `param_names` (unknown → `KeyError`).
- `Config.fingerprint()` = SHA-1 (12 hex) of the config **without** `budget`, `experiment`, `tuning`,
  `dataset`. It identifies *what* a run computes. Checkpoints, finished-prompt detection and
  calibration consistency depend on it. `_drop_new_defaults` removes fields added after v2.0 while at
  their defaults so old fingerprints stay stable.
- `configs/reference.yaml` documents every key. If you add a config field, add it there too (and
  remember that `test_configs.py` loads every shipped config).

## 5. Component contracts

### 5.1 Registries (`eigo/registry.py`)

`Registry.register(*names)` is a class decorator; names are case-insensitive aliases; registering a
name twice raises. `BACKENDS.get(name)`, `OPTIMIZERS.get(name)`, `OBJECTIVES.get(name)` resolve config
strings. A component is only available if its module has been imported: each subpackage's
`__init__.py` imports its modules for that reason. `eigo list` prints the registered names.

### 5.2 Backend (`eigo/backends/base.py`)

```python
@dataclass
class PromptEncoding:
    prompt: str
    components: Dict[str, Tensor]            # searchable tensors, leading batch dim 1
    token_masks: Dict[str, Optional[Tensor]] # bool over token axis (non-padding); None for pooled tensors
    fixed: Dict[str, Tensor]                 # never searched (negative embeds, attention masks, ...)

class DiffusionBackend(ABC):
    name, default_model_id, default_dtype, default_steps, default_guidance, default_size
    def load(self) -> None                   # set self.pipe (diffusers pipeline) and anything else
    def encode_prompt(self, prompt) -> PromptEncoding
    def _generate_batch(self, components, enc, seeds, grad) -> Tensor   # (B,3,H,W) float in [0,1] on self.device
    @property
    def latent_shape(self) -> tuple
    # provided:
    def generate(components, enc, seeds, grad=False)   # chunks by batch_size, pads chunks (pad_batches), no_grad unless grad
    def initial_noise(seeds, shape=None, tag="init")   # CPU torch.Generator seeded per image, cached on device
    def maybe_checkpoint(fn, *args, grad)              # activation checkpointing when grad and gradient_checkpointing
```

Rules every backend follows: weights frozen (`requires_grad_(False)`, `eval()`, done in `__init__`
for every `pipe` component); noise per image from its own seed, never from batch position; only
deterministic schedulers; the denoising loop is written by hand (not `pipe.__call__`) so it is
differentiable when `grad=True`. Registered: `sd` (aliases `sd1`, `sd2`, `stable_diffusion`),
`sdxl` (alias `sdxl_turbo`; "turbo" in the model id switches defaults to 1 step, no CFG, 512 px),
`sana_sprint` (alias `sana`).

### 5.3 Search space (`eigo/search/prompt_embedding.py`)

`PromptEmbeddingSpace(enc, cfg.search_space, device)` builds one slot per selected component, with
the selected token positions (`all`, `active` from `token_masks`, or indices), a per-component scale
(`std` of the base values × `step_scale`, or 1 for `absolute`), and an optional random orthonormal
projection (`projection_dim`, seed `projection_seed`, scaled by `sqrt(D/d)`). API: `dim`, `zeros()`,
`decode(X (n,d) numpy or torch) -> Dict[str, Tensor (n, ...)]`, `describe()`, attribute
`clip_bound` (set by the runner to `not opt.handles_bounds`). `decode(zeros)` must equal `E0`.

### 5.4 Objective (`eigo/objectives/base.py`, `combined.py`)

```python
class Objective(ABC):
    type: str; default_range: (lo, hi); differentiable = True; uses_reference = False
    def __init__(self, spec: ObjectiveSpec, device: str, dtype="float16")
    def _score(self, images (B,3,H,W) in [0,1], prompt) -> Tensor (B,)      # implement this
    # provided: score(images, prompt, seeds) (grad only if images.requires_grad), cached_text, freeze, describe

class ReferenceObjective(Objective):          # compares with the baseline image of the same seed
    def features(self, images) -> (B, D)
    def compare(self, feats, ref) -> (B,)
```

Preprocessing must stay in torch (see `clip_preprocess`) so scorers remain differentiable for AdamW.
`ObjectiveSuite` loads all items once (`model_signature` identifies the loaded models), then per run
`configure(cfg.objectives)` sets weights, normalisation and statistics. `score` → raw dict;
`combine` → `Σ wᵢ nᵢ(sᵢ) / Σ|wᵢ|` over optimised items; `evaluate` → `(fitness, raw)`. Items with
`eval_only: true` or `weight: 0` are scored without autograd and excluded from the fitness. Result
keys come from `objective_key(spec)`: `spec.name`, else `type` or `type_variant`.

### 5.5 Optimiser (`eigo/optimizers/base.py`)

```python
class Optimizer:
    gradient_based = False; param_names: tuple = (); handles_bounds = False
    def __init__(self, dim, x0=None, seed=0, bound=None, **params)   # validates params ⊆ param_names; self.rng = default_rng(seed)
    def ask(self) -> np.ndarray (n, d)
    def tell(self, X, fitness (n,))          # higher is better; call self._track(X, fitness) to update best and generation
    center (property), stop(), generation_sizes() -> (first, later), candidate_seeds(n_seeds) -> (n, S) | None, info() -> dict
    state_dict() / load_state_dict()         # default: deepcopy of __dict__ (keep state in plain picklable attributes)

class GradientOptimizer(Optimizer):          # gradient_based = True; generation_sizes = (1, 1)
    # AdamW adds: to(device), current() -> (1, d) tensor requiring grad, step(fitness_tensor, loss_scale=1.0)
    # step raises FloatingPointError on a non-finite gradient and leaves the state unchanged
```

`build_optimizer(cfg, dim, x0, bound)` calls `OPTIMIZERS.get(name)(dim=, x0=, seed=, bound=, **params)`.
The runner undoes an `ask` that would exceed the budget by restoring `state_dict()` taken before it,
so resume is exact; `ask` must therefore not have side effects outside `self.__dict__`.

## 6. Invariants (do not break these)

1. **`x = 0` reproduces the original image**, and the baseline is evaluated from it.
2. **Determinism and bit-reproducibility.** Noise per image from its own seed; chunks padded to
   `batch_size` when `pad_batches: true`; the optimiser's RNG lives in its state. Re-rendering
   `best_genotype.npy` must give the logged image.
3. **Resume equals an uninterrupted run.** Everything needed is in `checkpoint.pt` (written
   atomically by `utils.atomic_torch_save`): optimiser state, generation, evaluations, elapsed time,
   history, evaluation rows, best, baseline, timing, fingerprint, prompt.
4. **Fingerprint stability.** Adding a config field changes every fingerprint unless its default is
   dropped from the hash in `_drop_new_defaults`; otherwise existing runs can no longer resume.
5. **Budget semantics.** The baseline is not counted; a generation starts only if it fits entirely
   in `max_evaluations`; a gradient step is one evaluation (its cost is accounted separately as 3
   NFE-equivalents with gradient checkpointing, `runner.gradient_factor`).
6. **Maximisation everywhere.** Optimisers maximise; negative objective weights express minimisation.
7. **"Best" is a searched candidate** unless `experiment.baseline_counts_as_best: true`; all runs of
   a batch must agree on this (`check_consistent_baseline_rule`).
8. **Tuning prompts are disjoint from evaluation prompts** (`tuning.check_disjoint_from_evaluation`).
9. **Frozen weights.** Nothing in the package trains a model.

## 7. Outputs (contract used by the reporting code)

Run directory (`PromptRun`, see the docstring of `eigo/experiment/runner.py`): `config.yaml`,
`run.json`, `baseline.png`, `best.png` (+ `*_seeds.png` with several seeds), `comparison.png`,
`images/`, optional `population/gen_XXXX/`, `history.csv` (row 0 = baseline, one row per generation,
optimiser stats prefixed `opt_`), `evaluations.csv`, `best_genotype.npy`, `final_center.npy`,
`best_embeddings.pt`, `checkpoint.pt`, `summary.json`, `report.md`, `plots/`, and with test seeds
`test_baseline.png`, `test_best.png`.

`summary.json` top-level keys include: `prompt`, `meta`, `status`, `stop_reason`
(`max_evaluations | max_generations | time_limit | optimizer_stop | non_finite_gradient`),
`fingerprint`, `budget`, `evaluations`, `generations`, `baseline`, `best`, `improvement` (each with
`fitness` and `scores`), `test`, `eval_only`, `normalization`, `cost`, `time`, `machine`,
`gradient_rescues`.

Batch directory (`run_batch` + `report_batch`): `config.yaml`, `prompts.json`, `calibration.json`,
`prompts/<id:04d>_<slug>/` (+ `__runXX` for `n_runs > 1`), `per_prompt.csv`, `per_run.csv`,
`metrics.csv`, `time.csv`, `aggregate.json`, `report.md`, `plots/`. A prompt counts as finished when
its `summary.json` has the same fingerprint and budget.

Comparison directory (`compare_batches`): `comparison.csv`, `statistics.csv`, `friedman.csv`,
`report.md`, charts. Only prompts finished in every batch are used, at the smallest common budget
(evaluations, or NFE-equivalents with `--match nfe`).

Tuning directory (`run_tuning`, default `runs/<name>/tuning/<study_name>/`): `study.db`, trial
directories keyed by a parameter hash, `trials.csv`, `best.json`, `best_config.yaml`, PNG charts.

## 8. How to work on this repository

### Environment and tests

```bash
pip install -e ".[dev]"                      # Python ≥ 3.10; see README for torch and ImageReward
CUDA_VISIBLE_DEVICES="" pytest -q            # CPU only, toy backend, no downloads, ~2 minutes
```

If another copy of `eigo` is installed in editable mode in the same environment, run the tests with
`PYTHONPATH=$PWD` so that this checkout's code is the one imported. Tests never need a GPU or model
downloads; the marker `gpu` is reserved for tests that do (none are shipped). Run the whole suite
before and after any change; it must stay green.

### Common tasks and where to make them

| task | files to touch | also update |
|---|---|---|
| add an optimiser | new module in `eigo/optimizers/`, decorate with `@OPTIMIZERS.register(...)`, import it in `eigo/optimizers/__init__.py` | README optimiser table, `configs/reference.yaml`, a test in `tests/test_optimizers.py` (determinism + checkpoint equivalence) |
| add a scorer | subclass `Objective`/`ReferenceObjective` in `eigo/objectives/`, register, import in `objectives/__init__.py` | `default_range`, README objectives table, `reference.yaml` |
| add a backend | subclass `DiffusionBackend` in `eigo/backends/`, register, import in `backends/__init__.py` | keep the loop differentiable and the noise seeded per image; README backend table |
| add a dataset | `eigo/experiment/datasets.py` (`load_prompts`) | `DatasetConfig` comment, README datasets table, `cli.cmd_list` |
| add a config field | the dataclass in `eigo/config.py` | `_drop_new_defaults` (fingerprint stability), `configs/reference.yaml` |
| add a report metric | `eigo/reporting/report.py` | README outputs section |
| change the run loop | `eigo/experiment/runner.py` | resume equivalence tests in `tests/test_pipeline.py` |

### Testing a new component without a GPU

`tests/conftest.py` shows the pattern: register a tiny backend whose `_generate_batch` maps
embeddings linearly to an 8×8 image plus seeded noise, and a cheap objective; then run `run_prompt`
or `run_batch` on CPU with `backend.name: toy`, `backend.device: cpu`. Use `tmp_path` for outputs.

### Pitfalls

- Models and datasets are downloaded from the Hugging Face Hub on first use; tests must not do that.
- ImageReward must be installed with `--no-deps`; `alignment._patch_transformers_for_blip` restores
  helpers newer `transformers` moved. `transformers` is pinned `<4.57` in `pyproject.toml`.
- Full CMA-ES refuses `d > max_dim` (default 4096): use `sep_cmaes` or `projection_dim` on raw
  embeddings (SD 1.5: 59,136; SDXL: 159,104 + 1,280).
- At such dimensions step-size adaptation is negligible over short budgets, so `sigma0` (or `lr`)
  dominates results; compare methods only after tuning it.
- `zscore` normalisation renders the baseline of every prompt in the set before the search; for a
  quick single-prompt try, `objectives.normalization: range` avoids that.
- Changing anything in `backend`, `search_space`, `optimizer`, `objectives` or `evaluation` makes a
  new fingerprint: resuming into the same directory is refused. Use a new `experiment.name`.

## 9. Glossary

| term | meaning |
|---|---|
| genotype `x` | the optimised vector in `R^d`; `x = 0` is the original prompt |
| component | one embedding tensor exposed by a backend (`prompt_embeds`, `pooled_prompt_embeds`) |
| baseline | the image/scores of `x = 0` (the unmodified prompt) |
| evaluation | rendering and scoring one candidate (on all `evaluation.seeds`) |
| generation | one ask/tell round (one step for AdamW) |
| NFE | number of function (denoiser) evaluations; NFE-equivalents also charge backward passes |
| held-out scorer | objective with `eval_only: true`: logged, not optimised |
| test seeds | `evaluation.test_seeds`: noise not used in the search, to check generalisation |
| fingerprint | hash of the config parts that define what a run computes |
| calibration | per-objective mean/std on baseline images, used by `zscore` normalisation |
