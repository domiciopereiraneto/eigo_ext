# eigo: inference-time optimisation of prompt embeddings

`eigo` improves the images of a **frozen** text-to-image diffusion model without training it. It
takes the model's encoding of your prompt (the *prompt embeddings*) and searches for a small change
to it that makes the generated image score higher on one or several learned scores: aesthetics,
prompt alignment, human preference. The initial noise is fixed per seed, so the only thing that
changes between candidates is the conditioning. The search can use evolutionary algorithms
(CMA-ES, SNES, GA, CoSyNE, ...) or gradients (AdamW).

```
prompt ──encode──▶ E0 ──▶ E(x) = E0 + s·B·x ──▶ frozen diffusion model ──▶ image ──▶ scorers ──▶ fitness
                              ▲                                                                 │
                              └──────────── optimiser proposes x (x = 0 is the original) ◀──────┘
```

| | |
|---|---|
| Models | Stable Diffusion 1.x / 2.x, SDXL, SDXL-Turbo, Sana-Sprint |
| Optimisers | CMA-ES, sep-CMA-ES, SNES, CoSyNE, GA, zero-order search, random search, AdamW, and a best-of-N noise baseline |
| Scores | aesthetic (LAION v1/v2, Simulacra), CLIPScore, ImageReward, HPSv2, PickScore, DINOv2 drift |
| Workflows | one prompt, a dataset of prompts (Parti, DrawBench, DiffusionDB, your own file), Optuna tuning, statistical comparison of methods |
| Robustness | strict configs, checkpoint/resume of every run, bit-reproducible renders, multi-GPU sharding |

[AGENTS.md](AGENTS.md): contains descriptions to help the processing of this repository by LLM agents.

---

## 1. Install

Requirements: Linux, Python ≥ 3.10 and a CUDA GPU. The example configs were used on 48 GB GPUs
(NVIDIA RTX A6000); on smaller GPUs lower `backend.batch_size`.

```bash
git clone <this repository> eigo && cd eigo
conda create -n eigo python=3.11 -y && conda activate eigo
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
# Only for the ImageReward score (its BLIP code has stale pins, so install it without dependencies):
pip install --no-deps image-reward fairscale clip-anytorch && pip install "setuptools<81"
```

Check the install (CPU only, with a toy model, no downloads, about two minutes):

```bash
CUDA_VISIBLE_DEVICES="" pytest -q
```

Tested with Python 3.11, torch 2.8.0 (CUDA 12.8), diffusers 0.39, transformers 4.56, open_clip 4.2,
cma 4.6 and optuna 5.1.

Models are downloaded from the Hugging Face Hub on first use (the usual `HF_HOME` cache). The small
aesthetic-predictor heads go to `~/.cache/eigo`, or to `$EIGO_CACHE` if it is set.

## 2. First run

Optimise one prompt with SDXL-Turbo (one denoising step, the quickest model) and SNES, maximising
ImageReward:

```bash
eigo run -c configs/sdxl_turbo_snes.yaml -p "a red fox sitting in fresh snow"
```

It prints progress per generation and ends with a line such as
`best fitness 0.61 (baseline 0.48) -> runs/sdxl_turbo_snes/single/a_red_fox_sitting_in_fresh_snow`.
In that directory:

- `comparison.png`: the original image (baseline) next to the best one found;
- `report.md`: scores, improvement and timings; `plots/evolution.png`: fitness over generations;
- `history.csv` (one row per generation) and `evaluations.csv` (one row per candidate).

Any config value can be overridden on the command line, e.g. a shorter run:

```bash
eigo run -c configs/sdxl_turbo_snes.yaml -p "a lighthouse at dusk" --set budget.max_evaluations=64
```

## 3. Everyday use

### Commands

| command | what it does |
|---|---|
| `eigo run -c cfg.yaml -p "prompt"` | optimise one prompt |
| `eigo batch -c cfg.yaml [--dataset D] [--limit N] [--categories ...] [--shard k/n]` | optimise every prompt of a dataset |
| `eigo tune -c cfg.yaml [--n-trials N]` | Optuna study over any config values |
| `eigo report <dir>` | (re)build the report of a run or of a batch |
| `eigo compare <dir> <dir> ... --labels a b ... [--match nfe] -o out` | compare batches, paired by prompt, with statistics |
| `eigo list` | list the registered models, optimisers and scores |

The commands that read a config accept `--set dotted.key=value` (repeatable, values parsed as YAML)
and `-o/--out` to choose the output directory. **Re-running the same command resumes** where it
stopped. `python -m eigo ...` works too.

### Recipes

```bash
# A dataset: Parti Prompts, DrawBench, DiffusionDB or your own file (.txt, .csv, .tsv, .jsonl, .json)
eigo batch -c configs/sd15_sepcma.yaml --dataset parti --limit 50
eigo batch -c configs/sd15_sepcma.yaml --dataset drawbench --categories Colors Counting
eigo batch -c configs/sd15_sepcma.yaml --dataset diffusiondb --set dataset.shuffle=true --set dataset.limit=50
eigo batch -c configs/sd15_sepcma.yaml --dataset my_prompts.txt     # one prompt per line

# Several GPUs: one shard per process, then aggregate
for k in 0 1 2; do eigo batch -c cfg.yaml --shard $k/3 --set backend.device=cuda:$k & done; wait
eigo report runs/<experiment_name>

# Compare methods on the same prompts, at a common budget
eigo compare runs/sd15_snes runs/sd15_sep_cmaes runs/sd15_ga --labels SNES sep-CMA-ES GA -o runs/cmp
eigo compare runs/sd15_snes runs/sd15_adamw --labels SNES AdamW --match nfe -o runs/cmp_nfe

# Tune an optimiser with Optuna (resumable)
eigo tune -c configs/tune_snes_turbo.yaml

# Give a finished run a larger budget: it continues exactly where it stopped
eigo run -c cfg.yaml -p "..." --set budget.max_evaluations=480
```

From Python:

```python
from eigo import load_config
from eigo.experiment import Context, run_prompt
from eigo.utils import slugify

cfg = load_config("configs/sdxl_turbo_snes.yaml", ["budget.max_evaluations=160"])
ctx = Context(cfg)                         # loads the model and the scorers once
for prompt in ["a lighthouse at dusk", "a bowl of ramen"]:
    summary = run_prompt(cfg, prompt, f"runs/demo/{slugify(prompt)}", ctx=ctx)
    print(prompt, summary["baseline"]["fitness"], "->", summary["best"]["fitness"])
```

### Which example config to start from

| file | model × optimiser | use it for |
|---|---|---|
| `configs/sdxl_turbo_snes.yaml` | SDXL-Turbo × SNES | first runs, fast iterations |
| `configs/sdxl_turbo_adamw.yaml` | SDXL-Turbo × AdamW | the gradient-based baseline |
| `configs/sd15_sepcma.yaml` | SD 1.5 × sep-CMA-ES | an evolution strategy on the raw 59k-dim embeddings |
| `configs/sdxl_base_cmaes_projection.yaml` | SDXL × full CMA-ES | search in a 256-dim random subspace |
| `configs/sana_sprint_ga.yaml` | Sana-Sprint × GA | the transformer backend (Gemma-2 text encoder) |
| `configs/tune_snes_turbo.yaml` | SDXL-Turbo × SNES | an Optuna tuning study |
| `configs/experiments/<model>_<optimizer>.yaml` | 3 models × 6 optimisers | a ready-made comparable grid: within a model, every file shares scores, seeds, held-out seeds, prompts and an NFE-matched budget |
| `configs/reference.yaml` | – | **every** config key with its default, meaning and allowed values |

## 4. Writing a config

A config is a YAML file with up to nine sections. Unknown keys are an error, so a typo never
silently does nothing; omitted keys take the defaults documented in `configs/reference.yaml`.

```yaml
experiment: {name: my_test, output_dir: runs}      # results in runs/my_test/

backend:                                          # the frozen model
  name: sdxl                                      # sd | sdxl | sana_sprint
  model_id: stabilityai/sdxl-turbo
  device: cuda:0
  batch_size: 8                                   # images per denoising call

search_space:                                     # what the optimiser changes
  components: [prompt_embeds, pooled_prompt_embeds]
  tokens: all                                     # all | active (non-padding) | [indices]

optimizer:
  name: snes
  seed: 0
  params: {sigma0: 0.1, popsize: 16}

objectives:                                       # what "better" means
  items:
    - {type: imagereward, weight: 1.0}
    - {type: aesthetic, variant: laion_v2, weight: 0.5}
    - {type: dino_similarity, eval_only: true}    # logged, not optimised

evaluation:
  seeds: [42]                                     # initial noise used during the search
  test_seeds: [43, 44]                            # held-out noise, to check that the result generalises

budget: {max_evaluations: 240}                    # candidates per prompt (the baseline is not counted)

dataset: {name: drawbench, limit: 10}             # used by `eigo batch`
# tuning: {...}                                   # used by `eigo tune`
```

Worth knowing before the first real experiment:

- **Budget.** A generation only starts if all its candidates fit in `max_evaluations`, so use a
  multiple of the population size (240 / 16 = 15 generations); a warning tells you otherwise.
- **Fitness.** With several scores, each is normalised and their weighted mean is maximised. The
  default, `normalization: zscore`, first renders the unmodified prompts of the whole prompt set and
  uses each score's mean and std on them (stored in `calibration.json`); `range` uses fixed ranges and
  needs no calibration. Negative weights minimise.
- **"Best" is a searched candidate.** The original prompt does not compete, so the improvement is
  negative when the search found nothing better (`experiment.baseline_counts_as_best: true` lets the
  original compete).
- **The step size matters most.** On raw embeddings (d ≈ 10⁴–10⁵) with short budgets, the
  self-adaptation of CMA-ES, sep-CMA-ES and SNES barely moves, so `sigma0` dominates the result. Tune
  it, or reduce d with `search_space.projection_dim` (see *High dimensions* below).
- **What can change without invalidating a run.** `experiment`, `budget`, `dataset` and `tuning` can
  be changed and the run resumes. Changing `backend`, `search_space`, `optimizer`, `objectives` or
  `evaluation` defines a different run, and resuming it into the same directory is refused.

---

## 5. Reference

### How a run works

1. The backend encodes the prompt into `E0` (SD: `prompt_embeds` 77×768; SDXL: `prompt_embeds`
   77×2048 + `pooled_prompt_embeds` 1280; Sana-Sprint: Gemma-2 `prompt_embeds` 300×2304 + mask).
2. The search space maps a genotype `x ∈ R^d` to `E(x) = E0 + s · scatter(B x)`; `x = 0`
   reproduces the original image exactly.
3. With `zscore` normalisation the scorers are calibrated first, on the baseline images of the whole
   prompt set (reused on resume, on larger limits and by other shards).
4. The baseline (`x = 0`) is evaluated; then the optimiser runs ask/tell generations until the budget
   is spent. Each candidate is rendered from the same per-seed noise and scored; with several
   `evaluation.seeds` the fitness is the mean over seeds.
5. The best candidate's image, genotype and decoded embeddings are saved. With
   `evaluation.test_seeds`, baseline and best are re-rendered on those held-out seeds and scored
   (`test` in `summary.json`). `experiment.n_runs` repeats steps 4–5 with optimiser seeds `seed + r`.

### Search space (`search_space`)

| key | meaning |
|---|---|
| `components` | which tensors to search (default: all the backend exposes) |
| `tokens` | `all`, `active` (non-padding tokens; for Sana the attention mask), or an index list |
| `projection_dim` | search a random orthonormal `d`-dim subspace, scaled by `sqrt(D/d)` so that a genotype unit keeps the same per-coordinate magnitude |
| `scale_mode`, `step_scale` | `std`: one genotype unit = `step_scale` × std of the base component (comparable step sizes across models); `absolute`: raw units |
| `bound` | optional box `[-b, b]`: passed to pycma for `cmaes`, repair + penalty in `sep_cmaes`, clipped on decode for the others |

Dimensions: SD 1.5 full = 59,136; SDXL = 159,104 (+ pooled 1,280); Sana `active` ≈ 10 × 2304.
Full CMA-ES needs `d ≤ max_dim` (default 4096): use `projection_dim`, or `sep_cmaes` on raw embeddings.

### Backends (`backend`)

| name | default model | defaults |
|---|---|---|
| `sd` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | 25 steps DPM++2M, CFG 7.5, fp16 |
| `sdxl` | `stabilityai/stable-diffusion-xl-base-1.0` | 30 steps Euler, CFG 5.0, fp16 UNet / fp32 VAE |
| `sdxl` with "turbo" in the model id | `stabilityai/sdxl-turbo` | 1 step trailing Euler, no CFG, 512 px |
| `sana_sprint` | `Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers` | 2 steps sCM (1.5708 → 1.3), embedded guidance 4.5, bf16 |

The denoising loops are re-implemented (not the pipelines' `__call__`) so that noise is seeded per
image, independently of the batch composition, and the chain is differentiable, with activation
checkpointing per denoiser call and on the VAE decode. Only deterministic schedulers are allowed
(`ddim`, `euler`, `dpmpp_2m`, `pndm`, `heun`). With `x = 0` the outputs match the diffusers pipelines
up to fp16/bf16 noise. By default (`pad_batches: true`) every chunk is padded to `batch_size`, so a
genotype renders bit-identically however many candidates share its batch, and re-rendering
`best_genotype.npy` reproduces the logged image.

### Optimisers (`optimizer`)

All of them maximise, are seeded (`optimizer.seed`) and checkpoint their full state, random generator
included, so a resumed run is identical to an uninterrupted one. Unknown `params` are an error.

| name | parameters (defaults) | notes |
|---|---|---|
| `cmaes` | `sigma0=0.2, popsize=4+3ln d, max_dim=4096, cma_options={}` | pycma, full covariance |
| `sep_cmaes` | `sigma0=0.2, popsize, bound_penalty=1.0` | diagonal CMA (Ros & Hansen 2008), O(d) |
| `snes` | `sigma0=0.2, popsize, lr_mean=1.0, lr_sigma=(3+ln d)/(5√d), antithetic=false` | Schaul et al. 2011 |
| `cosyne` | `popsize=32, elite_ratio=0.25, mutation=cauchy\|gaussian, mutation_rate=0.3, mutation_scale=0.1, init_std=0.2, permute_prob=fitness\|[0,1], include_x0=false` | Gomez et al. 2008; the whole population is re-evaluated each generation |
| `cosyne_elitist` | `popsize=32, elite_ratio=0.25, tournament_size=2, crossover=one_point, mutation_rate=0.3, mutation_std=0.1, init_std=0.2, permute_prob=1.0, include_x0=false` | elite kept, never permuted or re-evaluated |
| `ga` | `popsize=32, elite=2, tournament_size=3, crossover=uniform\|one_point\|arithmetic\|blend, crossover_prob=0.9, blend_alpha=0.5, mutation_rate=0.1, mutation_std=0.1, init_std=0.2, include_x0=false` | generational, elitist |
| `zero_order` | `step_size=0.1, popsize=8, neighborhood=sphere\|gaussian, accept=always\|improve, step_decay=1.0, min_step=1e-4` | pivot/neighbourhood search (Ma et al. 2025); radius `step_size`·√d |
| `random` | `sigma=0.2, popsize=16, distribution=normal\|uniform` | i.i.d. samples around `x0` |
| `noise_best_of_n` | `popsize=16` | compute-matched baseline: prompt unchanged, fresh noise per candidate |
| `adamw` | `lr=0.05, betas=(0.9,0.999), weight_decay=0.0, eps=1e-8, grad_clip=None, init_std=0.0` | backprop through sampler and scorers; weight decay pulls towards the original prompt |

Elitist methods (GA, `cosyne_elitist`) never re-evaluate elites. `budget.max_generations` and
`budget.time_limit_s` are also available.

**AdamW and non-finite gradients.** When a gradient overflows (typically in fp16), the same point is
rendered again and its gradient recomputed with the loss scaled by 2⁻ᵏ (k = 1 … 16); the first finite
one, scaled back, makes the step. The point is counted once, and `summary.json` lists the rescued
steps in `gradient_rescues`. If no scale works, the run of that prompt stops with
`stop_reason: non_finite_gradient` and a batch goes on with the next prompt.

**High dimensions.** At d ≈ 10⁴–10⁵ with short budgets, the adaptation of σ and C in CMA-ES,
sep-CMA-ES and SNES is negligible: for sep-CMA-ES at d = 59,136 with popsize 16, c_σ ≈ 1.2·10⁻⁴ and
c₁, c_μ ≈ 10⁻⁵, so over 15 generations σ changes by at most ×1.002 and C stays at 1.000; SNES's σ
stays within ±6%. The methods then behave like fixed-step evolution strategies, and **`sigma0`
dominates the results**.

### Objectives (`objectives.items`)

| type | variant / model | output | default range |
|---|---|---|---|
| `aesthetic` | `laion_v2` (improved MLP on ViT-L/14, default), `laion_v1` (linear, ViT-L/14), `sac` (Simulacra, CLIP ViT-B/16; `params.clip`: vit_b_16 / vit_b_32 / vit_l_14) | ~1–10 rating | [1, 10] |
| `clipscore` | `openai/clip-vit-large-patch14`, `w·max(cos, 0)` with `w=100`. As in Hessel et al.: `model_id: openai/clip-vit-base-patch32`, `params: {w: 2.5}` | 0–100 | [0, 50] |
| `imagereward` | ImageReward-v1.0 (BLIP), differentiable | standardised | [-2.5, 2.5] |
| `hpsv2` | `v2.1` (default) or `v2.0`, OpenCLIP ViT-H-14 | cosine | [0, 0.5] |
| `pickscore` | `yuvalkirstain/PickScore_v1` | `logit_scale·cos` | [0, 30] |
| `dino_similarity` (alias `drift`) | DINOv2 (`facebook/dinov2-small`; `params.feature`: cls / mean) | cosine to the baseline image of the same seed (1 = no drift) | [0, 1] |

All scorers preprocess in torch (antialiased bicubic resize, centre crop, normalisation), so they are
differentiable. Each item may also set `name` (its key in the results), `weight`, `variant`,
`model_id`, `device` (a scorer can live on another GPU), `range`, `mean` / `std` and `params`.

- **Combination:** `fitness = Σ wᵢ · nᵢ(sᵢ) / Σ |wᵢ|` over the optimised items, with
  `normalization: zscore` (default; `(s − mean)/std`, calibrated unless the item gives `mean` and
  `std`; `objectives.calibration_seeds` picks the seeds), `range` (`(s − lo)/(hi − lo)`; a per-item
  `range: [lo, hi]` overrides the defaults above) or `none`. Raw scores are always logged.
- **Held-out scorers:** an item with `eval_only: true` (or `weight: 0`) is scored, logged and
  reported, but it is not part of the fitness and is never differentiated. Typical use: monitor the
  drift from the original image, `- {type: dino_similarity, eval_only: true}`.

### Datasets (`dataset`)

| `name` | source | notes |
|---|---|---|
| `parti` | `nateraw/parti-prompts` on the Hugging Face Hub | `categories` filters by Category or Challenge |
| `drawbench` | `sayakpaul/drawbench` | `categories` filters by Category |
| `diffusiondb` | `poloclub/diffusiondb` metadata | `options: {subset: 2m \| large, max_prompt_nsfw: 0.1, max_image_nsfw: null}` |
| `file` (+ `path`) | `.txt` (one prompt per line), `.csv`, `.tsv`, `.jsonl`, `.json` | prompt column: `prompt`, `Prompt`, `Prompts`, `text` or `caption`; optional `category` |

`shuffle` (with `seed`), `start` and `limit` then select a slice. `eigo batch --dataset X` sets
`name`, or `name: file` and `path` when X is an existing file.

### Outputs

```
runs/<name>/prompts/0007_a_red_fox.../       one directory per prompt (`eigo run`: runs/<name>/single/<slug>)
  config.yaml  run.json                      resolved config, static description
  baseline.png  best.png  comparison.png  images/gen_0012.png ...
  history.csv          per generation: fitness best/mean/std/min/max, best-so-far, per-objective scores, timings, optimiser stats
  evaluations.csv      per candidate: fitness and raw scores
  best_genotype.npy  final_center.npy  best_embeddings.pt (decoded best embeddings, to re-render later)
  test_baseline.png  test_best.png           with evaluation.test_seeds
  summary.json  report.md  plots/{evolution,objectives,time}.png  checkpoint.pt
runs/<name>/prompts/0007_a_red_fox...__run01/   extra runs when experiment.n_runs > 1
runs/<name>/
  calibration.json  per_prompt.csv  per_run.csv  metrics.csv  time.csv  aggregate.json  report.md
  plots/{evolution,objectives,baseline_vs_best,time}.png
```

- `summary.json`: baseline, best and improvement (also on the held-out seeds, under `test`),
  `stop_reason` (`max_evaluations`, `max_generations`, `time_limit`, `optimizer_stop` or
  `non_finite_gradient`), the normalisation statistics, the machine, and `cost`: denoiser evaluations
  per image (steps, × 2 with CFG), NFE-equivalents per evaluation (× seeds; a gradient step counts × 3
  with gradient checkpointing: forward, backward through the activations, recomputation) and the
  wall-clock time.
- `metrics.csv`: for the fitness and every score, the mean / min / max / std over prompts of the
  baseline, the best and the improvement, the percentage of prompts improved, and the same on the
  held-out seeds. `time.csv`: time per prompt and per evaluation, split into generation, scoring and
  optimiser.
- `eigo compare` uses only the prompts finished in every experiment (paired) and evaluates them at a
  **common budget**: the smallest evaluation count reached by every run (`--match nfe`: the smallest
  NFE-equivalent budget, so AdamW's backward passes are charged). It writes `comparison.csv` (means,
  bootstrap 95% CIs, cost), `statistics.csv` (per pair and metric: mean difference with bootstrap CI,
  paired Wilcoxon p-value, Holm-corrected p-value, Vargha–Delaney A12), `friedman.csv` (more than two
  methods), `report.md` and charts.

### Checkpoint and resume

- **Run:** `checkpoint.pt` is written atomically every `experiment.checkpoint_every` generations and
  at the end. Re-running resumes, provided the config fingerprint (everything except `budget`,
  `experiment`, `dataset` and `tuning`) matches, so the budget of a finished run can be extended.
- **Batch:** finished prompts (same fingerprint and budget) are skipped, interrupted ones resume. The
  calibration statistics are part of the fingerprint and are reused from `calibration.json`, so an
  extended batch keeps the same fitness scale.
- **Tuning:** the Optuna study lives in `study.db`; crashed trials are re-queued with the same
  parameters and resume their per-prompt checkpoints. `n_trials` is a total target.

### Tuning (`tuning`)

`search_space` maps dotted config paths to `{type: float|int|categorical, low, high, log, step,
choices}`, so any config value can be tuned, not only optimiser parameters. `metric`: `improvement`
(best − baseline, the default), `best_fitness`, or `auc` (mean best-so-far over the budget, which
rewards fast progress). Samplers: `tpe`, `random`, `cmaes`, `grid`; a median pruner works at prompt
granularity. The tuning prompts (`tuning.dataset` or `tuning.prompts`) must not overlap the
evaluation `dataset`; an error is raised otherwise (e.g. use the same shuffle and seed with
`tuning.dataset.limit: k` and `dataset.start: k`). Outputs: `trials.csv`, `best.json` (with fANOVA
importances), `best_config.yaml` (ready for `eigo batch`), `tuning_history.png`,
`param_importances.png`.

### Extending

Register a class and refer to it by name in the config:

```python
from eigo.registry import OPTIMIZERS
from eigo.optimizers.base import Optimizer

@OPTIMIZERS.register("my_es")
class MyES(Optimizer):
    param_names = ("sigma",)                 # the params the config may set

    def __init__(self, dim, x0=None, seed=0, sigma=0.1, **kw):
        super().__init__(dim, x0, seed, **kw)
        self.sigma = float(sigma)

    def ask(self):                           # (n, d) array of genotypes
        return self.x0 + self.sigma * self.rng.standard_normal((16, self.dim))

    def tell(self, X, fitness):              # fitness: higher is better
        self._track(X, fitness)
```

The module must be imported before the run starts: add it to the imports in
`eigo/optimizers/__init__.py`, or import it in your own script and use the Python API. Backends
subclass `eigo.backends.base.DiffusionBackend` (`load`, `encode_prompt`, `_generate_batch`,
`latent_shape`); objectives subclass `eigo.objectives.base.Objective` (`_score(images, prompt) ->
(B,)`), or `ReferenceObjective` (`features`, `compare`) to score against the baseline image of the
same seed. [AGENTS.md](AGENTS.md) describes these contracts in detail.

### Layout

```
eigo/
  cli.py, config.py, registry.py, utils.py
  backends/      base (seeded noise, checkpointing), stable_diffusion (SD, SDXL), sana_sprint
  search/        prompt_embedding (token selection, projection, scaling)
  objectives/    aesthetic, alignment (CLIPScore, PickScore, HPSv2, ImageReward), drift (DINOv2), combined
  optimizers/    cmaes (CMA-ES, sep-CMA-ES), snes, genetic (GA, CoSyNE), search (random, zero-order),
                 noise (best-of-N noise baseline), adamw
  experiment/    evaluator, runner, calibration, datasets, batch, tuning
  reporting/     report (metrics, markdown, compare), stats, plots
configs/         example configs, the comparable grid in experiments/, reference.yaml
tests/           CPU tests with a toy backend
```

## License

[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](LICENSE) (CC BY-NC-SA 4.0):
you may use, share and adapt this code for non-commercial purposes, with attribution, and share
adaptations under the same license. The models and scorers that eigo downloads keep their own licenses.
