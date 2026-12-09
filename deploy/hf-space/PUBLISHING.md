# Publishing the demo on Hugging Face Spaces

Steps you do yourself; nothing here needs anyone else to hold your token.
Sources: [Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker),
[Space config](https://huggingface.co/docs/hub/spaces-config-reference),
[`hf` CLI](https://huggingface.co/docs/huggingface_hub/guides/cli),
[Spaces overview](https://huggingface.co/docs/hub/spaces-overview) (read 2026-12-09).

> **Plan check first.** The Spaces overview currently says Docker Spaces "require a paid
> plan to create" (PRO for personal accounts); running on CPU Basic is free once created.
> Check this on the "Create a new Space" page before anything else. If Docker isn't
> offered on your plan, stop here: the alternatives are PRO, or a different host.

## What goes into the Space

`stage.py` assembles a folder (outside the repo) with exactly what the Space needs, about 4 MB:

| Path | From |
|---|---|
| `Dockerfile`, `README.md` (Space card, front matter: `sdk: docker`, `app_port: 7860`) | `deploy/hf-space/` |
| `configs/`, `examples/data/` (3 configs, the example tables and reports) | the repo |
| `models/` (`kepler88/tsnpe`, `benchmarks`, `catalog_10_30`: `posterior.pt` + run record, ~3 MB) | your local `models/` |
| `demo/examples/` (precomputed Kepler-88 and Kepler-396 analyses) | `deploy/hf-space/demo/` |
| `data/raw/cache/` (archive answers for those two stars, so they load offline) | `deploy/hf-space/demo/cache/` |
| `wheels/` (only with `--wheel`: umbra built from your checkout) | `uv build` |

**Models live in the Space repo**, not in a separate model repo: they are small (3 MB), the
demo is their only user, and one repo means one upload and one version history. `hf upload`
stores the binaries with Xet automatically. A separate model repo only pays off if the
models grow large or other code should download them. `models/` stays gitignored on GitHub;
`stage.py` refuses to write inside the repository.

## 1. Stage the folder

From the umbra checkout, on the commit you want to publish:

```bash
uv run python deploy/hf-space/stage.py --out ~/umbra-space --wheel
```

`--wheel` installs exactly this checkout in the image. After umbra 0.2.0 is on PyPI you
can drop `--wheel`; the Dockerfile then installs `umbra-ttv==0.2.0` (build arg
`UMBRA_VERSION`).

## 2. Test it locally (optional, ~5 min)

```bash
docker build -t umbra-space ~/umbra-space
```

```bash
docker run --rm -p 7860:7860 umbra-space
```

Open http://localhost:7860, click **Demo → Examples & limits**, open both examples.

## 3. Create the Space (web)

1. https://huggingface.co/new-space
2. Owner: `victoria-lpt`. Space name: **`umbra`**. License: MIT.
3. SDK: **Docker**, template **Blank**. Hardware: **CPU Basic (free)**. Visibility: **Public**.
4. Create. It starts empty; the upload in step 5 replaces its README.

## 4. Token and login (in your own terminal)

Skip this step if `hf auth whoami` already prints `victoria-lpt` (the token needs write access).

1. https://huggingface.co/settings/tokens → **Create new token**. Either a **Write** token,
   or (tighter) **Fine-grained** with write access to the `umbra` Space only.
2. Install the CLI (any one):

   ```bash
   curl -LsSf https://hf.co/cli/install.sh | bash
   ```

   or `pip install -U huggingface_hub`, or run it with `uvx hf ...`.
3. Log in and paste the token when asked (it is stored in `~/.cache/huggingface/`):

   ```bash
   hf auth login
   ```

   `hf auth whoami` should print your username.

## 5. Upload


```bash
hf upload victoria-lpt/umbra ~/umbra-space . --repo-type space --commit-message "umbra demo"
```

The Space builds by itself (first build ~5–10 min: PyTorch CPU and a small C build).
Watch **Logs → Build** on the Space page. When it says *Running*:

- page: https://huggingface.co/spaces/victoria-lpt/umbra
- direct (full window): https://victoria-lpt-umbra.hf.space

Check: both examples open instantly; one upload (e.g. `examples/data/kepler51b.ecsv`
from the GitHub repo) loads.

## Updating later

Re-run step 1 (and `precompute.py` if the models changed, see its docstring), then:

```bash
hf upload victoria-lpt/umbra ~/umbra-space . --repo-type space --delete "*" --commit-message "Update demo"
```

`--delete "*"` removes files from the Space that are no longer in the staged folder.

When done uploading, you can `hf auth logout`, or delete the token on the tokens page.

## Behaviour and knobs

- Free CPU Basic: 2 vCPU, 16 GB RAM, disk not persistent; the Space sleeps when unused and
  wakes on the next visit (cold start ~1 min). Nothing needs to persist: visitors' analyses
  live in memory per browser tab.
- Demo limits are environment variables, settable under **Settings → Variables** without
  a rebuild: `UMBRA_DEMO_CHECK_SECONDS` (600), `UMBRA_DEMO_WORKERS` (2),
  `UMBRA_DEMO_MAX_SAMPLES` (5000), `UMBRA_DEMO_MAX_TRANSITS` (300),
  `UMBRA_DEMO_MAX_DRAWS` (100), `UMBRA_DEMO_MAX_SESSIONS` (64). See `src/umbra/ui/demo.py`.
- Measured locally in this image with `--cpus 2`: ready 4 s after start, 1.6 GB image,
  ~110 MB idle; an example opens in under 1 s; a fresh search with the physics check
  (Kepler-51 b, 5000 samples) took 98 s at 2 CPUs and peaked at ~560 MB.
- One search at a time for all visitors; others get a "busy" message and can open the
  precomputed examples meanwhile.
