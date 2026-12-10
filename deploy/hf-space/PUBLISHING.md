# Publishing the demo on Hugging Face Spaces

The demo is a **static Space**: the web UI with two precomputed analyses, no server.
Static Spaces are free for everyone (Docker and Gradio Spaces need a paid plan to create).
Steps you do yourself; nobody else handles your token.

Sources (read 2026-12-09): [Spaces overview](https://huggingface.co/docs/hub/spaces-overview),
[Space config](https://huggingface.co/docs/hub/spaces-config-reference),
[`hf` CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).

## What goes into the Space (~5.5 MB)

`build.py` writes a folder outside the repo:

| Path | What |
|---|---|
| `README.md` | Space card (front matter `sdk: static`, `app_file: index.html`) and the limits |
| `index.html`, `static/app.js`, `static/app.css`, `vendor/plotly.min.js` | the normal UI |
| `static/static-demo.js` | answers the page's API calls from the saved JSON; live actions explain they need the installed app |
| `api/` | the saved answers: both analyses, model cards and training curves, the explorer's starting system |
| `download/` | each example's transit times and physics-check report |

The trained models themselves are **not** uploaded: only their cards (calibration, ranges)
and training curves are, as JSON. `models/` stays out of git.

## 1. Build

From the repository checkout, on the commit you want to publish (it reads the models from your
local `models/` for the Models page):

```bash
uv run python deploy/hf-space/build.py --out ~/ttvcompanion-space
```

Only if the models or examples change, rerun the analyses first (a few minutes on 2 cores;
the results in `deploy/hf-space/demo/` are committed):

```bash
uv run python deploy/hf-space/build.py --precompute
```

## 2. Look at it locally (optional)

```bash
python -m http.server 8000 -d ~/ttvcompanion-space
```

Open http://localhost:8000: **Demo** in the left rail → open both examples.

## 3. Create the Space (web)

1. https://huggingface.co/new-space
2. Owner `victoria-lpt`, Space name **`ttv-companion-finder`**, license MIT.
3. SDK: **Static**, template **Blank**. Visibility: **Public**.
4. Create. The upload in step 5 replaces its README and index page.

## 4. Login (in your own terminal)

Skip if `hf auth whoami` already prints `victoria-lpt` with write access. Otherwise:
create a token at https://huggingface.co/settings/tokens (**Write**, or **Fine-grained**
with write access to the `ttv-companion-finder` Space only), then

```bash
hf auth login
```

(The CLI installs with `curl -LsSf https://hf.co/cli/install.sh | bash` or
`pip install -U huggingface_hub`.)

## 5. Upload

```bash
hf upload victoria-lpt/ttv-companion-finder ~/ttvcompanion-space . --repo-type space --commit-message "TTV Companion Finder demo"
```

A static Space is live within a minute or so:

https://huggingface.co/spaces/victoria-lpt/ttv-companion-finder (the full-window link is under
**⋮ → Embed this Space**).

## Updating later

Rebuild (step 1), then sync, removing files that are no longer built:

```bash
hf upload victoria-lpt/ttv-companion-finder ~/ttvcompanion-space . --repo-type space --delete "*" --commit-message "Update demo"
```

## If you later want live searches

They need a server (the earlier Docker version of this PR, commit `cff18af`, has a demo
mode with per-visitor state and time limits). On Hugging Face that means a paid plan; a
pay-as-you-go host such as Google Cloud Run can run the same image within its free tier.
