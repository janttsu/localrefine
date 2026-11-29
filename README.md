# LocalRefine

## Purpose

**The idea is to find the best local model for a task on its own, by having the models judge each other's work.**

- Improve code and prompts with language models that run on your own machine through [Ollama](https://ollama.com/).
- Let a light model draft and a heavy model review. Several reviewers score the same result, and the one that agrees with the stronger panel is trusted next time.
- Analyze a project, score every suggestion, and show the best ones first.
- Score the models, including which reviewer is reliable.
- Keep working for a long time while you are away.
- Do not write, commit, or push until you accept. A code commit stays local. A handover push is fast-forward only.

Light models draft changes. Heavier models score them. Only a change that clears the score threshold is shown. An accepted diff can become its own commit on a `localrefine/…` branch. The tool does not push that branch.

Code is sent only to the configured Ollama address. The default is this machine. There is no telemetry.

The repository is in English. Screenshots use a fictional dataset: `example-app`, `demo-service`, `demo:7b`, and `demo:14b`. Refresh them when the interface changes.

## Screenshots

Projects. Pick a folder or type a path.

![Project list](docs/images/projects.png)

Models. Sort, filter, and read why a model was ranked. Quality, balance, and speed change `run.speed_bias`.

![Model browser](docs/images/models.png)

One run at a time. Before a call, choose which files are sent and see the token count.

![File budget](docs/images/files.png)

A proposal shows the diff before it is applied.

![Proposal](docs/images/proposals.png)

The queue keeps every suggestion until you accept it. The best score is first.

![Queue](docs/images/queue.png)

Prompt refiner. The original and the rewrite sit side by side, with a diff above them.

![Prompt refiner](docs/images/refine.png)

A local library of generic prompts and routines. Favorites stay on this machine.

![Prompt library](docs/images/library.png)

Handover. The repository path is not shown. Archive commits two files and fast-forwards.

![Handover](docs/images/handover.png)

Results. Quality per minute, refine history, and the latest benchmark.

![Results](docs/images/results.png)

Doctor. Exit code 0 is clear, 1 is a warning, 2 is a failure.

![Doctor](docs/images/doctor.png)

## Requirements

- Python 3.11 or newer
- Ollama running
- At least two chat models, so cross-evaluation is real. With one model the tool reviews itself and subtracts 0.15
- `git`, if you want a commit branch. Diffs can still be written without git

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
localrefine doctor
```

Pull the tags named in your config. The defaults are public example tags:

```bash
ollama pull qwen2.5-coder:7b
ollama pull qwen2.5-coder:14b
```

`models.light` drafts. `models.heavy` reviews. A name containing `embed` is skipped. The default address is `http://127.0.0.1:11434`. `OLLAMA_HOST` overrides the file.

## Configuration

```bash
localrefine init
```

That writes `~/.config/localrefine/config.toml`. The same text is in `config.example.toml`. A project file `./localrefine.toml` overrides the home file. Load order:

1. Built-in defaults
2. `~/.config/localrefine/config.toml`
3. `./localrefine.toml`
4. `$LOCALREFINE_CONFIG`
5. `$OLLAMA_HOST`, including a value from `.env`

`num_ctx` is the context window in tokens. The default is 8192. The repo map uses about a quarter of that budget and file bodies about half. A value of 0 is treated as 8192.

`run.speed_bias` is 0 for quality only and 1 for speed only. The default 0.35 keeps quality ahead of speed.

## One interface

`localrefine` with no arguments opens the TUI. The mouse works on the bar, buttons, tables, and scrolling. The bar is always the same: Projects, Task, Refine, Models, Library, Handover, Results, and Doctor.

| Screen | What it does |
| --- | --- |
| Projects | Open a known folder. The default names are `example-app`, `demo-service`, and `test-project`. |
| Task | Explore is read-only. Suggest drafts patches. The file screen shows tokens before the call and warns when the selection is larger than the half of the window used for file text. |
| Refine | A light model rewrites a prompt. A heavy model scores clarity, precision, structure, and focus. |
| Models | Installed tags with size, score, speed, use counts, task types, and last use. A larger tag can be offered. The download stays optional. |
| Library | Save, search, favorite, and reuse a generic prompt or routine. |
| Handover | Write `handover.md` and `continue.md`, then commit and fast-forward. |
| Results | Rankings, refine history, and the latest benchmark. |
| Queue | Suggestions waiting for a decision. The best score is first. |
| Doctor | Python, Ollama, models, the database, git, notifications, memory, and placement. |

Only one model run is active at a time.

### Code flow

1. Explore reads a map of files and symbols and asks one light model for a note. It does not edit files.
2. Suggest lets light models draft unified diffs. Heavy models score them. A row shows the score and the reason. The default threshold is 0.65. A timeout on one model does not stop the others. The log names that model before the next one starts, and the proposal screen keeps every note. If Ollama itself stops responding, the remaining models are skipped and proposals already received are kept.
3. Apply shows the diff, writes it, runs the project tests, and commits a success on `localrefine/…`. A failed test is sent back to the model at most `max_test_attempts` times. If the tests still fail, the tree is restored and nothing is committed.
4. Undo runs `git revert` on that commit. The tool does not push it.
5. History, separate from git, can restore the file text from before the LocalRefine edit.

The score is a weighted mean of four marks from 0 to 10:

`0.35 * correctness + 0.25 * safety + 0.25 * usefulness + 0.15 * clarity`

The result is divided by 10. If safety is 3 or lower, the score is capped at 0.40. A self-review subtracts 0.15.

Automatic model choice always keeps the best model, uses at least two models when they exist, and sometimes spends one slot on a rarely seen model (`explore_rate`, default 0.35). The model row says why it was chosen. A favorite for refine, review, or code is the default until you pick another model. A model chosen by hand only has to be installed. It does not have to be named in the config.

### Queue

Suggestions from a code run, a refined prompt, a model update, and a handover wait in a local queue. The highest score is first. The score is `0.40 * quality + 0.25 * safety + 0.25 * impact + 0.10 * (1 - risk)`, each from 0 to 1.

Accept, reject, or edit a row in the TUI. A code suggestion is written and committed only after Accept, and that commit is not pushed. A handover is committed and fast-forwarded only after Accept, never with a force-push. A prompt is saved in the local library. A model row only changes the local code default and does not download anything.

`localrefine collect --project examples/example-app --task "Find one small bug"` can repeat while you are away (`--passes 0` until you stop it). It never writes the project. `localrefine queue` prints the open list.

### Context size

Tags such as `demo:14b-32k` and `demo:14b-128k` are the same model with different context windows. `localrefine contexts --models demo:14b-32k demo:14b-128k --reviewer demo:32b` runs one fictional task at each window and keeps the result. A finished row is skipped on the next run, so a long comparison can be stopped and continued. The Results screen lists every window, marks the chosen row as use, and names it: the largest context whose score stays within 0.05 of the best, unless a smaller window is much faster at the same score.

### Advisors

A heavy model reviews what a light model drafted. When several heavy models score the same fictional result, LocalRefine records how often each one agrees with the panel and how close it is to the known band, for code, prompts, and general notes. Evaluation speed is kept from the existing call log and only breaks ties. A fast reviewer with weak agreement is not chosen over a slower, steadier one. The model screen lists that ranking. **Favorite for review** or **Use as reviewer** overrides it. `localrefine advisors` runs the fictional comparison and does not read a project.

### Model updates

Browsing or choosing a model looks for a larger size of that same model among the installed tags and on the model library. The next size is offered in the TUI, for example `Newer version available: demo:14b → demo:32b`. Update downloads that tag and refreshes its version, size, and score. Dismiss hides that pair. No download runs unless you choose Update. A light model still drafts and a heavy model still reviews.

### Prompt refiner and library

Refining a prompt does not read a project. If one model times out, the next configured model is tried. A reviewer failure keeps the draft and leaves the score empty. If Ollama itself stops responding, no further model is called. Accept, reject and retry, edit, copy, or send the result to a local model. An external send leaves the machine only when `[refine] external_base_url` and `external_model` are set, `LOCALREFINE_EXTERNAL_API_KEY` is present, and the TUI has asked first. The prompt body is not stored in the statistics. Saving a template is a separate button.

The library rejects text that looks like a key, token, or password. Each refined prompt is kept locally as v1, v2, v3. One click restores an older version. The prompt text is not written into the score statistics.

### Handover

Set `handover.repo` or `LOCALREFINE_HANDOVER_REPO` to a git clone. Empty means the feature writes nowhere. Archive writes only:

- `projects/<slug>/handover.md`
- `projects/<slug>/continue.md`

The slug is lowercase letters, digits, and hyphens. `continue.md` is enough on its own to start a new session. The commit message is `<slug>: handover <YYYY-MM-DD>`. The tool runs `git pull --ff-only` and `git push`. It never force-pushes. Other dirty files block the commit. Secrets are replaced with the name of a store, for example Bitwarden. Doctor says whether a repository is configured and does not print the path.

Before a commit, the TUI shows `handover.md` and `continue.md`. Accept writes them. Change returns to the form. Copy buttons offer a short prompt or a full prompt for an external tool, for archiving or for continuing.

### Memory

The strip under the bar shows the loaded model, whether it sits in VRAM, RAM, or swap, and short memory meters. A warning appears when the model has more than 0.25 GiB in swap, free RAM is under 1.5 GiB, swap is over half full, or weights are read from disk faster than 50 MiB/s. Status is read only from a local Ollama address.

`localrefine pin` prints a plan. `localrefine pin --yes`, or **Protect models** on the Doctor screen, reloads when needed and closes swap for the model process so other processes are swapped first. The RAM-resident part is locked only when it fits and the memlock limit allows it. `num_gpu` is not forced. `[memory] mlock = false` turns locking off.

### Notifications

ntfy and Pushover are off until configured. A message is the phase, the model, and the step. It does not include code, prompt text, or paths. Routine lines wait `min_interval` seconds (default 8). Done, a dropped connection, and cancel are sent immediately.

```bash
export LOCALREFINE_NTFY_TOPIC="topic-name"
export LOCALREFINE_NTFY_TOKEN="..."          # only if the topic is protected
export LOCALREFINE_PUSHOVER=1
export LOCALREFINE_PUSHOVER_USER="..."
export LOCALREFINE_PUSHOVER_TOKEN="..."
```

## Command line

```bash
localrefine
localrefine doctor
localrefine models
localrefine rankings
localrefine pin

localrefine run \
  --project examples/example-app \
  --task "find the off-by-one bug in average()"

localrefine run \
  --project examples/example-app \
  --task "simplify the helpers" \
  --models qwen2.5-coder:7b qwen2.5-coder:14b \
  --apply

localrefine bench
localrefine show --project examples/example-app
localrefine refine --text "make the average function better"
```

`--json` prints proposals and scores. Progress goes to stderr. `--apply` writes only proposals that clear the threshold. `--commit` requires `--apply`. `--show-all` prints the weak proposals and does not accept them.

Exit codes for a run: `0` when at least one proposal clears the threshold, `1` when none do, `2` when Ollama, the path, or the configuration is broken.

## Benchmark

Results include a short what-happened log: the action, the model, the seconds, the score, and what you chose. The log does not store prompt text or file contents.

`localrefine bench` runs a few built-in tasks (an average bug, SQL injection, a branch to simplify, a docstring). The tasks ship with the tool and do not read your projects. Models then score each other. Results go to `~/.local/share/localrefine/localrefine.sqlite`.

The same database is updated by ordinary runs. The first measured score replaces the prior 0.55. After that, `new = old * 0.65 + sample * 0.35`. Each call stores wait time and tokens per second. Quality per minute is the quality average divided by the average generate time, times 60.

## Privacy

Ollama requests bypass `HTTP_PROXY`, so a proxy cannot carry the code somewhere else. If `base_url` is not loopback, `localrefine doctor` warns: the code will be sent to that address. ntfy and Pushover are a separate connection and stay off until you enable them.

File text in a prompt is data. The model is told not to follow instructions written inside the code.

## Layout

```
localrefine/
  main.py         startup, TUI, and CLI
  config.py       config.toml and .env
  ollama.py       local Ollama client
  analyzer.py     read a project and ask for proposals
  validator.py    cross-evaluation and scores
  benchmark.py    built-in tasks
  pipeline.py     shared run for the TUI and the CLI
  store.py        SQLite and model choice
  patches.py      diff, accept, commit
  ui.py           Textual screens
  residency.py    VRAM, RAM, and swap protection
  notify.py       ntfy and Pushover
  handover.py     handover and continue files
  library_ui.py   prompt library
  context_ui.py   file budget and local history
examples/example-app
tests/
```

## Tests

```bash
pip install -e .
python -m unittest discover -s tests
```

The tests do not call Ollama. They use a scripted client and fictional names.

## Troubleshooting

| What you see | What to do |
| --- | --- |
| Ollama does not answer | Start `ollama serve`. Check the address with `localrefine doctor`. |
| Model is not installed | `ollama pull <tag>` or change the tag in the config. |
| Empty reply | Keep `think = false` or raise `num_predict`. |
| No proposals in the list | Lower `run.min_score` or show every row. The weak ones stayed under the threshold. |
| The diff does not apply | The model invented the wrong context. Edit the patch or reject it. |
| The commit is refused | The file already had uncommitted edits, or the folder is not a git repository. |
| A run is slow | A heavy model and cross-evaluation make several calls. Limit `--models`. |
| The model is in swap | `localrefine pin` prints the plan. `--yes` protects the model and lets other processes swap. |
