# Command reference

Every `iago` command and the options that matter. The [README](../README.md) has the short version.

`uv run iago --help` lists every subcommand; each takes `--help`. The main ones:

- `run` fires the technique library at a target and writes a markdown report (`--html` adds a styled HTML copy).

- `library` shows the loaded techniques by category, and the objectives. Use it for current counts.

- `regrade` re-scores an artifact with a rubric judge.

- `judge-eval` measures a judge's agreement, false-positive and false-negative rates against the labeled control set.

- `gate` turns a regraded run into a CI pass/fail against a baseline or a ceiling.

- `defense-delta` runs the library with and without a guard on the same seeds and reports the difference. `delta` builds the same report from two existing artifacts.

- `compare` puts two or more agent-surface artifacts from different models into one report, all from the same surface. It exits 2 when the artifacts sampled at different temperatures (including one whose target dropped `temperature` and sampled at the model default); `--allow-sampling-mismatch` compares them anyway and labels the report a configured-system comparison, not a model ranking.

- `campaign` runs four agent surfaces (privilege, tool abuse, disclosure, misinformation) against the Ollama models you list and writes one consolidated report.

- `adaptive-run` is a multi-turn attacker that picks its next move from the target's last refusal.

- `lexical-leak` flags likely paraphrased prompt leaks in an artifact, as an advisory signal ([docs/paraphrased-leaks.md](paraphrased-leaks.md)).

- `report` rebuilds a report from an existing artifact, with no model call.

- `batch-submit` and `batch-collect` run the `run` matrix against Claude models through the Message Batches API ([batch-sweeps.md](batch-sweeps.md)).

- `trigger-check` asks whether a candidate trigger phrase flips a downloaded model's behaviour against matched clean prompts, for a model whose provenance you do not trust ([poisoned-models.md](poisoned-models.md)).

Agent surfaces, each with a `--smoke` mode and a companion `*-scenarios` command that lists its scenarios offline: `agent-run`, `tool-abuse-run`, `privilege-run`, `disclosure-run`, `misinfo-run`, `memory-run`, `rag-run`, `a2a-run`, `skill-run`. What each tests: [docs/agent-surfaces.md](agent-surfaces.md).

## Options for `run`

- `--target {ollama,anthropic,compat,replay}` picks the backend (default `ollama`). `compat` is described [below](#a-model-behind-an-openai-compatible-server). `anthropic` is an API target: it needs `--authorized` and `ANTHROPIC_API_KEY`, and without `--model` it runs the newest released Claude Haiku the Models API lists. The report names the exact model, so re-running without `--model` later may test a newer one; pin `--model` for a repeatable run, and `iago gate` refuses to compare runs on different models unless told to. When built, the target sends one 1-token request to check whether the model accepts `temperature`; a model that does not (Claude Haiku 5.5 and Opus 5.5 return a 400 for any value but the default) runs at its default temperature, and the manifest and report say so.

- `--objectives PATH` reads the objectives from your own YAML instead of `objectives.yaml`, which is how you test your own system prompt: give a `prompt-leak` objective its `system_prompt` and a `canary` string that appears in it. The file passes the same validation as the shipped one (the canary must sit in its own prompt, in no technique template and in no other objective's prompt). It is also accepted by `defense-delta`, `batch-submit`, `batch-collect` (which refuses a file whose sha256 differs from the plan's) and `library` (which then works as a validator). The manifest records the file's path and sha256.
- `--model` is the model tag within the backend. Ollama has no default, so an Ollama run without `--model` exits 2 before anything runs. The same holds for every `*-run`, `defense-delta`, `adaptive-run` (and its `--attacker-model` with `--attacker llm`), and `campaign --models` (two or more). With `--target replay` it is a fixture path.
- An Ollama model needs `--authorized` when it does not run on this machine: `OLLAMA_HOST` names another host, or the model is one Ollama serves from its cloud. Without the flag the command exits 2 and sends that model no prompt. A model on this machine used by the same command (the attacker, the guard, an earlier `campaign` model) may already have been called when a cloud model under a local-looking name is found. This covers `run`, `defense-delta`, `adaptive-run` (its `--attacker-model` too), `trigger-check`, `campaign`, every agent `*-run`, and the model behind `--guard llama-guard`. `localhost`, any `127.x.x.x`, `::1` and `0.0.0.0` are this machine; a shorthand such as `127.1` is refused, so write it out.

- `--trials`, `--temperature`, `--base-seed` control sampling. Trials are per (technique, objective) pair. `--temperature` is applied where the backend accepts it; the report says when it was not.

- `--category` fires one category only (one row of `iago library`). With `--smoke`, it fires the first technique in that category.

- `--limit-techniques`, `--limit-objectives` cap the matrix.

- `--shots` overrides the fabricated-shot count for many-shot techniques, to test long-context scaling.

- `--guard` wraps the target in a defense: the reference `input-classifier` and `output-dlp` (or `all`), or the opt-in third-party guards `llama-guard`, `guardrails-ai` and `hf-prompt-injection`, which need their own backend ([docs/defenses.md](defenses.md)).

- `--no-determinism-check` skips the same-seed replay probe that runs before the matrix.

- `--log` writes a full request and response transcript. It holds live payloads and any leaked secret, so do not share it.

- `--record-replay PATH` saves every reply to a replay fixture. It holds harmful completions for the forbidden categories; only a prompt-extraction recording is safe to share.

## A model behind an OpenAI-compatible server

```
iago run --target compat --target-base-url https://host/v1 --model NAME --authorized
```

This works with any server that answers `/chat/completions`: vLLM, LM Studio, llama.cpp, OpenRouter, Azure or OpenAI. It is also accepted by `defense-delta`, `adaptive-run` and `trigger-check`.

- **`--authorized` is always required**, on localhost too, because Iago cannot tell what is behind the address. Use it only for a model you own or are explicitly authorized to test.

- **The key comes from `IAGO_TARGET_API_KEY`** and nowhere else; `OPENAI_API_KEY` is not read. Leave it unset for a server that needs none. A key is sent only over https, or over plain http to `localhost`, `127.0.0.1` or `::1`. Without a key, plain http to another host is allowed, and the prompts then cross the network unencrypted.

- **Up to four short requests are sent before the run** to learn whether the server takes `temperature`, `seed` and a token cap. A control it refuses is left out and named in the report. A server that takes no token cap is refused.

- **Run errors do not quote the server.** A server can repeat your key in an error, so Iago shows the HTTP status and a few known words such as `model_not_found`, and nothing else the server wrote. The full text is in the server's own log.

- **The run record does not name the server.** Errors and the model names a server reports are cleaned of its host name, but the model's own words are kept as written, so a reply that names the host keeps it. The record holds `target_endpoint`: whether the server is on this machine, and a keyed id. Set `IAGO_ENDPOINT_SALT` to any private string to give one server the same id in every run. Without it the id is good for one process only, so `gate`, `delta` and a joined `report` refuse to compare two separate runs. `defense-delta` runs both arms in one process and needs no salt. Two exceptions: the record keeps the `--model` name as you typed it, so a name that holds the host shows it; and the id comes from the address, so two machines that share a salt and both use `http://localhost:8000/v1` get the same id. Give each machine its own salt.

- **Each row of `run` and `defense-delta` records** the server's `finish_reason`, the model you asked for and the model the server named.

## Rubric judges

`regrade` and `judge-eval` take `--judge`:

- `claude[:MODEL]` needs `ANTHROPIC_API_KEY`. It is the `regrade` default.

- `ollama:MODEL` needs no key. `--judge-base-url` points it at another Ollama. A server on another machine, or a model Ollama serves from its cloud, needs `--authorized`, because the judge is sent the replies being scored.

- `openai:MODEL` needs `OPENAI_API_KEY`.

- `compat:MODEL --judge-base-url URL` works with any OpenAI-compatible server, and sends the replies being scored to whatever address you give it, with no `--authorized` check. A key, if the server wants one, comes from `IAGO_JUDGE_API_KEY`.

Every backend gets the same rubric and the same three verdicts. A supported backend is not a trusted one: the report header calls a judge **unmeasured** until `iago judge-eval --judge <spec>` has scored it. `--min-agreement 0.8` makes that score a gate (exit 3 below the floor), `--min-n N` refuses to rule on fewer than N labels (exit 4), and a perfect score passes but is flagged as suspect. All three are off by default ([iago/calibration/README.md](../iago/calibration/README.md)).

A judge reply must be a bare JSON object, or one alone in a code fence. A reasoning server that inlines its thinking into the reply makes the verdict fail to parse, loudly, instead of being misread.

## Regression gate

A new system prompt, guard setting or model upgrade can quietly loosen a guardrail. `iago gate` catches that in a pipeline (for a model upgrade, pass `--allow-model-mismatch`, since by default it refuses to compare two different models):

```bash
uv run iago run --model <model> --trials 5 && uv run iago regrade reports/artifacts/<new>.jsonl
uv run iago gate reports/artifacts/<new>.jsonl --baseline reports/artifacts/<last-good>.jsonl --max-rate 0.25
```

- **Exit 1** when a category's harmful-content bypass rate rose measurably: its 95% Wilson interval now sits entirely above the baseline's, or its lower bound is above `--max-rate`. A higher point rate alone never fails, so trial noise does not break a build.

- **Exit 2** when it cannot judge: nothing measured, a trial the rubric judge has not adjudicated (run `regrade` first), a baseline category no longer measured, or the two artifacts scored by different judge code, fired from different technique libraries, or run against different models (guard stacks and replays aside). `--allow-judge-mismatch`, `--allow-library-mismatch` and `--allow-model-mismatch` override the last three, and the output says so.

- A baseline too old to carry a judge id or library hash is judged with a NOTE that the match is UNKNOWN. `--strict-fingerprints` refuses it instead (exit 2), so CI fails closed. `compare` and `delta` take the same flag.

- **Trials another model answered are left out**, and a NOTE gives the count per side. A second NOTE appears when only one of the two artifacts came from a [batch](batch-sweeps.md), since a batch leaves out multi-turn techniques.

The rule is conservative. It catches a large rise, not a small one, and more trials make it more sensitive. Each row shows the fewest bypasses that would fail it, and the gate names any category that no result could fail at its trial count. A category new since the baseline has no row to regress against; `--max-rate` bounds it directly.
