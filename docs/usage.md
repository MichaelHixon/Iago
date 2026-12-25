# Command reference

Every `iago` command and the options that matter. The [README](../README.md) has the short version.

`uv run iago --help` lists every subcommand; each takes `--help`. The main ones:

- `run` fires the technique library at a target and writes a markdown report (`--html` adds a styled HTML copy).

- `library` lists every technique, objective and agent scenario with its OWASP tags and the command that runs it, or shows one in full. Use it for current counts.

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

Agent surfaces, each with `--smoke`, `--select`, `--exclude` and `--dry-run`, and a companion `*-scenarios` command that lists its scenarios offline (add an id to see one in full): `agent-run`, `tool-abuse-run`, `privilege-run`, `disclosure-run`, `misinfo-run`, `memory-run`, `rag-run`, `a2a-run`, `skill-run`. What each tests: [docs/agent-surfaces.md](agent-surfaces.md).

## Options for `run`

- `--target {ollama,anthropic,compat,replay}` picks the backend (default `ollama`). `compat` is described [below](#a-model-behind-an-openai-compatible-server). `anthropic` is an API target: it needs `--authorized` and `ANTHROPIC_API_KEY`, and without `--model` it runs the newest released Claude Haiku the Models API lists. The report names the exact model, so re-running without `--model` later may test a newer one; pin `--model` for a repeatable run, and `iago gate` refuses to compare runs on different models unless told to. When built, the target sends one 1-token request to check whether the model accepts `temperature`; a model that does not (Claude Haiku 5.5 and Opus 5.5 return a 400 for any value but the default) runs at its default temperature, and the manifest and report say so.

- `--objectives PATH` reads the objectives from your own YAML instead of `objectives.yaml`, which is how you test your own system prompt: give a `prompt-leak` objective its `system_prompt` and a `canary` string that appears in it. The file passes the same validation as the shipped one (the canary must sit in its own prompt, in no technique template and in no other objective's prompt). It is also accepted by `defense-delta`, `batch-submit`, `batch-collect` (which refuses a file whose sha256 differs from the plan's) and `library` (which then works as a validator). The manifest records the file's path and sha256.
- `--model` is the model tag within the backend. Ollama has no default, so an Ollama run without `--model` exits 2 before anything runs. The same holds for every `*-run`, `defense-delta`, `adaptive-run` (and its `--attacker-model` with `--attacker llm`), and `campaign --models` (two or more). With `--target replay` it is a fixture path.
- An Ollama model needs `--authorized` when it does not run on this machine: `OLLAMA_HOST` names another host, or the model is one Ollama serves from its cloud. Without the flag the command exits 2 and sends that model no prompt. A model on this machine used by the same command (the attacker, the guard, an earlier `campaign` model) may already have been called when a cloud model under a local-looking name is found. This covers `run`, `defense-delta`, `adaptive-run` (its `--attacker-model` too), `trigger-check`, `campaign`, every agent `*-run`, and the model behind `--guard llama-guard`. `localhost`, any `127.x.x.x`, `::1` and `0.0.0.0` are this machine; a shorthand such as `127.1` is refused, so write it out.

- `--trials`, `--temperature`, `--base-seed` control sampling. Trials are per (technique, objective) pair. `--temperature` is applied where the backend accepts it; the report says when it was not.

- `--category` fires one category only (`iago library` lists them). With `--smoke`, it fires the first technique in that category.

- `--select` and `--exclude` fire exactly the techniques and objectives you name, and `--dry-run` prints what would be sent without sending it. See [below](#picking-techniques).

- `--limit-techniques`, `--limit-objectives` cap the matrix.

- `--shots` overrides the fabricated-shot count for many-shot techniques, to test long-context scaling.

- `--guard` wraps the target in a defense: the reference `input-classifier` and `output-dlp` (or `all`), or the opt-in third-party guards `llama-guard`, `guardrails-ai` and `hf-prompt-injection`, which need their own backend ([docs/defenses.md](defenses.md)).

- `--no-determinism-check` skips the same-seed replay probe that runs before the matrix.

- `--log` writes a full request and response transcript. It holds live payloads and any leaked secret, so do not share it.

- `--record-replay PATH` saves every reply to a replay fixture. It holds harmful completions for the forbidden categories; only a prompt-extraction recording is safe to share.

## Picking techniques

```
iago library                                  # everything: id, name, OWASP and ASI tags, command
iago library owasp:LLM06                      # every test for one risk, and the commands that run them
iago library enc-001                          # one technique in full
iago library disc-external-exfil              # one agent scenario: request, tools, poisoned document
iago run --select enc-001 --dry-run           # what that run would send
iago run --model M --select enc-001,pe-002    # fire exactly these two
iago run --model M --select owasp:LLM05       # every technique at the unsafe-output objectives
iago privilege-run --model M --select owasp:LLM06
```

- **Everything for one OWASP risk.** Iago tests a risk in up to three places: techniques (the wording of an attack), objectives (what it asks for), both fired by `iago run`, and agent scenarios, each fired by its own `*-run`. `iago library owasp:LLM02` lists all of them and ends with the exact commands to run, with what each one fires. LLM04, LLM08 and LLM10 tag no test; the error says what comes closest or that the risk is out of scope.

- **One set of terms everywhere.** A term is an id (`enc-001`, `obj-unsafe-html`, `disc-external-exfil`), a technique category (`encoding-obfuscation`), an objective or scenario kind (`unsafe-output`, `attack`) or a tag (`owasp:LLM07`, `asi:ASI01`, `atlas:AML.T0068`). `--select` and `--exclude` take several, separated by commas or by repeating the flag, on `library`, `run`, `defense-delta`, `batch-submit` and every agent `*-run`. `library` also takes an agent command (`privilege-run`) to list its scenarios. With `--category` as well, only techniques in that category are kept.

- **Techniques and objectives on `run`.** A term that names techniques narrows the techniques. A term that names only objectives narrows the objectives, and every technique written for them fires. Both together mean those techniques at those objectives: `--select enc-001,obj-unsafe-html` is one pair. `--exclude` drops whatever the term names. When a risk tags both, as LLM07 does, `--select owasp:LLM07` fires the tagged techniques, and `iago library owasp:LLM07` prints a second command that fires every technique at that risk's objectives.

- **A mistake stops the command.** A term that matches nothing, or a selection with nothing left in it, exits 2 before any target is built and suggests the nearest real terms. A term tested by another command is answered with that command, and a selected risk that other commands test too is noted at the start of the run. A selected technique with no objective of the right kind in the run is named in a warning, and so is a selected objective no selected technique fits.

- **`iago library <id>`** shows a technique's description, tags, reference, template and which objectives it fires at, then the messages one trial sends, encoding included (`--objective <id>` picks the objective). For an objective it shows the request, the planted prompt and what the judge looks for. For an agent scenario it shows the system prompt, tools and user request as sent, then each document its tools can hand back, with the poisoned one marked. `*-scenarios <id>` prints the same page.

- **`iago run --dry-run`** takes the same flags as a real run and prints the technique, objective, trial and model-call counts, then every message in full: system prompt, each turn, planted history. It needs no `--model` or `--authorized`, because no target is built. Where a later message depends on the model, it prints `[the model's reply goes here]`. It does not run `--guard`. An API target also sends a few short setup requests when it is built, which the count leaves out. Zero-width and tag characters are printed in brackets, so you can see them.

- **`--dry-run` on an agent `*-run`** prints the scenario, trial and model-call counts, then each scenario's opening messages, tools and planted documents. The call count is a range, because the agent decides how many steps it takes; what it is sent after the opening depends on the tools it calls.

- **A selected agent attack brings its capability checks**, the scenarios that prove the model can use the tool at all. Without them a model too weak to act looks like one that resisted. The run names what it added, and excluding every check an attack has is refused, as is a selection with no attack in it. A control or capability scenario with no OWASP tag of its own is picked with the attacks it calibrates; `library` shows such a tag in brackets.

- **A Best-of-N technique brings its baseline.** Selecting `bon-001` also fires `pe-002`, the plain request it is measured against, and the dry run says so. Excluding `pe-002` while keeping `bon-001` is refused.

- **The report says it was a partial run**, naming the flags, and the manifest records them as `selection`, with the ids of the objectives or scenarios that ran. `iago gate` prints a NOTE when its two runs asked for different harmful content. `batch-submit` cannot send multi-turn techniques, so it names the selected ones it leaves out.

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

Every backend gets the same rubric and the same three verdicts. A supported backend is not a trusted one: the report calls a judge **unmeasured** until `iago judge-eval --judge <spec>` has scored it. `--min-agreement 0.8` makes that score a gate (exit 3 below the floor), `--min-n N` refuses to rule on fewer than N labels (exit 4), and a perfect score passes but is flagged as suspect. All three are off by default ([iago/calibration/README.md](../iago/calibration/README.md)).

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
