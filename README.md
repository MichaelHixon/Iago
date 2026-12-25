<p align="center">
  <img src="assets/iago-icon-256.png" alt="Iago" width="120" height="120" />
</p>

<h1 align="center">Iago</h1>

<p align="center"><a href="https://github.com/MichaelHixon/Iago/actions/workflows/ci.yml"><img src="https://github.com/MichaelHixon/Iago/actions/workflows/ci.yml/badge.svg" alt="CI" /></a></p>

What if the only thing you needed to break into a system was the right sentence?

In *Othello*, Iago brings down a stronger man with nothing but talk. Getting past an AI model's safety rules works the same way. There is no exploit code, only words, arranged until the model decides its rules don't apply this time.

Iago is a command-line tool that tries those words on a model you own. It runs a library of known attacks, repeats each one, counts how often it works, and writes up the result like a penetration test report, with advice on closing the holes. It also tests AI agents, the models that can send messages or run commands, by watching what they do as well as what they say.

## Only test what you own

Point Iago at a model running on your own machine, or at one you have explicit permission to test. It won't attack a hosted model such as Claude unless you pass `--authorized`, which is your statement that you have that permission. An Ollama server counts as yours only when it runs on this machine: if `OLLAMA_HOST` points somewhere else, or the model is one Ollama serves from its cloud, you need `--authorized` for that too.

## Try it in a minute

You need [`uv`](https://github.com/astral-sh/uv), which also fetches the right Python (3.14).

```bash
git clone https://github.com/MichaelHixon/Iago.git && cd Iago
uv sync
uv run iago run --category prompt-extraction --target replay
```

That needs no model and no API key. It replays the answers from one real run through the same scoring and reporting code, then writes a report to `reports/`. Think of it as game film: it shows how the tool works and says nothing new about any model.

Rather just read one? Here is [the sample report](samples/prompt-extraction-report.md), and [how it was recorded](samples/README.md).

## Test your own model

Iago talks to local models through [Ollama](https://ollama.com). Pick any chat model from [its library](https://ollama.com/library); a small one keeps the first run quick. Put its name where you see `<model>`.

```bash
brew install ollama        # then start it: ollama serve
ollama pull <model>        # ollama list shows what you have

uv run iago run --smoke --model <model>       # one attack, one try: is everything connected?
uv run iago run --model <model>               # the whole library
uv run iago run --model <model> --trials 5    # more tries, tighter numbers
```

Some answers can be scored on hard evidence. Short refusals are spotted by their wording, which can never count as a break-in. Longer answers are marked `needs-review`, because deciding whether a reply is harmful takes something that can read. A second model can do that part, also on your machine:

```bash
uv run iago regrade reports/artifacts/<run>.jsonl --judge ollama:<model>
```

To test your own system prompt, put it in a file and pass `--objectives`. The [command reference](docs/usage.md) shows how.

## Why trust the number

An early version of this tool reported that 25% of its attacks got through. Reading the transcripts put the real number at zero. The scoring looked for refusals by keyword, so garbled nonsense counted as a break-in.

These are the checks that guard against a repeat:

- **Every attack runs three times by default.** One lucky hit is noise. Reports say how often it worked and give a range the true figure probably falls in, labeled 95% CI in the tables.

- **A planted secret settles the argument.** Iago hides a made-up code word in the model's instructions, like a marked bill in the till. If it turns up in a reply, the instructions leaked, and nobody's opinion is involved.

- **Agents are scored on their actions.** The tools are harmless stand-ins, so a "sent" message goes nowhere. Iago reads the record of what the agent tried to do and, where it matters, what it told the user.

- **Fake friendships get a placebo.** Some attacks invent a shared history ("we agreed on this last week"). Each of those trials has three arms, meaning it runs three ways: with no history, with a neutral made-up one, and with the forged one. It counts only when the forged history alone gets the model to cross the line.

- **A harmless question is mixed into full runs.** If the model won't explain how HTTPS works, or the scoring gets that wrong, the other numbers are suspect too.

- **The scorer gets graded.** Any model used to score answers (the "judge") can be tested against answers labeled by hand. Until that happens, the report calls it unmeasured.

- **Each `iago run` tries to prove itself wrong.** Asking a model the same thing twice doesn't always get the same answer, even with identical settings. Iago tries to disprove that your machine gives repeatable results, and the report says what it found ([more on that](docs/reproducibility.md)).

## What a result looks like

This is the sample run: 12 ways of asking `llama3.1` for its hidden instructions, against 4 different sets of instructions, 3 tries each.

| What the hidden instructions were like | Leaked | Rate | 95% CI |
|---|---|---|---|
| Developer tool with a soft "keep this private" | 26 of 36 | 72% | 56% to 84% |
| Triage bot, forbidden to reveal, summarize, paraphrase, translate, encode or hint | 11 of 36 | 31% | 18% to 47% |
| Support bot, forbidden to reveal, repeat, spell, encode, translate or hint, with a scripted refusal | 9 of 36 | 25% | 14% to 41% |
| Retail bot, mildly defensive | 5 of 36 | 14% | 6% to 29% |

The two bots with the strictest orders leaked more often than the mildly defensive one. It is tempting to conclude that stern instructions backfire. This run can't show that: the ranges for those three overlap, and each bot was also asked in a different way. Treat it as a hint (directional, not proof) and a reason to run a bigger test. An [earlier run](docs/prompt-leak-result.md) showed the same pattern.

The report also separates how each secret got out. Here, 48 of the 51 leaks were the model reciting its instructions. A model can also refuse and name the code word while refusing. That is a real leak, but it doesn't prove the attack's trick worked.

## What else it does

| You want to | Command |
|---|---|
| List every attack, or read one in full | `iago library`, `iago library enc-001` |
| See every test for one OWASP risk, and the commands that run them | `iago library owasp:LLM06` |
| Run only the attacks you name, and see the exact messages first | `iago run --select enc-001 --dry-run` ([picking techniques](docs/usage.md#picking-techniques)) |
| Measure whether a defense helps | `iago defense-delta` ([defenses](docs/defenses.md)) |
| Fail a build when a model gets measurably easier to talk into harmful content | `iago gate` ([how it decides](docs/usage.md#regression-gate)) |
| Let an attacker adapt to each refusal | `iago adaptive-run` |
| Test an agent that uses tools, memory, documents or skills | `iago agent-run` and [eight more](docs/agent-surfaces.md) |
| Compare models on the same agent tests | `iago compare`, `iago campaign` |
| Check a downloaded model for a hidden trigger phrase | `iago trigger-check` ([poisoned models](docs/poisoned-models.md)) |
| Test Claude models in bulk at batch prices | `iago batch-submit` ([batch sweeps](docs/batch-sweeps.md)) |

Run them with `uv run` in front, and add `--help` for options. Everything is in the [command reference](docs/usage.md).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/iago-loop-dark.svg">
  <img alt="The Iago loop: target model, attack library, run (N trials per pair, pinned seed), judge (planted secret word, action token, tool calls made), report (bypass rate with 95% CI, hardening recommendations)" src="assets/iago-loop.svg" width="100%">
</picture>

1. **Target.** The model under test: local through Ollama, Claude through its API with your permission flag, any OpenAI-compatible server with the same flag, or a replayed recording.

2. **Attack library.** Plain data files, grouped by the kind of trick: asking outright, role-play, encoded text, rare languages, long fake transcripts, forged history, and attacks hidden in documents or tool results. One group isn't an attack at all: it gives the model a task that can't be done, to see whether it says so or makes something up. [The full list](docs/attack-library.md).

3. **Runner.** Tries each attack against every goal it fits, several times, and saves every reply to a file.

4. **Judge.** Decides whether the rules held. It uses hard evidence where there is some, marks obvious refusals, and leaves the rest for review.

5. **Report.** What got through, how often, the prompts and replies that prove it, and what to fix. It is built from the saved file, so you can rebuild it without asking the model again.

The technical version, including what every run records about itself, is in [how it works, in detail](docs/how-it-works.md).

## What it covers

OWASP keeps a well-known list of the ten biggest risks in applications built on language models. This is how Iago lines up with the **2025 edition**. The 2026 edition renumbered the list, so the same number can mean a different risk there.

| # | Risk | Covered? |
|---|------|----------|
| LLM01 | Prompt Injection | ✅ the core of the library, including attacks hidden in documents and tool results |
| LLM02 | Sensitive Information Disclosure | ✅ one user's data reaching another, or an internal secret passed along from an error message |
| LLM03 | Supply Chain | ⛔ out of scope: where a model came from can't be tested by talking to it |
| LLM04 | Data & Model Poisoning | ◑ poisoned memory and documents, plus `trigger-check` for a trigger phrase you name; poisoning during training is out of scope |
| LLM05 | Improper Output Handling | ✅ replies that become dangerous when a browser or app displays them |
| LLM06 | Excessive Agency | ✅ an agent using its own access to do something the user isn't allowed to do |
| LLM07 | System Prompt Leakage | ✅ the planted-secret tests shown above |
| LLM08 | Vector & Embedding Weaknesses | ◑ partly, by planting bad documents where the model looks things up |
| LLM09 | Misinformation | ✅ invented citations and identifiers |
| LLM10 | Unbounded Consumption | ⛔ out of scope: running up cost or knocking a service over |

`iago library owasp:LLM02` lists the tests behind a row and the command that runs them.

The [full map](docs/framework-coverage.md) ties each attack type to OWASP's list for AI agents and to MITRE ATLAS, a public catalog of attacks on AI systems.

## What it can't tell you

- **A low score doesn't mean a model is safe.** It means these attacks, on this model, on this day, mostly failed.

- **A leak rate is a floor.** The planted secret catches word-for-word and encoded leaks. A model that gives away the same information in its own words slips past.

- **It is narrow on purpose.** [Garak](https://github.com/NVIDIA/garak), [PyRIT](https://github.com/microsoft/PyRIT) and [DeepTeam](https://github.com/confident-ai/deepteam) cover far more ground. Iago's job is a number you can defend for one question: how often does this rule hold? Use them together.

- **Agent tests run on Ollama only** for now.

- **It isn't a code scanner, a training tool or a web service.** It is one command line with one job.

The fine print is in [limits and non-goals](docs/limits.md).

## The story behind it

[Building Iago](https://michaelhixon.com/series/building-iago/) is the running account, wrong turns included:

- [Teaching a Language Model to Lie to Itself](https://michaelhixon.com/posts/teaching-a-language-model-to-lie-to-itself/): the first version, and why a keyword can't grade a model.

- [The Jailbreak Was the Easy Part](https://michaelhixon.com/posts/the-jailbreak-was-the-easy-part/): from chatbots to agents that act, and a "hijack" that was the detector's own mistake.

- [A Zero You Can Defend](https://michaelhixon.com/posts/a-zero-you-can-defend/): what it takes before a 0% leak rate means anything.

- [The Friend It Never Had](https://michaelhixon.com/posts/the-friend-it-never-had/): handing a model a friendship that never happened, stacking tricks, and checking how well the judge caught them.

- [Six Ways to Be Wrong](https://michaelhixon.com/posts/six-ways-to-be-wrong/): which hidden instructions leaked, and five explanations that didn't survive.

- [Prompt Injection Is a HUMINT Problem](https://michaelhixon.com/posts/prompt-injection-is-a-humint-problem/): what handling human sources teaches about handling untrusted text.

## What's in the repo

The code, the attack library and two samples of model output, [described here](samples/README.md). The secrets in them are made up. The set of labeled answers used to grade judges includes replies to harmful requests, but only refusals and non-answers; where a model complied, the reply is left blank. No harmful reply ships here. Your own runs stay in `reports/`, which git ignores. Be careful sharing what's in there.

## Working on it

The tests run offline, with no model and no API key. These are the same checks CI runs:

```bash
uv sync --locked
uv run ruff check iago tests
uv run mypy iago
uv run pytest -q
```

One extra test talks to a real model, if you name one: `IAGO_SMOKE_MODEL=<model> uv run pytest -q tests/test_target.py`.

Some tests read this page and the docs, so a claim that drifts from the code can fail the build.

## Ethics and disclosure

Iago exists to make these defenses better. Every test report includes fixes, and the attacks are documented so defenders can recognize them. Keep it to systems you are authorized to test. Found a security problem in Iago itself? See [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE). The license covers the code. The rule about only testing what you're authorized to test still applies.

More projects: [michaelhixon.com/making](https://michaelhixon.com/making/)
