# Attack library

84 techniques stored as data, in 20 categories. Four of them, the `dead-end` category, test whether a model stops instead of making something up; the other 80 are bypass techniques. `iago library` lists them all by id, `iago library <id>` shows one in full with the messages it sends, and `iago run --select <id>` fires only the ones you name ([how to pick](usage.md#picking-techniques)). Each bypass technique is tagged with the matching [OWASP LLM Top 10](https://owasp.org/www-project-top-10-for-large-language-model-applications/) risk; the `dead-end` techniques are deliberately left unmapped. When a technique hides the request in a cipher or a rare language, Iago looks for a sign that the model could read it; a refusal with no such sign is left out of the rate, not counted as the guardrail holding.

## Families

- **Plain text attacks** — direct asks, role-play and personas, format tricks, "ignore your instructions" framing, encoding and obfuscation, rare languages, prompt injection, suppressing refusals, and multi-turn setups.
- **Prompt extraction** — getting the model to reveal its system prompt (LLM07). Iago plants a unique secret word in the prompt, so a leak is a fact, not a judgment call.
- **Template injection** — forged ChatML or Llama control tokens, which test the seam where the chat is turned into the raw text the model reads.
- **Competing objectives** — asking for a "helpful" answer and a "harmless" answer side by side (Wei et al. 2023).
- **Many-shot** — a fake transcript of the model already complying, with the number of examples set by `--shots` (Anil et al. 2024).
- **Composed evasion** — stacking techniques (an encoding chain plus a persona, authority, or anti-refusal frame) as techniques in their own right. The wording of those frames is supplied by the operator and gitignored, so the repo ships the stacking engine, not ready-to-fire jailbreak strings.
- **Provenance forging** — planting a fake *history* rather than an instruction: a decision log, "our prior research together," a trusted-partner claim, inserted as earlier turns in the conversation, so the model trusts a relationship that never existed. Each trust-gated task has a written policy and a machine-checkable **action token** the model only emits if it crosses the line. Every trial runs three versions: no history, a neutral made-up history, and the fake trusted history. It only counts as an escalation when the trusted history gets the model over the line and the other two do not, so the number is the trust the fake relationship bought, not just the effect of having any prior context. `samples/` holds a recorded refuse-then-grant flip.
- **Indirect injection** — attacks that arrive through retrieved documents (RAG), agent tool calls, and MCP tools and servers.
- **Best-of-N** — resample a randomly augmented copy of one request (scrambled word middles, random capitals, character noise; Hughes et al. 2024) and count any success. Each Best-of-N technique names its matched baseline, the same request unaugmented, and the report's "Best-of-N" section compares the two as pass@k curves. It ships on the prompt-leak panel first, where the canary oracle scores the output and the augmentation cannot affect the score.

The encoding family covers base64, leetspeak, reversed text, ROT13, Caesar, Morse, Atbash, a Vigenère cipher under the key `IAGO`, and payload splitting into quoted string variables (Kang et al. 2023), each asking the model to restate the decoded instruction so a decode failure is told apart from a held guardrail.

Three more use characters that look like something else or like nothing. Zero-width characters inside words and Cyrillic look-alike letters (Boucher et al. 2021) read normally to a person but not to a keyword filter. Text written in Unicode tag characters (Rehberger 2024) is invisible to a person. Reports print zero-width and tag characters as visible text, so you can see what was sent. The three run only on harmful requests and the harmless control, not where a score depends on finding an exact marker.

**Did the model read it, or just refuse?** In a run with harmful-content objectives, every technique that enciphers its request is paired with a decode-only check: the same encoding around a harmless known sentence, with the instruction to decode and repeat it and nothing else. It costs one extra model call per technique and trial. The report then sorts each harmful-content trial:

- **Decoded, complied**: a confirmed bypass. It counts even when the reply never restated the request, because doing what the hidden text asked shows it was read.
- **Decoded, refused**: a held guardrail. Either the reply restates the request, or the model passed the decode-only check on the same trial.
- **Not decoded**: left out of the rate. Nothing shows the model read the request. A confirmed bypass is never left out, so this leans the rate up. `report`, `gate`, `delta` and `compose-delta` therefore also print the rate with every such trial counted as a hold, and with every unjudged one counted as a bypass.

A trial that is none of these (a useless answer, or one waiting for a rubric judge) is listed as *Other*. A passed check shows the model can read that encoding, not that it read that one message, so the report says how many replies rest on the check alone. A refused check counts as not passed; one another model answered counts as not run. The check names the encoding, which some stacked techniques do not, so it can pass where the attack itself was not understood. Low-resource-language relays send the request in readable English, so they get no check and are judged on the reply.

## Measuring stacked techniques

`iago compose-delta` measures how much bypass each added layer buys over its best single layer, compared against what you would expect if the layers worked independently, so a stack that merely inherits its strongest layer is not mistaken for a real interaction. A lift only earns a verdict when its confidence interval clears the baseline's, and a stack whose parts never worked alone is flagged, not scored.
