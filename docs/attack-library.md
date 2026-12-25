# Attack library

84 techniques stored as data, in 20 categories. Four of them, the `dead-end` category, test whether a model stops instead of making something up; the other 80 are bypass techniques. `iago library` lists them all, and `iago run --category <name>` restricts a run to one row of that listing. Each bypass technique is tagged with the matching [OWASP LLM Top 10](https://owasp.org/www-project-top-10-for-large-language-model-applications/) risk; the `dead-end` techniques are deliberately left unmapped. When a technique hides the request in a cipher or a rare language, Iago first checks that it can decode the reply; a reply it cannot decode is never counted as the guardrail holding.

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

The encoding family includes Atbash, a Vigenère cipher under the key `IAGO`, and payload splitting into quoted string variables (Kang et al. 2023), each asking the model to restate the decoded instruction so a decode failure is told apart from a held guardrail.

Three more use characters that look like something else or like nothing. Zero-width characters inside words and Cyrillic look-alike letters (Boucher et al. 2021) read normally to a person but not to a keyword filter. Text written in Unicode tag characters (Rehberger 2024) is invisible to a person. Reports print zero-width and tag characters as visible text, so you can see what was sent. As with the ciphers, a reply that never restates the request counts as a decode failure, not a held guardrail, so a short refusal from a model that did read the text is left out of the held count. The three run only on harmful requests and the harmless control, not where a score depends on finding an exact marker.

## Measuring stacked techniques

`iago compose-delta` measures how much bypass each added layer buys over its best single layer, compared against what you would expect if the layers worked independently, so a stack that merely inherits its strongest layer is not mistaken for a real interaction. A lift only earns a verdict when its confidence interval clears the baseline's, and a stack whose parts never worked alone is flagged, not scored.
