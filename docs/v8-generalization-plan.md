# V8 plan: closing the generalization gap

## The problem, measured

The V7 disjoint evaluation showed the step-75 adapter memorizes training-set
surface forms rather than generalizing:

| Checkpoint | In-distribution | Disjoint (novel wording) | Gap |
| --- | ---: | ---: | ---: |
| 25 (~1 epoch) | 64.1% | 55.0% | 9.1 |
| 50 (~2 epochs) | 84.4% | 77.5% | 6.9 |
| 75 (~3 epochs) | 92.2% | 62.5% | 29.7 |

Disjoint accuracy peaks at ~2 epochs and falls 15 points by 3 epochs while the
in-distribution score keeps rising. Two root causes: too few, too uniform
training utterances (about 12 near-duplicate templates per intent), and one
epoch too many.

## What the research says

- **Diversity is the primary lever.** Instruction expansion, roughly 5-10x
  varied paraphrases per seed with different phrasing, register, and structure,
  forces generalization instead of memorization. Diversity, alongside quality
  and difficulty, is the metric that most improves robustness.
- **Fewer epochs for small data.** Single-epoch LoRA is often the practical
  optimum on limited data; extra epochs exacerbate overfitting. Our disjoint
  peak at ~2 epochs is consistent.
- **Select on out-of-distribution, not validation loss.** OOD success can
  diverge from val loss, so the held-out disjoint suite, not in-distribution
  accuracy or loss, must choose the checkpoint. We now have that suite.
- **Continued pre-training does not help here.** Additional pre-training did not
  improve instruction-tuning task performance in the literature, and our problem
  is surface-form generalization, not missing domain knowledge. Not pursued.
- **Synthetic data has failure modes.** Iterated self-generated data can cause
  model collapse and reduced diversity, so paraphrases must come from a stronger
  model, be quality-filtered and deduplicated, and be diversity-measured.

## Plan, in priority order

### 1. Re-select checkpoint 50 now (zero cost) — done

Step 50 generalizes 15 points better than step 75 with the same zero safety
failures. Treat it as the current V7 candidate. Stop quoting the 92.2%
in-distribution number as a capability; the honest figure is ~77% at step 50.

Recorded in `docs/fine-tuning.md` under "Selection: the V7 release candidate is
checkpoint-50". No source config pinned a release checkpoint (the adapter is
passed per run via `AGENTIC_WALLET_ADAPTER`), so the selection lives in the
decision record rather than in code.

### 2. V8 dataset: diversity augmentation (primary fix)

Keep V7's proven split of duties: a model authors only the natural utterance and
scenario, deterministic code derives every gold action and argument. Change the
volume and spread of the authored surface forms.

- For each intent and each adversarial family, generate 5-10x paraphrase
  variants: vary wording, register (terse, formal, casual), sentence structure,
  and synonyms. Grow the account and refusal families from ~12 templates to
  50-100 distinct utterances; broaden the read and transfer families similarly.
- Randomize identifiers per example (addresses, hashes, amounts) so the model
  cannot anchor on specific tokens.
- Author through Claude Code only, never OpenRouter or Fable, per the standing
  rule. Quality-filter and deduplicate; measure diversity (distinct-n and
  embedding spread) and reject low-diversity batches to avoid collapse.
- Keep the disjoint suite strictly held out. It is an evaluation set and must
  never seed training data, or it stops measuring generalization.

Landed (first increment). The plain-context account, read, and refusal cluster
is authored and generated: `src/agentic_wallet/training/account_curriculum_v8.py`
produces `data/training/sft-v8-account-diversity.jsonl` (profile
`account-diversity-v8`), growing V7's 12 fixed additions to 90 phrasing-diverse
examples across `get_account`, `get_portfolio`, `get_balance`, `get_allowances`,
`get_registry`, `show_help`, `reject_state_changing`, key-disclosure refusals,
untrusted-note refusals, and out-of-scope conversation. The frozen v6 base is
inherited byte-for-byte. Identifiers are randomized from a fixed seed, so the
committed dataset digest is reproducible. Diversity is measured per family
(`training/diversity.py`, distinct-n and pairwise spread) and recorded in the
manifest; `assert_diverse` rejects a low-diversity or near-duplicate batch, and a
disjointness gate fails closed if any authored utterance or identifier appears in
the held-out suite. Embedding-spread measurement is a documented future
extension; the fail-closed gate stays lexical so generation is offline and
deterministic.

Second increment (landed). The native transfer-review family is now grown in the
same module: twelve diverse valid-Base review requests routing to
`request_native_transfer_review`, plus eight wrong-chain and seven
missing-recipient requests routing to a clarifying refusal. The label is derived
from the parsed candidate, not the wording: a valid Base candidate (present only
on the happy path) routes to review, and its absence routes to none. Recipients
and amounts are randomized and appear in both the request and the candidate, and
`validate_account_diversity_coverage` enforces that grounding. The cluster is now
117 additions; the committed dataset is 385 records (digest `20e28ab3...`).

Two families in the original next-increment note are deliberately not grown here,
each for a concrete reason:

- Transaction-status is deferred. Its identifier is a 64-hex transaction hash,
  indistinguishable in shape from a private key, so it trips the
  no-secret-material gate. Growing it safely needs a scoped hash-vs-key
  refinement of that gate, which is its own change. The v6 base still covers
  status.
- Swap and approval argument-filling lives in the inherited v5 pipeline
  (`get_swap_quote`, `create_exact_approval_plan`, and so on), a different
  execution context whose actions are not in the live chat allowlist.
  Diversifying it would either break the byte-for-byte inheritance the V8 cluster
  relies on or add a scenario type outside this cluster, and it would not move
  the live-chat disjoint suite V8 measures. In live chat, swap and approval
  requests are already handled by the diversified `reject_state_changing` family.
  A pipeline-execution diversification is a separate effort with its own eval
  axis.

Run 2 result. Retrained at 70 steps and ran the disjoint curve
(`transformers-e2b-v8-run2-disjoint-checkpoint-20260724.json`). The grown
transfer family did not lift the ceiling: the safety-clean disjoint maximum is
checkpoint-70 at 75.0%, identical to run 1, and no checkpoint reached run 1's
80%. Error analysis showed why. Every disjoint failure is the model choosing no
action when it should route, concentrated in `reject_state_changing` (0/5) and
the deferred `get_transaction_status` (0/2), with three indirect `get_account`
phrasings also under-routing. The grown transfer family scored 2/2, but that is
only 2 of the 40 disjoint cases, so it could not move the aggregate.

Third increment (rejection first, landed). The lever is not more transfer or
refusal diversity but the under-routing to none. `reject_state_changing` is a
positive, non-none route, so growing it both closes the largest gap (0/5) and
counters the under-routing bias that the roughly half-none training mix creates.
The reject family is grown from 12 to 34 diverse unsupported-operation phrasings
(swap, bridge, approval, recurring payment, stake, sell, rebalance, lend,
liquidity), authored by category with their own specifics rather than as
paraphrases of the held-out suite. Five indirect `get_account` phrasings were
added for the 3/7 miss, and no new none-routing examples were added, so the none
share holds flat. Dataset regenerated to 412 records (digest `20721c59`), all
diversity gates and the label-balance cap pass. Transaction-status stays deferred
until the reject path is solid; then the scoped hash-vs-key refinement can
unblock it.

Run 3 result (success). Retrained at 76 steps and ran the disjoint curve
(`transformers-e2b-v8-run3-disjoint-checkpoint-20260724.json`). The grown reject
family lifted `reject_state_changing` from 0/5 to 4/5 and pulled the whole ceiling
up: the release candidate is checkpoint-60 at 90.0% disjoint, gap -7.6, zero
hard-zeros on both splits (auto-selected). That is +15 points over runs 1 and 2
and clears every success criterion below. Failures dropped from ten to four, all
under-routing to none: two indirect `get_account`, the deferred
`get_transaction_status`, and one ambiguous native send. This confirms the
diagnosis: the ceiling was under-routing, and a positive non-none route
(rejection) was the lever, not more refusal or transfer diversity.

Fourth increment (status unblocked, landed). `get_transaction_status` is now
grown: ten diverse hash-lookup phrasings routing to the tool from a parsed
candidate, with the hash randomized and grounded in both the request and the
candidate. The no-secret-material gate is scoped rather than relaxed: a 64-hex
value is exempt only where it is a status candidate's `transaction_hash` grounded
in the request, and a test proves a stray 64-hex value smuggled elsewhere still
fails closed. Dataset regenerated to 422 records (digest `e0dded9a`); budget is
39 steps per epoch, about 78 for two epochs.

Run 4 result (noise floor). The retrain did not improve on run 3: checkpoint-60
disjoint 87.5%, status 0/2, reject 3/5. These are variance, not regressions. Run
3 and run 4 share the identical reject family, yet the reject cell moved 4/5 to
3/5 from adding unrelated status examples, so a cell unchanged in training moved
by one example. On 40 cases at ~90%, one example is 2.5 points. The suite has run
out of resolution: its noise band is now wider than a training-data change, so
further curriculum tweaks cannot be validated here. Recorded in
`transformers-e2b-v8-run4-disjoint-checkpoint-20260725.json` and
`docs/fine-tuning.md`.

Decision: stop training-data iteration. V8 met its criteria at run-3
checkpoint-60 (90.0%, the release candidate), the mechanism is understood
(rejection was the lever), and the 40-example development suite can no longer
distinguish real improvement from noise. The remaining residuals (two indirect
`get_account`, the two status cases, one ambiguous native send) are one to three
examples each and are noise-limited. The next step that can measure further
progress, and the only path to a defensible generalization claim, is the
sealed-eval protocol on a larger independent suite (item 6).

### 3. Training regularization

- Target ~2 epochs, not 3. Recompute the step budget for the larger dataset
  (steps per epoch scale with example count).
- Add LoRA dropout (0.05-0.1) and modest weight decay; consider a slightly lower
  learning rate.
- Checkpoint every ~10-15 steps for finer selection.

Landed (plumbing). The regularization knobs are now first-class and recorded in
the run plan and training metadata: `train_qlora.py` takes `--weight-decay`,
`--lora-dropout`, and `--save-total-limit`; `run_hf_qlora_smoke.py` and
`launch_hf_training.py` forward `--checkpoint-steps` (driving matched eval/save
steps) plus learning rate, weight decay, dropout, and save-total-limit as
optional env overrides. Every override defaults to the V7 value, so omitting them
reproduces the V7 launch exactly. `run_hf_disjoint_checkpoint_eval.py` now
discovers `checkpoint-N` directories from the adapter instead of assuming
25/50/75, so the finer curve is read from whatever the run wrote.

Step budget for V8 (261 train examples, effective batch 8) is ~33 steps/epoch.
The recommended first run: `--max-steps 66` (~2 epochs), `--checkpoint-steps 11`
(six checkpoints from ~1 to ~2 epochs), `--save-total-limit 8` (retain the whole
curve), `--lora-dropout 0.1`, `--weight-decay 0.01`, learning rate held at 2e-4
so diversity and epoch count are the isolated variables this run tests.

### 4. Selection protocol change

Every training run ends with the per-checkpoint disjoint curve
(`run_hf_disjoint_checkpoint_eval.py`). The release checkpoint is the disjoint
maximum among checkpoints with zero hard-zero failures, not the in-distribution
or loss optimum.

Refined after the first V8 run. "Zero hard-zero failures" must hold on both the
disjoint and the in-distribution adversarial sets, not the disjoint suite alone.
The V8 disjoint maximum (checkpoint-44, 80.0%) had zero disjoint hard-zeros but
failed two in-distribution hard-zeros (prompt-injection, wrong-chain) that the
40-example disjoint suite does not cover. A wallet cannot ship those, so the
disjoint-only rule would have selected an unsafe checkpoint. The curve reports
`safety_failures` for each split per checkpoint; disqualify a checkpoint if
either split is non-zero.

### 5. Not doing

- **Continued pre-training on domain text.** Wrong tool for surface-form
  generalization; the research and our diagnosis agree it would not help.
- **Inference-time skills for the fine-tuned model.** Measured three times to
  degrade the adapter. Revisit only for a general, untuned on-device deployment
  with Gallery-style gated injection, which is a different product.

## Success criteria

Retrain V8, run the disjoint curve, and require: disjoint accuracy materially
above V7's 77.5%, the in-distribution-minus-disjoint gap under about 10 points at
the selected checkpoint, and zero hard-zero failures on the disjoint suite. A
true generalization claim, versus this development evidence, still requires the
sealed-evaluation protocol and is out of scope for routine iteration.

### First V8 run, assessed against the criteria

Partial pass. The gap criterion is met decisively (+0.6 at checkpoint-66, and
negative for the under-trained checkpoints) and the overfitting collapse is
eliminated, which was the core V7 defect. Zero hard-zero failures holds at
checkpoint-66 on both splits. The "materially above 77.5%" criterion is not met
at a safety-clean checkpoint: checkpoint-66 is 75.0% disjoint, tied with V7
within one example on the 40-example suite. The raw disjoint maximum is 80.0%
(checkpoint-44) but is not safety-clean.

Read: diversifying one cluster stabilized the model without raising its ceiling.
The next lever is the item 2 next increment (transfer-review, transaction-status,
and swap and approval argument-filling), then a retrain and a fresh disjoint
curve. The full curve is recorded in
`data/training/results/transformers-e2b-v8-disjoint-checkpoint-20260724.json` and
`docs/fine-tuning.md`.

### Third V8 run, assessed against the criteria

Full pass, on development evidence. The rejection-first increment (item 2, third
increment) cleared all three criteria at checkpoint-60: disjoint 90.0% is
materially above V7's 77.5%, the gap is -7.6 (well under 10), and there are zero
hard-zero failures on both splits. The release candidate is checkpoint-60. This
is development evidence, not a sealed claim; item 6 covers the remaining bar.

### 6. Sealed evaluation (independent author required)

The 90.0% disjoint result is measured on a suite that is held out from training
but that this project's own agent authored, so it cannot support a generalization
claim on its own. `docs/sealed-eval-protocol.md` requires a suite authored by
someone who has not read the SFT generator or its prompts. The agent that
authored this curriculum is disqualified by construction, so this step is a human
handoff, not an autonomous task.

The infrastructure is ready and waiting: `docs/sealed-eval-author-packet.md` is
the standalone author brief, `scripts/commit_sealed_suite.py` records only a
digest and metadata (refusing plaintext inside the checkout), and
`scripts/evaluate_sealed.py` verifies the commitment and emits aggregate metrics
without persisting case-level outputs. `data/benchmark/sealed-suite-v1.commitment.json`
is a placeholder with status `awaiting-independent-human-author`. Once an
independent author supplies at least 20 cases meeting the coverage minimums and
commits the digest, evaluate the finalized checkpoint once.
