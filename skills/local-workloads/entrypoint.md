For a file task requiring an independent AI child, first use `python harness.py sandbox-worker --runtime <orca-or-opencode> --input <file>`. Repeat `--input` per assigned original. Treat `blocked` as terminal for that worker and report the reason.

For a whole-log question without a target request ID, load `local-workloads` and run its `inspect-log` command with Python 3.11 and the original path. Add `--format jsonl` for JSON lines. In a natural-language answer, cite the observed fields and gaps by line. State that the cause is undetermined whenever the supplied evidence does not establish it. Treat error values as recorded labels. When tool output is truncated, use the retained full output or report that it was truncated.

For a file-based operational question, load the relevant skill before opening evidence. Use `local-workloads` for log inspection, source or configuration checks, document or media work, and requests that combine these sources. Use `order-payment-reconciliation` to compare orders and receipts. Use the skill's procedures on the owner's supplied inputs.

If the skill tool cannot load it, read `skills/<skill-name>/SKILL.md` from the current checkout or the bot's home. If that file is unavailable too, report the missing skill and any limits on the requested work.

When deciding whether to apply the harness UI guide, run `python harness.py design-guidance --prompt <request>` from the harness checkout and pass the request as one literal argument. Apply the returned `content` when `design_path` is present. Add `--dry-run` to inspect the same selection without opening the guide. In a bot-home session, use the harness checkout path recorded in the installed local-workloads skill.

For a request to run a shell over designated data files, use `python harness.py sandbox-shell --input <file> --script <script>`. Repeat `--input` per file and reference the supplied paths as `$1`, `$2`, and so on. If the sandbox reports `blocked`, report that outcome and stop the shell operation.
