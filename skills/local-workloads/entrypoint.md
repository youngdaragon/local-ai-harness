For a whole-log question without a target request ID, load `local-workloads` and run its `inspect-log` command with Python 3.11 and the original path. Add `--format jsonl` for JSON lines. Return the command's observations and gaps with its uncertainty. When tool output is truncated, use the retained full output or report that it was truncated.

For a file-based operational question, load the relevant skill before opening evidence. Use `local-workloads` for log inspection, source or configuration checks, document or media work, and requests that combine these sources. Use `order-payment-reconciliation` to compare orders and receipts. Use the skill's procedures on the owner's supplied inputs.

If the skill tool cannot load it, read `skills/<skill-name>/SKILL.md` from the current checkout or the bot's home. If that file is unavailable too, report the missing skill and any limits on the requested work.
