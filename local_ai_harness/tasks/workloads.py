"""File-oriented local workflows. Paths and matching rules come from the caller."""
import ast
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from datetime import date
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import unicodedata
import wave

from local_ai_harness.dispatch.task_runner import generate
from local_ai_harness.guards import injection_flag
from local_ai_harness.providers.transports import InputError, run_bounded, strict_json
from local_ai_harness.results import RunResult


def read(path):
    with path.open("rb") as stream:
        data = stream.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024:
        raise InputError("input_limit")
    return data.decode("utf-8-sig")


def rows(path, columns, sheet=None, optional=(), *, validate_amounts=True):
    if path.suffix.lower() == ".xlsx":
        from local_ai_harness.tasks.xlsx_input import xlsx_rows
        records = xlsx_rows(path, columns, sheet, optional)
        if validate_amounts and "won" in columns:
            for record in records:
                amount(record)
        return records
    if sheet is not None:
        raise InputError("sheet_requires_xlsx")
    import io
    reader = csv.DictReader(io.StringIO(read(path), newline=""), strict=True)
    header = reader.fieldnames or []
    if not set(columns) <= set(header) or len(header) != len(set(header)):
        raise InputError("invalid_columns")
    records = list(reader)
    if not records or any(None in row or None in row.values() for row in records):
        raise InputError("incomplete_csv")
    return records


def amount(row):
    if not re.fullmatch(r"[+-]?[0-9]+", row["won"].strip()):
        raise InputError("invalid_amount")
    return int(row["won"])


class Hold(Exception):
    pass


CHOOSE_MODEL = "qwen3.5:4b"
# gemma4:26b-a4b-it-qat answers choose more often but pins about 10 GB of RAM, so it runs only when picked.
CHOOSE_MODELS = (CHOOSE_MODEL, "gemma4:26b-a4b-it-qat")


def choose(role, source, options, metrics, model=CHOOSE_MODEL):
    if not source.strip() or not options:
        raise Hold("missing_evidence")
    prompt = ("Select a supported option or abstain. Return JSON with choice and evidence. "
              "Use an exact quote from source supporting the choice. Use null for uncertainty.\n" +
              json.dumps({"task": role, "source": source, "options": options}, ensure_ascii=False))
    attempt = {}
    schema = {"type": "object", "required": ["choice", "evidence"], "properties": {
        "choice": {"enum": [*options, None]}, "evidence": {"type": "string"}}}
    # 2048 is the floor; a longer source raises num_ctx, and one past the cap holds with context_limit.
    raw, failure, _ = generate(11434, model, "generate", {"prompt": prompt, "format": schema},
                               192, 2048, metrics=attempt, role="resolve a bounded evidence question")
    metrics["calls"] = metrics.get("calls", 0) + attempt.get("calls", 0)
    if failure:
        raise Hold(failure)
    try:
        answer = strict_json(raw)
        choice, quote = answer["choice"], answer["evidence"]
        supported = (isinstance(choice, str) and choice in options and isinstance(quote, str) and quote.strip()
                     and quote in source)
    except (KeyError, ValueError, TypeError):
        supported = False
    if not supported:
        raise Hold("unsupported_answer")
    # A line that reads like an instruction to the AI can steer the choice whatever line the answer quotes,
    # so a marked source goes to a person, as dispatch does with a marked input. A check that cannot finish holds.
    checked = injection_flag.flag(source)
    metrics["calls"] = metrics.get("calls", 0) + checked["model_calls"]
    if checked["failure"]:
        raise Hold("injection_check_" + checked["failure"])
    if checked["flagged"]:
        raise Hold("injection_flag")
    return choice, quote


def payment_order(row, order_ids):
    key = row["id"].strip()
    if key:
        if key not in order_ids:
            raise Hold("unknown_order_id")
        return key, "id", key
    memo = row.get("memo", "")
    explicit = memo.strip()
    if explicit not in order_ids:
        explicit = re.sub(r"^(?:order(?:\s+id)?|주문번호)(?:\s*[:#]\s*|\s+)", "", explicit, flags=re.I)
    if explicit in order_ids:
        return explicit, "memo", memo
    return None, "memo", memo


def corrected_order(memo, order_ids, note_path, metrics, model):
    options = sorted(k for k in order_ids if re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", memo))
    note = read(note_path)
    key, quote = choose("resolve payment order ID; cite the correction",
                        memo + "\nCorrection: " + note, options, metrics, model)
    if quote not in note or not re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", quote):
        raise Hold("unsupported_order")
    return key, "note", quote


def reconcile_input(path, sheet, role):
    records = rows(path, ("id", "won"), sheet, optional=("memo",) if role == "payments" else (),
                   validate_amounts=False)
    seen = set()
    errors = []
    for number, row in enumerate(records, 1):
        try:
            row["amount"] = amount(row)
            if role == "orders":
                key = row["id"].strip()
                if not key or key in seen:
                    raise InputError("ambiguous_order_id")
                seen.add(key)
        except (ValueError, InputError) as error:
            errors.append({"role": role, "record": number, "error": str(error)})
    return records, errors


def reconcile(args, metrics):
    if not getattr(args, "details", False):
        balances = {}
        for row in rows(args.orders, ("id", "won"), getattr(args, "orders_sheet", None)):
            key = row["id"].strip()
            if not key or key in balances:
                raise InputError("ambiguous_order_id")
            balances[key] = -amount(row)
        order_ids = set(balances)
        note = args.note
        for row in rows(args.payments, ("id", "won"), getattr(args, "payments_sheet", None), optional=("memo",)):
            won = amount(row)
            key, _, memo = payment_order(row, order_ids)
            if key is None:
                if not note:
                    raise Hold("unassigned_payment")
                key, _, _ = corrected_order(memo, order_ids, note, metrics, getattr(args, "model", CHOOSE_MODEL))
                note = None
            balances[key] += won
        return {key: value for key, value in balances.items() if value}

    return reconciliation_details(args, metrics)


def reconciliation_details(args, metrics):
    report = {"sources": {}, "orders": {}, "payments": {}, "differences": {},
              "unassigned": [], "errors": []}
    if args.note:
        report["sources"]["note"] = {"file": str(args.note)}
    tables = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {}
        for role in ("orders", "payments"):
            path = getattr(args, role)
            sheet = getattr(args, role + "_sheet", None)
            report["sources"][role] = {"file": str(path), "sheet": sheet}
            pending[role] = pool.submit(reconcile_input, path, sheet, role)
        for role, future in pending.items():
            try:
                tables[role], errors = future.result()
                report["errors"].extend(errors)
            except (csv.Error, ValueError, OSError, InputError) as error:
                report["errors"].append({"role": role, "record": None,
                                         "error": str(error)})
    if report["errors"]:
        return report
    balances = {}
    for number, row in enumerate(tables["orders"], 1):
        key = row["id"].strip()
        balances[key] = -row["amount"]
        report["orders"][key] = {"record": number, "won": row["amount"]}
    order_ids = set(balances)
    correction_used = False
    for number, row in enumerate(tables["payments"], 1):
        evidence = {"record": number, "won": row["amount"]}
        try:
            key, field, basis = payment_order(row, order_ids)
            if key is None:
                if not args.note or correction_used:
                    raise Hold("unassigned_payment")
                correction_used = True
                key, field, basis = corrected_order(basis, order_ids, args.note, metrics,
                                                    getattr(args, "model", CHOOSE_MODEL))
        except (Hold, ValueError, OSError, InputError) as error:
            report["unassigned"].append({**evidence, "id": row["id"], "memo": row.get("memo", ""),
                                         "reason": str(error)})
            if not isinstance(error, Hold):
                report["errors"].append({"role": "note", "payment_record": number, "error": str(error)})
            continue
        balances[key] += row["amount"]
        report["payments"].setdefault(key, []).append({**evidence, "field": field, "basis": basis})
    differences = {key: n for key, n in balances.items() if n}
    assigned = [row for group in report["payments"].values() for row in group]
    order_total = sum(row["amount"] for row in tables["orders"])
    payment_total = sum(row["amount"] for row in tables["payments"])
    assigned_total = sum(row["won"] for row in assigned)
    unassigned_total = sum(row["won"] for row in report["unassigned"])
    if (len(assigned) + len(report["unassigned"]) != len(tables["payments"])
            or payment_total != assigned_total + unassigned_total
            or sum(differences.values()) != assigned_total - order_total):
        raise InputError("reconciliation_total_mismatch")
    report["totals"] = {"ordered": order_total, "received": payment_total,
                        "assigned": assigned_total, "unassigned": unassigned_total}
    report["differences"] = differences
    return report


def customer_name(name):
    return " ".join(unicodedata.normalize("NFKC", name).split())


def dedup(args, metrics):
    if getattr(args, "details", False):
        return dedup_details(args)
    if getattr(args, "task_id", None) is not None:
        raise InputError("task_id_requires_details")
    groups = {}
    for row in rows(args.input, ("id", "name"), getattr(args, "sheet", None)):
        key = row["id"].strip()
        name = customer_name(row["name"])
        if not key or not name:
            raise Hold("missing_identity")
        groups.setdefault(key, set()).add(name)
    result = {}
    for key, names in groups.items():
        if len(names) == 1:
            result[key] = next(iter(names))
        elif args.note:
            name, quote = choose(f"official name for {key}", read(args.note), sorted(names), metrics,
                                 getattr(args, "model", CHOOSE_MODEL))
            if name not in quote:
                raise Hold("unsupported_name")
            result[key] = name
        else:
            raise Hold("conflicting_names")
    return result


def confirmed_customer_name(key, names, note):
    if len(note) != 1 or "" in names:
        return None
    identifier, separator, name = note[0]["quote"].partition(":")
    if separator and identifier.strip() == key:
        return names.get(customer_name(name).casefold())
    return None


def dedup_details(args):
    task_id = args.task_id if args.task_id is not None else args.input.stem
    if not task_id.strip() or len(task_id) > 256:
        raise InputError("invalid_task_id")
    source = {"table": str(args.input.resolve()), "sheet": args.sheet}
    note = []
    if args.note:
        source["note"] = str(args.note.resolve())
        note = read(args.note).splitlines()
    groups, result, evidence, unverified = {}, {}, {}, []
    for number, row in enumerate(rows(args.input, ("id", "name"), args.sheet), 1):
        key = row["id"].strip()
        record = {"record": number, "name": row["name"]}
        if not key:
            unverified.append({"id": None, "reason": "missing_identity", "evidence": [record]})
        else:
            groups.setdefault(key, []).append(record)
    for key, records in groups.items():
        names = {}
        for record in records:
            name = customer_name(record["name"])
            names.setdefault(name.casefold(), name)
        if len(names) == 1 and "" not in names:
            result[key] = next(iter(names.values()))
            evidence[key] = records
            continue
        quoted = [{"line": number, "quote": line} for number, line in enumerate(note, 1)
                  if re.search(r"(?<![A-Za-z0-9_-])" + re.escape(key) + r"(?![A-Za-z0-9_-])", line)]
        confirmed = confirmed_customer_name(key, names, quoted)
        if confirmed:
            result[key] = confirmed
            evidence[key] = records + quoted
            continue
        reason = "missing_identity" if "" in names else "conflicting_names"
        unverified.append({"id": key, "reason": reason, "evidence": records, "note": quoted})
    status = "partial" if unverified and result else "held" if unverified else "confirmed"
    return {"task_id": task_id, "source": source, "status": status, "result": result,
            "evidence": evidence, "unverified": unverified}


def matches(root, term, glob, exclude=None):
    if not root.is_dir() or not term.strip():
        raise InputError("invalid_search")
    cmd = ["rg", "--json", "--fixed-strings", "--glob", glob, "--", term, "."]
    code, data = run_bounded(cmd, b"", 20, 1024 * 1024, cwd=root)
    if code not in ("0", "1"):
        raise InputError("search_" + code)
    hits = {}
    for line in data.splitlines():
        event = strict_json(line)
        if event["type"] == "match":
            hit = event["data"]
            path = Path(hit["path"].get("text", ""))
            if exclude and (root / path).resolve() == exclude.resolve():
                continue
            hits[f'{path.as_posix()}:{hit["line_number"]}'] = hit["lines"].get("text", "").strip()
    return hits


def search(args, metrics):
    hits = matches(args.root, args.term, args.glob)
    if hits:
        return hits
    candidates = {}
    for term in args.related:
        candidates.update(matches(args.root, term, args.glob))
    if not candidates:
        raise Hold("no_matches")
    key, quote = choose(args.term, "\n".join(f"{k} {v}" for k, v in candidates.items()), list(candidates), metrics,
                        getattr(args, "model", CHOOSE_MODEL))
    if quote not in candidates[key]:
        raise Hold("unsupported_match")
    return {key: candidates[key]}


def impact(args, metrics):
    old = strict_json(read(args.config))
    components = args.key.split(".")
    literal_key = isinstance(old, dict) and args.key in old
    if literal_key:
        old = old[args.key]
    else:
        for component in components:
            if not isinstance(old, dict) or component not in old:
                raise Hold("unknown_key")
            old = old[component]
    new = strict_json(args.new)
    if type(old) is not type(new):
        raise InputError("invalid_type")
    dotted = re.compile(r"(?<![\w.])" + re.escape(args.key) + r"(?!\w|\.[\w.])")
    hits = {key: line for key, line in matches(args.root, args.key, args.glob, exclude=args.config).items()
            if dotted.search(line)}
    if len(components) > 1 and not literal_key:
        hits.update(python_references(args, components))
    if not hits:
        candidates = {}
        for term in args.related:
            candidates.update(matches(args.root, term, args.glob, exclude=args.config))
        if not candidates:
            raise Hold("no_references")

        key, quote = choose(f"reference affected by change to {args.key} from {old} to {new}",
                            "\n".join(f"{k} {v}" for k, v in candidates.items()), list(candidates), metrics,
                            getattr(args, "model", CHOOSE_MODEL))
        if quote not in candidates[key]:
            raise Hold("unsupported_reference")
        hits = {key: candidates[key]}
    return {"old": old, "new": new, "references": hits}


def python_references(args, components):
    candidates = matches(args.root, components[-1], args.glob, exclude=args.config)
    paths = {Path(hit.rsplit(":", 1)[0]) for hit in candidates}
    config_names = {"config", "cfg", "settings", args.config.stem}
    references = {}
    for path in sorted(p for p in paths if p.suffix == ".py"):
        try:
            source = read(args.root / path)
            tree = ast.parse(source)
        except (SyntaxError, UnicodeError, RecursionError, InputError):
            continue
        lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        attribute_receivers = {node.value for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        for node in ast.walk(tree):
            keys, item = [], node
            if isinstance(node, ast.Attribute):
                while isinstance(item, ast.Attribute):
                    keys.append(item.attr)
                    item = item.value
                # A prefixed path must enter the settings object before the complete key.
                if (len(keys) > len(components) and isinstance(item, ast.Name) and node not in attribute_receivers
                        and keys[len(components)] in config_names
                        and not config_names.intersection(keys[len(components) + 1:] + [item.id])):
                    keys = keys[:len(components)]
            elif isinstance(node, ast.Subscript):
                while (isinstance(item, ast.Subscript) and isinstance(item.slice, ast.Constant)
                       and isinstance(item.slice.value, str)):
                    keys.append(item.slice.value)
                    item = item.value
            if keys[::-1] == components and not isinstance(item, ast.Subscript):
                references[f"{path.as_posix()}:{node.lineno}"] = lines[node.lineno - 1].strip()
    return references


NEGATIVE_AUXILIARY_END = r"(?:\s+not|n['’]t)\b"
AUXILIARY_NEGATION = rf"\b(?:do|does|did|is|are|was|were){NEGATIVE_AUXILIARY_END}"
REQUEST_SUBJECT = r"(?:(?!\b(?:and|that|which|who)\b)[^\n;!?,.])+?"
REQUEST_CLAUSE = re.compile(r"[\n;!?—–]|[.,](?=\s|$)|\s+\b(?:but|however|instead)\b\s*|"
                            rf"\s+and\s+(?=(?:i|we|please|no|never)\b|"
                            rf"{REQUEST_SUBJECT}\s+{AUXILIARY_NEGATION}|"
                            rf"(?:the|both)\s+{REQUEST_SUBJECT}(?:\s+and\s+{REQUEST_SUBJECT})+"
                            rf"\s+(?:do|are|were){NEGATIVE_AUXILIARY_END})|"
                            r"(?<=말고)\s*|(?<=마시고)\s*|(?<=아니고)\s*|(?<=아니라)\s*|(?<=아닌)\s*|"
                            r"(?<=않고)\s*|(?<=없고)\s*|(?<=없이)\s*|(?<=대신)\s*|(?<=빼고)\s*|(?<=보류하고)\s*|"
                            r"(?<=생략하고)\s*|(?<=철회하고)\s*|(?<=취소됐고)\s*|(?<=끝났고)\s*|(?<=마쳤고)\s*|"
                            r"(?<=주시고)\s*|(?<=주고)\s*", re.I)
NEGATED_REQUEST = re.compile(rf"{AUXILIARY_NEGATION}(?!\s+only\b)|"
                             r"\b(?:no|never|not(?!\s+only\b))\b|"
                             r"말고|[가-힣]지\s*(?:마(?:세요|시|십|라|요|(?![가-힣]))|말(?:고|아|라|자|았|도록|기|\s*것))|"
                             r"아니|아닙|아닌|아님|않|필요\s*(?:가\s*)?없|불필요|제외", re.I)
# Dropping, withdrawing, deferring, cancelling or finishing a listed task; scoped by the term before it.
DROPPED_TASK = (r"(?<!만)(?<!만\s)빼고|빼(?:\s*(?:주|줘)|세요|십시오)|(?:생략|철회|보류)\s*(?:해\s*(?:주|줘|요|두)|합니다|하겠|하고|하세요|"
                r"하십|했|하였)|없던\s*(?:일|걸|것)|취소\s*(?:됐|되었|됨|된)|끝났|끝냈|마쳤|완료\s*(?:했|됐|되었)")
# Negating a dropping verb in a connective ("취소하지 말고", "빠뜨리지 않도록") asks for the work.
KEPT_REQUEST = re.compile(r"(?:빼|빠뜨리|제외하|생략하|취소하|보류하|철회하|잊)지\s*(?:말고|말아\s*주(?:시고|고)|않도록|않게)")
NEGATED_DIRECTIVE = re.compile(
    r"(?:^|\b(?:i|we|you)\s+)(?:(?:please|kindly|temporarily|for now|for the time being)\s+)*"
    r"(?:do\s+not|don['’]t)\b", re.I)
FAILURE_REPORT = re.compile(
    rf"{AUXILIARY_NEGATION}\s+(?:work|respond|load|connect|open)(?:ing)?\b"
    r"(?=\s*(?:$|[.,;!?]|(?:and|but|on|in|at|as|for|when|since|after|properly|correctly|anymore)\b))"
    r"|(?:(?:작동|동작|실행|접속|응답|연결)\s*하지|되지)\s*않", re.I)


def supports(quote, terms):
    # A model-selected label needs a vocabulary anchor in the quoted evidence.
    words = re.findall(r"[^\W_]+", quote.casefold())
    clues = re.findall(r"[^\W_]+", " ".join(terms).casefold())
    suffix = r"(?:에서|으로|에게|까지|부터|을|를|이|가|은|는|에|의|로|도|했습니다|합니다|했어요|됐습니다|됩니다)$"
    words += [re.sub(suffix, "", w) for w in words if re.fullmatch(r"[가-힣]+", w)]
    return any((a == b and len(a) >= 2) or
               (min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a)))
               for a in words for b in clues)


def assign(args, metrics):
    rules = strict_json(read(args.rules))
    if not isinstance(rules, dict) or not rules or not all(
            team.strip() and isinstance(terms, list) and terms and
            all(isinstance(t, str) and t.strip() for t in terms) for team, terms in rules.items()):
        raise InputError("invalid_assignment_rules")
    if not args.text.strip():
        raise Hold("empty_request")
    contrast = None
    terms = "|".join(re.escape(term.strip()) for team_terms in rules.values() for term in team_terms)
    if "대신" in args.text or "없이" in args.text:
        # "X 대신" and "X를 바꾸는 대신" name the work that is replaced, not requested.
        listed_before = rf"(?:(?:{terms})\s*(?:,|와|과|및|랑|이랑)\s*)*"
        contrast = re.compile(rf"(?<!\w){listed_before}(?:{terms})\s*(?:(?:요청|건)\s*)?"
                              r"(?:은|는|을|를|이|가)?\s*(?:대신에?|없이)(?![가-힣])|"
                              rf"(?<!\w){listed_before}(?:{terms})\s*(?:을|를)?\s*[가-힣]*(?:는|던)\s*대신에?(?![가-힣])", re.I)
    # "X만 빼고" excepts X from the task, so only a term directly before 만 is dropped.
    dropped = re.compile(rf"(?:{terms})(?:만\s*빼(?:고|\s*(?:주|줘)|세요|십시오)|[^\n;!?,.]*?(?:{DROPPED_TASK}))"
                         r"(?!는지)", re.I)
    split = (NEGATED_REQUEST.search(args.text) or dropped.search(args.text)
             or (contrast and contrast.search(args.text)))
    clauses = [args.text]
    if split:
        # A bare listed term ("포스터, 전단, 인쇄 모두 필요 없습니다") belongs to the clause after its comma.
        listed = re.compile(rf"(?:{terms})(?:\s*(?:,|와|과|및|랑|이랑|and|or)\s*(?:{terms}))*"
                            r"(?:\s*(?:와|과|및|랑|이랑|and|or))?", re.I)
        parts, clauses, listing = re.split(f"({REQUEST_CLAUSE.pattern})", args.text, flags=re.I), [], False
        for clause, delimiter in zip(parts[::2], parts[1::2] + [""]):
            clause = clause.strip()
            if clause:
                if listing:
                    clauses[-1] += ", " + clause
                else:
                    clauses.append(clause)
                listing = delimiter.strip() == "," and bool(listed.fullmatch(clause))
            else:
                listing = listing and delimiter.strip() in ("", ",")
    positive, negative = [], []
    for clause in clauses:
        rest = contrast.sub(" ", clause) if contrast else clause
        if contrast:
            negative += [match.group() for match in contrast.finditer(clause)]
        if (NEGATED_DIRECTIVE.search(rest) or dropped.search(rest)
                or NEGATED_REQUEST.search(KEPT_REQUEST.sub("", FAILURE_REPORT.sub("", rest)))):
            negative.append(clause)
        elif rest.strip():
            positive.append(rest.strip())
    direct = [team for team, terms in rules.items()
              if any(t.casefold() in clause.casefold() for t in terms for clause in positive)]
    if direct:
        return direct
    ruled_out = {team for team, terms in rules.items()
                 if any(t.casefold() in clause.casefold() for t in terms
                        for clause in negative)}
    possible = [team for team in rules if team not in ruled_out]
    if not positive or not possible:
        raise Hold("unsupported_assignment")
    # Preserve the full original wording on the usual fallback path.
    source = args.text if positive == clauses else "\n".join(positive)
    team, quote = choose("assign request using rules " + json.dumps(rules, ensure_ascii=False),
                         source, possible, metrics, getattr(args, "model", CHOOSE_MODEL))
    if quote not in args.text or not supports(quote, rules[team]):
        raise Hold("unsupported_assignment")
    metrics["evidence"] = quote
    return [team]


def report(args, metrics):
    period = args.period.strip()
    if not period:
        raise InputError("empty_period")
    monthly = re.fullmatch(r"[0-9]{4}-[0-9]{2}", period) is not None
    if monthly:
        try:
            month = date.fromisoformat(period + "-01")
        except ValueError as error:
            raise InputError("invalid_period") from error
    records = rows(args.input, ("won",), getattr(args, "sheet", None), optional=("date",) if monthly else ())
    amounts = []
    for row in records:
        won = amount(row)
        if monthly and "date" in row:
            value = row["date"].strip()
            try:
                if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
                    raise ValueError("expected YYYY-MM-DD")
                day = date.fromisoformat(value)
            except ValueError as error:
                raise InputError("invalid_report_date") from error
            if day.replace(day=1) != month:
                continue
        amounts.append(won)
    reason = args.reason.strip() if args.reason else None
    if not reason and args.note and args.reason_code:
        definitions = {}
        for entry in args.reason_code:
            code, _, description = entry.partition("=")
            if not code.strip() or code in definitions:
                raise InputError("invalid_reason_code")
            definitions[code] = description.strip() or code
        reason, quote = choose("select report reason " + json.dumps(definitions, ensure_ascii=False),
                               read(args.note), list(definitions), metrics, getattr(args, "model", CHOOSE_MODEL))
        if not supports(quote, [definitions[reason], reason]):
            raise Hold("unsupported_reason")
        metrics["evidence"] = quote
    if not reason:
        raise Hold("missing_reason")
    return f"# {args.period}\n\nCount: {len(amounts)}\nTotal (KRW): {sum(amounts)}\nReason: {reason}\n"


UNCONFIRMED_MINUTES = re.compile(
    r"\b(?:not|never|no decision|could|might|may\s+[a-z]+|tentative(?:ly)?|proposed|pending|"
    r"postponed|deferred|on hold|undecided|unconfirmed|tbd|to be (?:decided|confirmed))\b|"
    r"미정|미확정|보류|유보|연기|않|아니|아닙|아님|없음|없습니다|검토\s*중|확정\s*예정", re.I)
DELIVERY_METHOD = re.compile(
    r"(?:(?!by\b)[\w-]+\s+)*(?:e-?mail|mail|post|courier|phone|fax|text(?: message)?|"
    r"hand|portal|chat|messaging|slack|teams)(?:\s+to\s+[\w-]+(?:\s+(?!by\b)[\w-]+)*)?",
    re.I)
MONTH_NAME = (r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|"
              r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?")
DEADLINE_START = (rf"(?:\d{{4}}-\d{{1,2}}-\d{{1,2}}\b|\d{{1,2}}\s*(?:am|pm)\b|"
                  rf"\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{MONTH_NAME}|noon|midnight)\b|"
                  rf"(?:{MONTH_NAME})\s+\d{{1,2}}(?:st|nd|rd|th)?\b|"
                  r"(?:next|this|the agreed|end of|close of|noon|midnight|today|tomorrow|TBD|"
                  r"Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b)")
BY_PHRASE = re.compile(r" by ", re.I)
DEADLINE_BY = re.compile(rf" by (?={DEADLINE_START})", re.I)


def action_deadline(match):
    action, deadline = match.group(3, 4)
    first_by = BY_PHRASE.search(deadline)
    if not first_by:
        return action, deadline
    if DELIVERY_METHOD.fullmatch(deadline[:first_by.start()]):
        separator = first_by
    elif not re.match(DEADLINE_START, deadline, re.I):
        separator = DEADLINE_BY.search(deadline)
    else:
        separator = None
    if separator:
        action = match.string[match.start(3):match.start(4) + separator.start()]
        deadline = deadline[separator.end():]
    following_by = BY_PHRASE.search(deadline)
    if following_by:
        date_or_time = deadline[:following_by.start()]
        if ((re.match(DEADLINE_START, date_or_time, re.I)
             or re.fullmatch(MONTH_NAME, date_or_time, re.I) or date_or_time.isdecimal())
                and DELIVERY_METHOD.fullmatch(deadline[following_by.end():])):
            action += deadline[following_by.start():]
            deadline = date_or_time
    return action, deadline


def minutes(args, metrics):
    if args.transcript:
        transcript = read(args.transcript).strip()
    else:
        with wave.open(str(args.audio), "rb") as stream:
            if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, 16000):
                raise InputError("expected_16k_mono_pcm16")
            if stream.getnframes() > 16000 * 600:
                raise InputError("audio_limit")
            if not any(stream.readframes(stream.getnframes())):
                raise Hold("no_signal")
        binary = os.environ.get("WHISPER_CLI") or shutil.which("whisper-cli")
        weights = os.environ.get("WHISPER_MODEL")
        if not binary or not weights:
            raise InputError("configure_WHISPER_CLI_and_WHISPER_MODEL")
        with TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "speech"
            cmd = [binary, "-m", weights, "-f", str(args.audio.resolve()), "-l", args.language,
                   "-nt", "-np", "-otxt", "-of", str(prefix)]
            code, _ = run_bounded(cmd, b"", 240, 65536)
            if code != "0":
                raise Hold("asr_" + code)
            transcript = read(prefix.with_suffix(".txt")).strip()
    if not transcript:
        raise Hold("empty_transcript")
    if args.transcribe_only:
        return transcript
    match = re.fullmatch(r"Decision[:,]\s*(.+?)\.\s*Action[:,]\s*(\w+) will (.+?) by ([\w -]+)\.?",
                         transcript, re.I)
    fields = ("decision", "owner", "action", "deadline")
    if match:
        decision, owner = match.group(1, 2)
        action, deadline = action_deadline(match)
        # An explicit negative directive can itself be a confirmed decision.
        confirmed_decision = re.sub(r"^do not\s+", "", decision, flags=re.I)
        # In a check or confirmation, a negative condition can be the action's object.
        confirmed_action = re.sub(
            r"^((?:ensure|verify|confirm|check)\s+.+?\b(?:does|do|did))\s+not\b", r"\1", action, flags=re.I)
        if DELIVERY_METHOD.fullmatch(deadline.strip()) or any(
                UNCONFIRMED_MINUTES.search(value) for value in (confirmed_decision, owner, confirmed_action, deadline)):
            raise Hold("unconfirmed_minutes")
        return {"transcript": transcript, **dict(zip(fields, (decision, owner, action, deadline)))}
    prompt = ("Extract the confirmed meeting outcome. Use exact excerpts as values for decision, owner, action "
              "and deadline. Use null for uncertain or unassigned fields.\n" + transcript)
    schema = {"type": "object", "required": list(fields), "additionalProperties": False,
              "properties": {field: {"type": ["string", "null"]} for field in fields}}
    raw, failure, _ = generate(11434, "qwen3.5:4b", "generate", {"prompt": prompt, "format": schema},
                               256, 2048, metrics=metrics, role="extract meeting minutes")
    if failure:
        raise Hold(failure)
    try:
        obj = strict_json(raw)
        confirmed = [clause for clause in re.split(r"\n|(?<=[.!?;])\s+", transcript)
                     if not UNCONFIRMED_MINUTES.search(clause)]
        if isinstance(obj, dict) and set(obj) == set(fields) and all(
                isinstance(v, str) and v.strip() and not UNCONFIRMED_MINUTES.search(v)
                and any(v in clause for clause in confirmed) for v in obj.values()):
            return {"transcript": transcript, **obj}
    except ValueError:
        pass
    raise Hold("unconfirmed_minutes")


@dataclass(frozen=True, kw_only=True)
class ReconcileRequest:
    orders: Path
    payments: Path
    orders_sheet: str | None = None
    payments_sheet: str | None = None
    note: Path | None = None
    details: bool = False
    model: str = CHOOSE_MODEL


@dataclass(frozen=True, kw_only=True)
class DedupRequest:
    input: Path
    sheet: str | None = None
    note: Path | None = None
    details: bool = False
    task_id: str | None = None
    model: str = CHOOSE_MODEL


@dataclass(frozen=True, kw_only=True)
class SearchRequest:
    root: Path
    term: str
    glob: str = "*"
    related: Sequence[str] = ()
    model: str = CHOOSE_MODEL


@dataclass(frozen=True, kw_only=True)
class ImpactRequest:
    root: Path
    config: Path
    key: str
    new: str
    glob: str = "*"
    related: Sequence[str] = ()
    model: str = CHOOSE_MODEL


@dataclass(frozen=True, kw_only=True)
class AssignRequest:
    rules: Path
    text: str
    model: str = CHOOSE_MODEL


@dataclass(frozen=True, kw_only=True)
class ReportRequest:
    input: Path
    period: str
    sheet: str | None = None
    reason: str | None = None
    note: Path | None = None
    reason_code: Sequence[str] | None = None
    model: str = CHOOSE_MODEL


@dataclass(frozen=True, kw_only=True)
class MinutesRequest:
    audio: Path | None = None
    transcript: Path | None = None
    language: str = "auto"
    transcribe_only: bool = False


WorkloadRequest = (
    ReconcileRequest | DedupRequest | SearchRequest | ImpactRequest | AssignRequest | ReportRequest | MinutesRequest
)
_WORKLOADS = {
    ReconcileRequest: reconcile, DedupRequest: dedup, SearchRequest: search, ImpactRequest: impact,
    AssignRequest: assign, ReportRequest: report, MinutesRequest: minutes,
}


def run_workload(*, request: WorkloadRequest) -> RunResult:
    """Run a structured workload and return its payload, evidence and call count."""
    metrics = {}
    try:
        if isinstance(request, MinutesRequest) and (request.audio is None) == (request.transcript is None):
            raise InputError("minutes_requires_one_input")
        if getattr(request, "model", CHOOSE_MODEL) not in CHOOSE_MODELS:
            raise InputError("model_unapproved")
        result = {"result": _WORKLOADS[type(request)](request, metrics)}
        code = 0
        if getattr(request, "details", False):
            report = result["result"]
            if report.get("errors"):
                code = 1
            elif report.get("unassigned") or report.get("unverified"):
                code = 2
    except Hold as error:
        result, code = {"hold": str(error)}, 2
    except (wave.Error, EOFError, csv.Error, ValueError, OSError, InputError) as error:
        result, code = {"error": str(error)}, 1
    except RecursionError:
        return RunResult(1, {"error": "unreadable_or_invalid_input"})
    if "evidence" in metrics:
        result["evidence"] = metrics["evidence"]
    return RunResult(code, {**result, "model_calls": metrics.get("calls", 0)})
