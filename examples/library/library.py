"""Fixed state and event handling around the generated loan transition."""

from copy import deepcopy


class Library:
    def __init__(self, snapshot=None):
        self._state = {"books": {}, "events": {}} if snapshot is None else deepcopy(snapshot)

    def snapshot(self):
        return deepcopy(self._state)

    def apply(self, event_id, action, book, member):
        identity = [action, book, member]
        events = self._state["events"]
        if event_id in events:
            prior, result = events[event_id]
            return result if prior == identity else "conflict"

        books = self._state["books"]
        record = books.get(book, {"borrower": None, "queue": []})
        if action == "reserve":
            result = reserve(record, member)
            if result != "already_requested":
                books[book] = record
        elif action == "borrow":
            from loan_borrow import borrow

            candidate_record = deepcopy(record)
            result = borrow(candidate_record, member)
            if result == "borrowed":
                books[book] = candidate_record
            elif result != "unavailable":
                raise ValueError("borrow returned an invalid result")
            elif candidate_record != record:
                raise ValueError("borrow changed record on rejection")
        elif action == "return":
            result = give_back(record, member)
        else:
            result = "invalid_action"
        events[event_id] = [identity, result]
        return result


def reserve(record, member):
    queue = record["queue"]
    if record["borrower"] == member or member in queue:
        return "already_requested"
    queue.append(member)
    return "reserved" if record["borrower"] is None and len(queue) == 1 else "queued"


def give_back(record, member):
    if record["borrower"] != member:
        return "not_borrower"
    record["borrower"] = None
    return "returned"
