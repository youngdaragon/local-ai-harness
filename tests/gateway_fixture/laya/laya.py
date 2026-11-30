"""Offline test double for transport contract tests with synthetic backends."""

class Router:
    def __init__(self, device):
        pass

    def predict(self, state, questions, model):
        worker = next(iter(questions["worker"]["criteria"]))
        return {"answers": {"worker": {"choice": worker, "answer_confidence": 0.95}}}
