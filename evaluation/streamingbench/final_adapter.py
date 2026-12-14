"""StreamingBench answer policy at the question timestamp.

The streaming loop requests START only after it has exhausted the available
frames without a valid choice. Keep the predicted sensing token and prevent
immediate termination after START. The model still selects the answer.
"""
import torch
import ovo_adapter


class FinalRules(ovo_adapter.StreamRules):
    def __init__(self, prompt_len, ids, forced, stop_ids):
        super().__init__(prompt_len, ids, forced)
        self.stop_ids = tuple(stop_ids)

    def __call__(self, input_ids, scores):
        step = input_ids.shape[1] - self.prompt_len
        if step == 2:
            new = torch.full_like(scores, float("-inf"))
            new[:, [self.ids[ovo_adapter.START]]] = 0.0
            return new
        if step == 3:
            scores = scores.clone()
            scores[:, list(self.stop_ids)] = float("-inf")
            return scores
        return super().__call__(input_ids, scores)


class StreamingBenchModel(ovo_adapter.EvalStreamODA):
    def _stream_rules(self, prompt_len, forced_sense, forced_tag):
        if forced_tag == ovo_adapter.START:
            return FinalRules(prompt_len, self.ids, forced_sense, self.stop_ids)
        return super()._stream_rules(prompt_len, forced_sense, forced_tag)
