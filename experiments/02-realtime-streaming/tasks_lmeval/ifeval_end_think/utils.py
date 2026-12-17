# IFEval scoring reused unchanged; only the prompt differs (ifeval_end.yaml).
# L2s-tx4w: the literal "[wait]" reply text is stripped before scoring, so a reply that is only
# "[wait]" scores as empty. No other cell writes "[wait]", so their scores are unchanged.
from lm_eval.tasks.ifeval.utils import agg_inst_level_acc  # noqa: F401
from lm_eval.tasks.ifeval.utils import process_results as _process_results

WAIT = "[wait]"


def process_results(doc, results):
    return _process_results(doc, [r.replace(WAIT, "").strip() for r in results])
