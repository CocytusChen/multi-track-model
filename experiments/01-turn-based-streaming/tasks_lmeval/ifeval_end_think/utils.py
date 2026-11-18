# IFEval scoring of lm-eval (imported, not copied); only the [wait] text is removed first.
# The literal "[wait]" reply text (tx4w models onwards) is stripped before scoring, so a reply that is only "[wait]"
# scores as empty. Models that never write "[wait]" score as without the strip.
from lm_eval.tasks.ifeval.utils import agg_inst_level_acc  # noqa: F401
from lm_eval.tasks.ifeval.utils import process_results as _process_results

WAIT = "[wait]"


def process_results(doc, results):
    return _process_results(doc, [r.replace(WAIT, "").strip() for r in results])
