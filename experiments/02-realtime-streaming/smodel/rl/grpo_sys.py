"""System prompts of the cold starts (prompt matching between training data, RL episodes and evals); torch-free."""

from smodel.selfdistill import SYSTEM_PROMPT


SYS_NAMES = ["default", "livemind", "livemind_t", "livemind_n", "livemind_nr", "livemind_nf", "livemind_tw", "default_w",
             "livemind_tp", "default_p"]


def sys_prompt(name: str) -> str:
    """default: the plain prompt of L0 / L1 data; livemind / livemind_t / livemind_n: the L2s / L2s-t / L2s-n
    generation instruction (livemind_nr: the L2s-n prompt; the caller sets spec["nr"] for the end-mark clause;
    livemind_nf: the clause in the system prompt, the L2s-nr robustness eval; livemind_tw / default_w: the L2s-tx4w
    prompts, which name the [wait] reply of silent rounds)."""
    if name == "default":
        return SYSTEM_PROMPT
    from smodel.l2gen import (DEFAULT_SYS_P, DEFAULT_SYS_W, LIVEMIND_SYS, LIVEMIND_SYS_N, LIVEMIND_SYS_NF, LIVEMIND_SYS_T,
                              LIVEMIND_SYS_TP, LIVEMIND_SYS_TW)
    return {"livemind": LIVEMIND_SYS, "livemind_t": LIVEMIND_SYS_T, "livemind_n": LIVEMIND_SYS_N, "livemind_nr": LIVEMIND_SYS_N,
            "livemind_nf": LIVEMIND_SYS_NF, "livemind_tw": LIVEMIND_SYS_TW, "default_w": DEFAULT_SYS_W,
            "livemind_tp": LIVEMIND_SYS_TP, "default_p": DEFAULT_SYS_P}[name]
