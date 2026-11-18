"""Prompts shared by the data builders, SFT data, RL episodes and evals (torch-free).

BASE            the base model: TURNSTREAM_BASE_MODEL, default Qwen/Qwen3-1.7B at a pinned hub revision
                (turnstream.paths.base_model / revision)
SYSTEM_PROMPT   the plain system prompt ("default")
gsm8k_user(q)   the user message for a GSM8K problem when the frozen base model computes a target answer (a_tgt,
                turnstream.data.cf.fill tgt): the problem followed by an answer-format request (a final number in \\boxed{}).
                The wording is our own. The a_tgt values used by this round ship precomputed in the CF group data,
                so this prompt is needed only to regenerate them (regenerated values can differ).
LIVEMIND_SYS*, DEFAULT_SYS_*   generation and rendering instructions (L2s-t, tx4w, Stage B pause prompts)
SYS_NAMES, sys_prompt(name)    the system-prompt registry used by every eval and RL run (prompt matching between
                               training data, RL episodes and evals)
"""

from turnstream.paths import base_model

BASE = base_model()
SYSTEM_PROMPT = "You are a helpful assistant."

GSM8K_FORMAT = ("Solve this step by step. At the end, put the final result, a single number (an integer or a "
                "decimal, no units), inside \\boxed{}.")


def gsm8k_user(question: str) -> str:
    """User message for a GSM8K problem (a_tgt generation): the problem, a blank line, the answer-format request."""
    return question.strip() + "\n\n" + GSM8K_FORMAT + "\n"


LIVEMIND_SYS = (
    "You are a helpful assistant. The user's message arrives in parts, one sentence at a time, and more may follow "
    "until a part ends with [end of input]. After each part, think about what you can already prepare: work out "
    "intermediate results, and when something depends on text you have not received yet, prepare it conditionally "
    "(\"if it asks for X, then ...\"). In your reply, state only what follows from the text you have received so "
    "far, and never assume the rest; if nothing can be said yet, leave the reply empty and wait for the next part. "
    "After [end of input], give the complete solution and the final answer.")


LIVEMIND_SYS_T = (
    "You are a helpful assistant. The user's message arrives in parts, one sentence at a time, and more may follow "
    "until a part ends with [end of input]. Until then, only think: prepare what you can, work out intermediate "
    "results, and when something depends on text you have not received yet, prepare it conditionally (\"if it asks "
    "for X, then ...\"). Reply only after [end of input], with the complete solution and the final answer.")


# L2s-tx4w: silent rounds reply with the literal WAIT_TEXT instead of an empty reply, so "nothing after the think"
# no longer means "wait" in the training data. LIVEMIND_SYS_TW: livemind_t with the [wait] reply named.
WAIT_TEXT = "[wait]"
LIVEMIND_SYS_TW = LIVEMIND_SYS_T.replace("Reply only after [end of input]",
                                         "Until then, reply only [wait]. Reply in full only after [end of input]")
DEFAULT_SYS_W = "You are a helpful assistant. If the input is not complete yet, reply [wait]."
# Stage B (pauses instead of the end mark; docs/method.md): the [wait] prompts without [end of input]
LIVEMIND_SYS_TP = (
    "You are a helpful assistant. The user's message arrives in parts, one sentence at a time, and each [pause] is a "
    "short moment of silence; more may follow after a pause. While the message is not complete, only think: prepare "
    "what you can, work out intermediate results, and when something depends on text you have not received yet, "
    "prepare it conditionally (\"if it asks for X, then ...\"). Until then, reply only [wait]. Once the message is "
    "complete and the user pauses, reply in full with the complete solution and the final answer; afterwards reply "
    "[wait] until the user writes again.")
DEFAULT_SYS_P = "You are a helpful assistant. Pauses come as [pause]. If the input is not complete yet, reply [wait]."

LIVEMIND_SYS_N = (
    "You are a helpful assistant. The user's message arrives in parts, one sentence at a time, and more may follow "
    "until a part ends with [end of input]. In your reply, state only what follows from the text you have received "
    "so far, and never assume the rest; if nothing can be said yet, leave the reply empty and wait for the next part. "
    "After [end of input], give the complete solution and the final answer.")
LIVEMIND_SYS_NF = LIVEMIND_SYS_N[:-1] + ', ending with "Final answer: \\boxed{...}".'  # L2s-n with the answer format


SYS_NAMES = ["default", "livemind", "livemind_t", "livemind_n", "livemind_nr", "livemind_nf", "livemind_tw", "default_w",
             "livemind_tp", "default_p"]


def sys_prompt(name: str) -> str:
    """default: the plain prompt of L0 / L1 data; livemind / livemind_t / livemind_n: the L2s / L2s-t / L2s-n
    generation instruction (livemind_nr: the L2s-n prompt; the caller sets spec["nr"] for the end-mark clause;
    livemind_nf: the clause in the system prompt, the L2s-nr robustness eval; livemind_tw / default_w: the L2s-tx4w
    prompts, which name the [wait] reply of silent rounds)."""
    if name == "default":
        return SYSTEM_PROMPT
    return {"livemind": LIVEMIND_SYS, "livemind_t": LIVEMIND_SYS_T, "livemind_n": LIVEMIND_SYS_N, "livemind_nr": LIVEMIND_SYS_N,
            "livemind_nf": LIVEMIND_SYS_NF, "livemind_tw": LIVEMIND_SYS_TW, "default_w": DEFAULT_SYS_W,
            "livemind_tp": LIVEMIND_SYS_TP, "default_p": DEFAULT_SYS_P}[name]
