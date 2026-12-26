"""Log-likelihood multiple-choice scoring (lm-evaluation-harness style)."""

from typing import Dict, List

import torch
import torch.nn.functional as F


def _split_trailing_space(context: str, continuation: str):
    """Move trailing context whitespace onto the continuation (lm-eval)."""
    n = len(context) - len(context.rstrip())
    if n:
        continuation = context[-n:] + continuation
        context = context[:-n]
    return context, continuation


def encode_pair(tokenizer, context: str, continuation: str):
    context, continuation = _split_trailing_space(context, continuation)
    whole = tokenizer(context + continuation, add_special_tokens=True)["input_ids"]
    ctx = tokenizer(context, add_special_tokens=True)["input_ids"]
    cont = whole[len(ctx):]
    if len(cont) == 0:  # pathological merge across the boundary
        cont = tokenizer(continuation, add_special_tokens=False)["input_ids"]
        whole = ctx + cont
    return ctx, cont, whole


@torch.no_grad()
def score_choices(model, tokenizer, context: str, continuations: List[str],
                  max_length: int) -> Dict:
    device = next(model.parameters()).device
    pairs = [encode_pair(tokenizer, context, c) for c in continuations]
    conts = [p[1] for p in pairs]
    ctx_ids = pairs[0][0]

    single_token_shared = all(len(c) == 1 for c in conts) and all(p[0] == ctx_ids for p in pairs)

    if single_token_shared:
        inp = ctx_ids[-max_length:]
        x = torch.tensor([inp], device=device)
        logits = model(input_ids=x, attention_mask=torch.ones_like(x)).logits[0, -1].float()
        logp = F.log_softmax(logits, dim=-1)
        lls = [float(logp[c[0]]) for c in conts]
        greedy = [bool(int(torch.argmax(logp)) == c[0]) for c in conts]
        tokens_processed = len(inp)
        n_forward = 1
    else:
        seqs, cont_lens = [], []
        for ctx, cont, whole in pairs:
            seq = (ctx + cont)[-(max_length + 1):][:-1]  # inputs; targets are shifted by one
            seqs.append(seq)
            cont_lens.append(len(cont))
        L = max(len(s) for s in seqs)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        x = torch.full((len(seqs), L), pad, dtype=torch.long, device=device)
        att = torch.zeros((len(seqs), L), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):  # right padding
            x[i, : len(s)] = torch.tensor(s, device=device)
            att[i, : len(s)] = 1
        logits = model(input_ids=x, attention_mask=att).logits
        lls, greedy = [], []
        for i, (s, (ctx, cont, whole)) in enumerate(zip(seqs, pairs)):
            n = cont_lens[i]
            # logits at positions len(s)-n ..
            lg = logits[i, len(s) - n: len(s)].float()
            lp = F.log_softmax(lg, dim=-1)
            tgt = torch.tensor(cont, device=device)
            lls.append(float(lp.gather(1, tgt[:, None]).sum()))
            greedy.append(bool((lp.argmax(-1) == tgt).all()))
        tokens_processed = int(att.sum())
        n_forward = 1

    byte_lens = [len(c.encode("utf-8")) for c in continuations]
    tok_lens = [len(c) for c in conts]
    pred = max(range(len(lls)), key=lambda i: lls[i])
    pred_norm = max(range(len(lls)), key=lambda i: lls[i] / max(byte_lens[i], 1))
    return {
        "loglik": lls,
        "is_greedy": greedy,
        "cont_tokens": tok_lens,
        "cont_bytes": byte_lens,
        "pred": pred,
        "pred_norm": pred_norm,
        "context_tokens": len(ctx_ids),
        "tokens_processed": tokens_processed,
        "n_forward": n_forward,
    }
