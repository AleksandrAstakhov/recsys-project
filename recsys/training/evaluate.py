"""Full-ranking evaluation on GPU. Produces exact target ranks, top-K lists, post-hoc re-ranked lists and
per-item mean logits; metrics are then computed on CPU by recsys.metrics."""
import numpy as np
import torch

from recsys.data.sequences import eval_batches


@torch.no_grad()
def run_eval(model, es, cfg, counts, device, idx=None, posthoc_betas=(), topk=100, collect_logits=False):
    model.eval()
    k_post = cfg.eval.k
    log_pop = torch.log(torch.as_tensor(counts[1:], dtype=torch.float32, device=device) + 1.0)
    n_items = len(counts) - 1
    ranks, tops, post = [], [], {b: [] for b in posthoc_betas}
    logit_sum = torch.zeros(n_items, device=device, dtype=torch.float64)
    n_rows = 0
    for rows, x, y, hist in eval_batches(es, cfg.data.max_len, cfg.eval.batch_size, idx):
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=(torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16),
                            enabled=cfg.train.amp and device.type == "cuda"):
            h = model.last_hidden(x)
        scores = (h.float() @ model.item_weights[1:].float().T)          # (B, n_items), column j = item j+1
        if collect_logits:
            logit_sum += scores.double().sum(0)
        n_rows += len(rows)
        if cfg.eval.filter_seen:
            lens = np.array([len(hs) for hs in hist])
            if lens.sum():
                r_idx = torch.as_tensor(np.repeat(np.arange(len(hist)), lens), device=device)
                it = torch.as_tensor(np.concatenate(hist).astype(np.int64) - 1, device=device)
                keep = it != (y[r_idx] - 1)        # never mask the target itself (repeat consumption)
                scores[r_idx[keep], it[keep]] = float("-inf")
        tgt = scores.gather(1, (y - 1).unsqueeze(1))
        ranks.append((scores > tgt).sum(1).cpu())
        tops.append((scores.topk(topk, dim=1).indices + 1).cpu())
        for b in posthoc_betas:
            adj = scores - b * log_pop.unsqueeze(0)
            post[b].append((adj.topk(k_post, dim=1).indices + 1).cpu())
    out = {
        "ranks": torch.cat(ranks).numpy(),
        "topk": torch.cat(tops).numpy().astype(np.int32),
        "posthoc": {b: torch.cat(v).numpy().astype(np.int32) for b, v in post.items()},
    }
    if collect_logits:
        out["mean_logit"] = (logit_sum / max(n_rows, 1)).float().cpu().numpy()
    return out
