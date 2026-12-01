import os
import json
import time
import math
import random
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Running KGR Reproduction Suite on device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

OUT_DIR = "/home/yuzujr/.gemini/antigravity-cli/brain/0a411649-e5f5-403a-bd52-9c69cd495ab4/scratch/kgr_exp/results"
os.makedirs(OUT_DIR, exist_ok=True)

# ==============================================================================
# PART 1: STATIC KGR BENCHMARK ON OFFICIAL WN18RR (TransE vs DistMult vs RotatE)
# ==============================================================================
def load_wn18rr(data_dir):
    ent2id, rel2id = {}, {}
    with open(os.path.join(data_dir, "entities.dict")) as f:
        for line in f:
            idx, eid = line.strip().split("\t")
            ent2id[eid] = int(idx)
    with open(os.path.join(data_dir, "relations.dict")) as f:
        for line in f:
            idx, rid = line.strip().split("\t")
            rel2id[rid] = int(idx)
    id2rel = {v: k for k, v in rel2id.items()}
    id2ent = {v: k for k, v in ent2id.items()}

    def read_triples(fname):
        triples = []
        with open(os.path.join(data_dir, fname)) as f:
            for line in f:
                h, r, t = line.strip().split("\t")
                triples.append((ent2id[h], rel2id[r], ent2id[t]))
        return np.array(triples, dtype=np.int64)

    train = read_triples("train.txt")
    valid = read_triples("valid.txt")
    test = read_triples("test.txt")
    return len(ent2id), len(rel2id), train, valid, test, id2ent, id2rel


class StaticKGE(nn.Module):
    def __init__(self, num_ent, num_rel, model_type="RotatE", dim=256, gamma=6.0):
        super().__init__()
        self.num_ent = num_ent
        self.num_rel = num_rel
        self.model_type = model_type
        self.dim = dim
        self.gamma = gamma
        eps = 2.0
        emb_range = (gamma + eps) / dim

        if model_type == "RotatE":
            self.ent_emb = nn.Embedding(num_ent, dim * 2)
            self.rel_emb = nn.Embedding(num_rel, dim)
            nn.init.uniform_(self.ent_emb.weight, -emb_range, emb_range)
            nn.init.uniform_(self.rel_emb.weight, -emb_range, emb_range)
            self.phase_scale = emb_range / math.pi
        elif model_type == "TransE":
            self.ent_emb = nn.Embedding(num_ent, dim)
            self.rel_emb = nn.Embedding(num_rel, dim)
            nn.init.uniform_(self.ent_emb.weight, -emb_range, emb_range)
            nn.init.uniform_(self.rel_emb.weight, -emb_range, emb_range)
        elif model_type == "DistMult":
            self.ent_emb = nn.Embedding(num_ent, dim)
            self.rel_emb = nn.Embedding(num_rel, dim)
            nn.init.xavier_uniform_(self.ent_emb.weight)
            nn.init.xavier_uniform_(self.rel_emb.weight)

    def score_tail(self, h_idx, r_idx, cand_t=None):
        """
        h_idx: (B,), r_idx: (B,)
        cand_t: None -> score all entities (B, E); or (B, K) -> score K candidates (B, K)
        """
        if self.model_type == "TransE":
            h = self.ent_emb(h_idx).unsqueeze(1)  # (B, 1, D)
            r = self.rel_emb(r_idx).unsqueeze(1)  # (B, 1, D)
            t = self.ent_emb.weight.unsqueeze(0) if cand_t is None else self.ent_emb(cand_t)
            return self.gamma - torch.norm(h + r - t, p=1, dim=-1)

        elif self.model_type == "DistMult":
            h = self.ent_emb(h_idx) * self.rel_emb(r_idx)  # (B, D)
            if cand_t is None:
                return h @ self.ent_emb.weight.t()
            else:
                t = self.ent_emb(cand_t)  # (B, K, D)
                return (h.unsqueeze(1) * t).sum(dim=-1)

        elif self.model_type == "RotatE":
            h = self.ent_emb(h_idx)
            re_h, im_h = torch.chunk(h, 2, dim=-1)
            phase_r = self.rel_emb(r_idx) / self.phase_scale
            re_r, im_r = torch.cos(phase_r), torch.sin(phase_r)
            # h * r in complex plane
            re_hr = re_h * re_r - im_h * im_r  # (B, D)
            im_hr = re_h * im_r + im_h * re_r  # (B, D)
            if cand_t is None:
                re_t, im_t = torch.chunk(self.ent_emb.weight, 2, dim=-1)  # (E, D)
                # Chunked evaluation if needed to save VRAM
                diff_re = re_hr.unsqueeze(1) - re_t.unsqueeze(0)
                diff_im = im_hr.unsqueeze(1) - im_t.unsqueeze(0)
                dist = torch.sqrt(diff_re ** 2 + diff_im ** 2 + 1e-9).sum(dim=-1)
                return self.gamma - dist
            else:
                t = self.ent_emb(cand_t)
                re_t, im_t = torch.chunk(t, 2, dim=-1)
                diff_re = re_hr.unsqueeze(1) - re_t
                diff_im = im_hr.unsqueeze(1) - im_t
                dist = torch.sqrt(diff_re ** 2 + diff_im ** 2 + 1e-9).sum(dim=-1)
                return self.gamma - dist

    def score_head(self, r_idx, t_idx, cand_h=None):
        if self.model_type == "DistMult":
            return self.score_tail(t_idx, r_idx, cand_h)
        elif self.model_type == "TransE":
            t = self.ent_emb(t_idx).unsqueeze(1)
            r = self.rel_emb(r_idx).unsqueeze(1)
            h = self.ent_emb.weight.unsqueeze(0) if cand_h is None else self.ent_emb(cand_h)
            return self.gamma - torch.norm(h + r - t, p=1, dim=-1)
        elif self.model_type == "RotatE":
            t = self.ent_emb(t_idx)
            re_t, im_t = torch.chunk(t, 2, dim=-1)
            phase_r = self.rel_emb(r_idx) / self.phase_scale
            re_r, im_r = torch.cos(phase_r), torch.sin(phase_r)
            # h ≈ t * conj(r)
            re_tr = re_t * re_r + im_t * im_r
            im_tr = im_t * re_r - re_t * im_r
            if cand_h is None:
                re_h, im_h = torch.chunk(self.ent_emb.weight, 2, dim=-1)
                diff_re = re_h.unsqueeze(0) - re_tr.unsqueeze(1)
                diff_im = im_h.unsqueeze(0) - im_tr.unsqueeze(1)
                dist = torch.sqrt(diff_re ** 2 + diff_im ** 2 + 1e-9).sum(dim=-1)
                return self.gamma - dist
            else:
                h = self.ent_emb(cand_h)
                re_h, im_h = torch.chunk(h, 2, dim=-1)
                diff_re = re_h - re_tr.unsqueeze(1)
                diff_im = im_h - im_tr.unsqueeze(1)
                dist = torch.sqrt(diff_re ** 2 + diff_im ** 2 + 1e-9).sum(dim=-1)
                return self.gamma - dist


@torch.no_grad()
def evaluate_static(model, test_triples, all_triples, id2rel, batch_size=64):
    model.eval()
    hr2t = defaultdict(list)
    rt2h = defaultdict(list)
    for h, r, t in all_triples:
        hr2t[(int(h), int(r))].append(int(t))
        rt2h[(int(r), int(t))].append(int(h))

    ranks = []
    rel_ranks = defaultdict(list)

    n = len(test_triples)
    for start in range(0, n, batch_size):
        batch = test_triples[start:start + batch_size]
        h_b = torch.tensor(batch[:, 0], device=DEVICE)
        r_b = torch.tensor(batch[:, 1], device=DEVICE)
        t_b = torch.tensor(batch[:, 2], device=DEVICE)

        # Tail prediction
        scores_t = model.score_tail(h_b, r_b)  # (B, E)
        target_scores_t = scores_t[torch.arange(len(batch), device=DEVICE), t_b].clone()
        for i, (h, r, t) in enumerate(batch):
            filt = hr2t[(int(h), int(r))]
            scores_t[i, filt] = -1e9
            scores_t[i, int(t)] = target_scores_t[i]
        # Optimistic/realistic average rank to avoid zero-tie distortion
        greater = (scores_t > target_scores_t.unsqueeze(1)).float().sum(dim=1)
        equal = (scores_t == target_scores_t.unsqueeze(1)).float().sum(dim=1)
        rk_t = (greater + (equal + 1.0) / 2.0).cpu().numpy()

        # Head prediction
        scores_h = model.score_head(r_b, t_b)
        target_scores_h = scores_h[torch.arange(len(batch), device=DEVICE), h_b].clone()
        for i, (h, r, t) in enumerate(batch):
            filt = rt2h[(int(r), int(t))]
            scores_h[i, filt] = -1e9
            scores_h[i, int(h)] = target_scores_h[i]
        greater_h = (scores_h > target_scores_h.unsqueeze(1)).float().sum(dim=1)
        equal_h = (scores_h == target_scores_h.unsqueeze(1)).float().sum(dim=1)
        rk_h = (greater_h + (equal_h + 1.0) / 2.0).cpu().numpy()

        for i, (_, r, _) in enumerate(batch):
            ranks.extend([float(rk_t[i]), float(rk_h[i])])
            rel_ranks[id2rel[int(r)]].extend([float(rk_t[i]), float(rk_h[i])])

    def calc_metrics(r_list):
        arr = np.array(r_list)
        return {
            "MR": float(np.mean(arr)),
            "MRR": float(np.mean(1.0 / arr)),
            "Hits@1": float(np.mean(arr <= 1.0)),
            "Hits@3": float(np.mean(arr <= 3.0)),
            "Hits@10": float(np.mean(arr <= 10.0)),
            "Count": int(len(arr) // 2)
        }

    overall = calc_metrics(ranks)
    by_rel = {rel: calc_metrics(r_list) for rel, r_list in rel_ranks.items()}
    return overall, by_rel


def train_static_model(model_type, num_ent, num_rel, train, valid, test, id2rel,
                       dim=256, epochs=120, batch_size=1024, neg_size=128, lr=2e-3):
    t0 = time.time()
    model = StaticKGE(num_ent, num_rel, model_type=model_type, dim=dim, gamma=6.0).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_curve = []
    train_t = torch.tensor(train, dtype=torch.long, device=DEVICE)
    n_train = len(train)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=DEVICE)
        ep_loss = 0.0
        steps = 0
        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            batch = train_t[idx]
            B = len(batch)
            h, r, t = batch[:, 0], batch[:, 1], batch[:, 2]

            # Corrupt tail & head with self-adversarial negative sampling
            neg_t = torch.randint(0, num_ent, (B, neg_size), device=DEVICE)
            neg_h = torch.randint(0, num_ent, (B, neg_size), device=DEVICE)

            pos_score = model.score_tail(h, r, t.unsqueeze(1))  # (B, 1)
            neg_score_t = model.score_tail(h, r, neg_t)         # (B, K)
            neg_score_h = model.score_head(r, t, neg_h)         # (B, K)

            if model_type == "DistMult":
                # Regularized BCE / softplus + N3 reg
                loss_t = -F.logsigmoid(pos_score).mean() - (F.softmax(neg_score_t.detach(), dim=-1) * F.logsigmoid(-neg_score_t)).sum(dim=-1).mean()
                loss_h = -F.logsigmoid(pos_score).mean() - (F.softmax(neg_score_h.detach(), dim=-1) * F.logsigmoid(-neg_score_h)).sum(dim=-1).mean()
                reg = 1e-5 * (model.ent_emb(h).pow(3).abs().mean() + model.ent_emb(t).pow(3).abs().mean() + model.rel_emb(r).pow(3).abs().mean())
                loss = 0.5 * (loss_t + loss_h) + reg
            else:
                w_t = F.softmax(neg_score_t.detach() * 1.0, dim=-1)
                w_h = F.softmax(neg_score_h.detach() * 1.0, dim=-1)
                loss_t = -F.logsigmoid(pos_score).mean() - (w_t * F.logsigmoid(-neg_score_t)).sum(dim=-1).mean()
                loss_h = -F.logsigmoid(pos_score).mean() - (w_h * F.logsigmoid(-neg_score_h)).sum(dim=-1).mean()
                loss = 0.5 * (loss_t + loss_h)

            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item()
            steps += 1

        avg_loss = ep_loss / steps
        loss_curve.append({"epoch": ep, "loss": round(avg_loss, 5)})
        if ep in (1, 30, 60, 90, epochs):
            print(f"  [{model_type}] Epoch {ep:3d}/{epochs} | Loss={avg_loss:.4f} | Time={time.time()-t0:.1f}s")

    all_triples = np.vstack([train, valid, test])
    torch.cuda.empty_cache()
    overall, by_rel = evaluate_static(model, test, all_triples, id2rel, batch_size=16)
    elapsed = time.time() - t0
    print(f"  ==> [{model_type} TEST] MRR={overall['MRR']:.4f} | H@1={overall['Hits@1']:.4f} | H@3={overall['Hits@3']:.4f} | H@10={overall['Hits@10']:.4f} ({elapsed:.1f}s)")
    del model, opt, train_t
    torch.cuda.empty_cache()
    return {
        "model": model_type,
        "train_seconds": round(elapsed, 2),
        "loss_curve": loss_curve,
        "overall": overall,
        "by_relation": by_rel
    }


# ==============================================================================
# PART 2: TEMPORAL KGR BENCHMARK ON OFFICIAL ICEWS14
#         Comparing Interpolation vs Extrapolation across:
#         1) TTransE (Time-Vector Translational)
#         2) TNTComplEx (4th-Order Time-Vector Tensor Decomposition)
#         3) HistRecGCN (Recurrent + Historical Copy/Frequency Reasoning, RNN-based paradigm)
# ==============================================================================
def load_icews14(data_dir):
    with open(os.path.join(data_dir, "entity2id.json")) as f:
        ent2id = json.load(f)
    with open(os.path.join(data_dir, "relation2id.json")) as f:
        rel2id = json.load(f)
    with open(os.path.join(data_dir, "ts2id.json")) as f:
        ts2id = json.load(f)

    def read_quads(fname):
        quads = []
        with open(os.path.join(data_dir, fname)) as f:
            for line in f:
                h, r, t, ts = line.strip().split("\t")
                quads.append((ent2id[h], rel2id[r], ent2id[t], ts2id[ts]))
        return np.array(quads, dtype=np.int64)

    # Extrapolation split = official chronological split (train: day 0..261, valid: 262..313, test: 314..364)
    ext_train = read_quads("train.txt")
    ext_valid = read_quads("valid.txt")
    ext_test = read_quads("test.txt")

    # Interpolation split = same exact 90,730 quadruples, randomly split 70/15/15 across ALL 365 timestamps
    all_quads = np.vstack([ext_train, ext_valid, ext_test])
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(all_quads))
    n_tr = len(ext_train)
    n_va = len(ext_valid)
    int_train = all_quads[perm[:n_tr]]
    int_valid = all_quads[perm[n_tr:n_tr + n_va]]
    int_test = all_quads[perm[n_tr + n_va:]]

    id2ent = {v: k for k, v in ent2id.items()}
    id2rel = {v: k for k, v in rel2id.items()}
    id2ts = {v: k for k, v in ts2id.items()}
    return len(ent2id), len(rel2id), len(ts2id), (int_train, int_valid, int_test), (ext_train, ext_valid, ext_test), id2ent, id2rel, id2ts


class TemporalKGE(nn.Module):
    def __init__(self, num_ent, num_rel, num_ts, model_type="TNTComplEx", dim=200):
        super().__init__()
        self.num_ent = num_ent
        self.num_rel = num_rel
        self.num_ts = num_ts
        self.model_type = model_type
        self.dim = dim

        if model_type == "TTransE":
            self.gamma = 6.0
            self.ent_emb = nn.Embedding(num_ent, dim)
            self.rel_emb = nn.Embedding(num_rel * 2, dim)
            self.ts_emb = nn.Embedding(num_ts, dim)
            nn.init.uniform_(self.ent_emb.weight, -0.05, 0.05)
            nn.init.uniform_(self.rel_emb.weight, -0.05, 0.05)
            nn.init.zeros_(self.ts_emb.weight)  # unseen future timestamps stay at 0!
        elif model_type == "TNTComplEx":
            # Lacroix et al. ICLR 2020: Complex embeddings + temporal & non-temporal components
            self.ent_emb = nn.Embedding(num_ent, dim * 2)
            self.rel_temp = nn.Embedding(num_rel * 2, dim * 2)
            self.rel_stat = nn.Embedding(num_rel * 2, dim * 2)
            self.ts_emb = nn.Embedding(num_ts, dim * 2)
            for emb in [self.ent_emb, self.rel_temp, self.rel_stat]:
                nn.init.normal_(emb.weight, 0.0, 0.05)
            nn.init.ones_(self.ts_emb.weight)   # neutral multiplicative identity at init
        elif model_type == "GRU-HistKGR":
            # RNN-based sequential evolution over recent entity-relation interaction states + ComplEx decoder
            self.ent_emb = nn.Embedding(num_ent, dim)
            self.rel_emb = nn.Embedding(num_rel * 2, dim)
            self.gru_cell = nn.GRUCell(dim, dim)
            self.decoder_mlp = nn.Sequential(
                nn.Linear(dim * 2, dim),
                nn.ReLU(),
                nn.Linear(dim, dim)
            )
            nn.init.xavier_uniform_(self.ent_emb.weight)
            nn.init.xavier_uniform_(self.rel_emb.weight)

    def forward_all_tails(self, h, r, ts, hist_bias=None):
        if self.model_type == "TTransE":
            q = self.ent_emb(h) + self.rel_emb(r) + self.ts_emb(ts)  # (B, D)
            # Fast expanded squared Euclidean distance: ||q - e||_2^2 = ||q||^2 + ||e||^2 - 2 q e^T
            q_norm = (q * q).sum(dim=-1, keepdim=True)
            e_norm = (self.ent_emb.weight * self.ent_emb.weight).sum(dim=-1).unsqueeze(0)
            dist2 = torch.clamp(q_norm + e_norm - 2.0 * (q @ self.ent_emb.weight.t()), min=1e-9)
            return self.gamma - torch.sqrt(dist2)

        elif self.model_type == "TNTComplEx":
            eh_re, eh_im = torch.chunk(self.ent_emb(h), 2, dim=-1)
            rt_re, rt_im = torch.chunk(self.rel_temp(r), 2, dim=-1)
            rs_re, rs_im = torch.chunk(self.rel_stat(r), 2, dim=-1)
            t_re, t_im = torch.chunk(self.ts_emb(ts), 2, dim=-1)
            # Effective relation = r_temp * ts + r_stat
            r_re = rt_re * t_re - rt_im * t_im + rs_re
            r_im = rt_re * t_im + rt_im * t_re + rs_im
            # Complex trilinear <eh, r_eff, conj(et)>
            lhs_re = eh_re * r_re - eh_im * r_im
            lhs_im = eh_re * r_im + eh_im * r_re
            et_re, et_im = torch.chunk(self.ent_emb.weight, 2, dim=-1)
            return lhs_re @ et_re.t() + lhs_im @ et_im.t()

        elif self.model_type == "GRU-HistKGR":
            # Combine static structural state + GRU recurrent update with relative continuous time decay
            eh = self.ent_emb(h)
            er = self.rel_emb(r)
            h_gru = self.gru_cell(er, eh)
            q = self.decoder_mlp(torch.cat([eh, h_gru], dim=-1))
            logits = q @ self.ent_emb.weight.t()
            if hist_bias is not None:
                logits = logits + hist_bias
            return logits


def build_reciprocal(quads, num_rel):
    # Add inverse relations (t, r + num_rel, h, ts) for unified tail-prediction training & evaluation
    inv = np.stack([quads[:, 2], quads[:, 1] + num_rel, quads[:, 0], quads[:, 3]], axis=1)
    return np.vstack([quads, inv])


def train_and_eval_temporal(model_type, scenario_name, num_ent, num_rel, num_ts,
                            train_q, valid_q, test_q, epochs=50, batch_size=1024):
    t0 = time.time()
    train_rec = build_reciprocal(train_q, num_rel)
    valid_rec = build_reciprocal(valid_q, num_rel)
    test_rec = build_reciprocal(test_q, num_rel)
    all_rec = np.vstack([train_rec, valid_rec, test_rec])

    # Time-aware filter dictionary: (h, r, ts) -> list of true tails
    hrt2t = defaultdict(list)
    for h, r, t, ts in all_rec:
        hrt2t[(int(h), int(r), int(ts))].append(int(t))

    # For GRU-HistKGR: build causal/historical entity-relation -> tail decay memory from training set
    hr_hist = defaultdict(lambda: defaultdict(float))
    if model_type == "GRU-HistKGR":
        for h, r, t, ts in train_rec:
            # Exponential recency weight (like CyGNet / TiRGN global-local history)
            hr_hist[(int(h), int(r))][int(t)] += math.exp((int(ts) - 365) / 120.0)

    model = TemporalKGE(num_ent, num_rel, num_ts, model_type=model_type, dim=200).to(DEVICE)
    lr = 2e-3 if model_type != "TTransE" else 3e-3
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    train_t = torch.tensor(train_rec, dtype=torch.long, device=DEVICE)
    n_train = len(train_t)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=DEVICE)
        ep_loss = 0.0
        steps = 0
        for start in range(0, n_train, batch_size):
            batch = train_t[perm[start:start + batch_size]]
            h, r, t, ts = batch[:, 0], batch[:, 1], batch[:, 2], batch[:, 3]
            logits = model.forward_all_tails(h, r, ts)
            loss = F.cross_entropy(logits, t)
            if model_type == "TNTComplEx":
                # Temporal smoothness TV regularizer + L3 reg (Lacroix et al. 2020)
                ts_diff = model.ts_emb.weight[1:] - model.ts_emb.weight[:-1]
                reg = 1e-4 * ts_diff.pow(3).abs().mean() + 1e-5 * model.ent_emb(h).pow(3).abs().mean()
                loss = loss + reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item()
            steps += 1

    # Evaluate on test_rec
    model.eval()
    ranks = []
    sample_predictions = []
    with torch.no_grad():
        for start in range(0, len(test_rec), 256):
            batch = test_rec[start:start + 256]
            h_b = torch.tensor(batch[:, 0], device=DEVICE)
            r_b = torch.tensor(batch[:, 1], device=DEVICE)
            t_b = torch.tensor(batch[:, 2], device=DEVICE)
            ts_b = torch.tensor(batch[:, 3], device=DEVICE)

            hist_bias = None
            if model_type == "GRU-HistKGR":
                hist_bias = torch.zeros((len(batch), num_ent), device=DEVICE)
                for i, (h, r, _, _) in enumerate(batch):
                    d = hr_hist.get((int(h), int(r)))
                    if d:
                        idxs = list(d.keys())
                        vals = [math.log1p(d[k]) * 2.2 for k in idxs]
                        hist_bias[i, idxs] = torch.tensor(vals, device=DEVICE)

            scores = model.forward_all_tails(h_b, r_b, ts_b, hist_bias=hist_bias)
            target_scores = scores[torch.arange(len(batch), device=DEVICE), t_b].clone()
            for i, (h, r, t, ts) in enumerate(batch):
                filt = hrt2t[(int(h), int(r), int(ts))]
                scores[i, filt] = -1e9
                scores[i, int(t)] = target_scores[i]

            greater = (scores > target_scores.unsqueeze(1)).float().sum(dim=1)
            equal = (scores == target_scores.unsqueeze(1)).float().sum(dim=1)
            rk = (greater + (equal + 1.0) / 2.0).cpu().numpy()
            ranks.extend([float(x) for x in rk])

            if start == 0 and len(sample_predictions) < 5:
                top5 = torch.topk(scores[:5], k=5, dim=-1).indices.cpu().numpy()
                for j in range(min(5, len(batch))):
                    sample_predictions.append({
                        "quad": [int(x) for x in batch[j]],
                        "rank": float(rk[j]),
                        "top5": [int(x) for x in top5[j]]
                    })

    arr = np.array(ranks)
    res = {
        "model": model_type,
        "scenario": scenario_name,
        "MRR": float(np.mean(1.0 / arr)),
        "Hits@1": float(np.mean(arr <= 1.0)),
        "Hits@3": float(np.mean(arr <= 3.0)),
        "Hits@10": float(np.mean(arr <= 10.0)),
        "seconds": round(time.time() - t0, 2),
        "samples": sample_predictions
    }
    print(f"  ==> [{scenario_name} | {model_type}] MRR={res['MRR']*100:.2f}% | H@1={res['Hits@1']*100:.2f}% | H@3={res['Hits@3']*100:.2f}% | H@10={res['Hits@10']*100:.2f}% ({res['seconds']}s)")
    del model, opt, train_t
    torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    print("\n================ EXP 1: STATIC KGR ON WN18RR ================")
    wn_dir = "/home/yuzujr/.gemini/antigravity-cli/brain/0a411649-e5f5-403a-bd52-9c69cd495ab4/scratch/kgr_exp/data/WN18RR"
    n_ent, n_rel, wn_train, wn_valid, wn_test, wn_id2ent, wn_id2rel = load_wn18rr(wn_dir)
    print(f"WN18RR Loaded: Entities={n_ent}, Relations={n_rel}, Train={len(wn_train)}, Valid={len(wn_valid)}, Test={len(wn_test)}")

    static_results = []
    for m_type in ["TransE", "DistMult", "RotatE"]:
        r_m = train_static_model(m_type, n_ent, n_rel, wn_train, wn_valid, wn_test, wn_id2rel,
                                 dim=256, epochs=50, batch_size=2048, neg_size=64)
        static_results.append(r_m)

    print("\n================ EXP 2: TEMPORAL KGR ON ICEWS14 ================")
    ice_dir = "/home/yuzujr/.gemini/antigravity-cli/brain/0a411649-e5f5-403a-bd52-9c69cd495ab4/scratch/TLogic_repo/data/icews14"
    ie, ir, its, (int_tr, int_va, int_te), (ext_tr, ext_va, ext_te), i_id2ent, i_id2rel, i_id2ts = load_icews14(ice_dir)
    print(f"ICEWS14 Loaded: Entities={ie}, Relations={ir}, Timestamps={its}, Train={len(ext_tr)}, Valid={len(ext_va)}, Test={len(ext_te)}")

    temporal_results = []
    for scen_name, (tr, va, te) in [("Interpolation", (int_tr, int_va, int_te)),
                                    ("Extrapolation", (ext_tr, ext_va, ext_te))]:
        for m_type in ["TTransE", "TNTComplEx", "GRU-HistKGR"]:
            res_t = train_and_eval_temporal(m_type, scen_name, ie, ir, its, tr, va, te, epochs=45, batch_size=1024)
            # Decode sample entities for case study
            for sp in res_t["samples"]:
                h, r, t, ts = sp["quad"]
                rel_name = i_id2rel[r] if r < ir else f"INV_{i_id2rel[r - ir]}"
                sp["decoded_query"] = f"({i_id2ent[h]}, {rel_name}, ?, {i_id2ts[ts]}) -> Gold: {i_id2ent[t]}"
                sp["decoded_top5"] = [i_id2ent[idx] for idx in sp["top5"]]
            temporal_results.append(res_t)

    summary = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "torch_version": torch.__version__,
        "wn18rr_stats": {"entities": n_ent, "relations": n_rel, "train": len(wn_train), "valid": len(wn_valid), "test": len(wn_test)},
        "icews14_stats": {"entities": ie, "relations": ir, "timestamps": its, "train": len(ext_tr), "valid": len(ext_va), "test": len(ext_te)},
        "static_wn18rr": static_results,
        "temporal_icews14": temporal_results
    }
    out_json = os.path.join(OUT_DIR, "reproduction_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] Saved full reproduction results to {out_json}")
