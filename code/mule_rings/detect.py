"""Find money mules three ways and test each on networks it has never seen.

    Rules      a fixed score built from the warning signs in FINTRAC's 2019 alert on romance fraud
    Account    a boosted tree model that sees each account's own payments
    Network    the same model, plus what is happening at the accounts it pays and is paid by

Training: 8 networks with fast and patient rings.
Test A:  20 new networks with the same ring styles.   Test B: 20 new networks with layered rings only.

A fourth entry, Retrained, is the network model after it has also seen 4 networks with layered rings.

Run:  python detect.py
"""
import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from simulate import CASH, EXCHANGE, network

HERE = Path(__file__).resolve().parent
ALERTS = 100                                # accounts a team can review in each network
TRAIN, RETRAIN = range(100, 108), range(120, 124)
TEST_A, TEST_B = range(1200, 1220), range(1300, 1320)      # run once, after the design was fixed on other seeds


def passed_on(tx, n, hours):
    """Share of each account's incoming money that leaves within `hours`. First in, first out."""
    limit, matched, queues = hours / 24, np.zeros(n), [deque() for _ in range(n)]
    for day, source, target, amount in tx[["day", "source", "target", "amount"]].itertuples(index=False):
        queue = queues[source]
        while queue and day - queue[0][0] > limit:
            queue.popleft()
        left = amount
        while queue and left > 0:
            use = min(left, queue[0][1])
            matched[source] += use
            left -= use
            queue[0][1] -= use
            if queue[0][1] <= 1e-9:
                queue.popleft()
        if target >= 0:
            queues[target].append([day, amount])
    received = tx[tx.target >= 0].groupby("target").amount.sum().reindex(range(n), fill_value=0).to_numpy()
    return np.divide(matched, received, out=np.zeros(n), where=received > 0)


def features(tx, accounts):
    n, index = len(accounts), range(len(accounts))
    inside = tx[tx.target >= 0]
    fill = lambda s: s.reindex(index, fill_value=0).to_numpy(float)
    into, out = inside.groupby("target"), tx.groupby("source")
    pairs = inside.groupby(["source", "target"]).amount.agg(["size", "sum"]).reset_index()
    both = pairs.merge(pairs, left_on=["source", "target"], right_on=["target", "source"])
    f = pd.DataFrame(dict(
        age=accounts.age, person=(accounts.kind == "person").astype(int),
        n_in=fill(into.size()), n_out=fill(out.size()), sum_in=fill(into.amount.sum()), sum_out=fill(out.amount.sum()),
        mean_in=fill(into.amount.mean()), largest_in=fill(into.amount.max()), senders=fill(into.source.nunique()), receivers=fill(out.target.nunique()),
        days_active=fill(tx.assign(d=tx.day.astype(int)).groupby("source").d.nunique()),
        cash_out=fill(tx[tx.target == CASH].groupby("source").amount.sum()), exchange_out=fill(tx[tx.target == EXCHANGE].groupby("source").amount.sum()),
        pass_24h=passed_on(tx, n, 24), pass_96h=passed_on(tx, n, 96)))
    once = pairs[pairs["size"] == 1]
    f["one_time_senders"] = fill(once.groupby("target").size())
    f["two_way_partners"] = fill(both.groupby("source_x").size())
    f["kept"] = np.where(f.sum_in > 0, (f.sum_in - f.sum_out) / f.sum_in.clip(lower=1), 0).clip(-5, 1)
    account_only = list(f.columns)

    # ---- the neighbourhood, people only: shops and employers have thousands of ordinary partners
    person = accounts.kind.eq("person").to_numpy()
    p = pairs[person[pairs.source] & person[pairs.target]].copy()
    suspicion = (f.pass_96h * np.minimum(f.one_time_senders, 10)).to_numpy()
    p["from_s"], p["to_s"] = suspicion[p.source], suspicion[p.target]
    p["from_pass"], p["to_pass"] = f.pass_96h.to_numpy()[p.source], f.pass_96h.to_numpy()[p.target]
    p["flow_s"] = p.from_s * p["sum"]
    f["next_suspicion"] = fill(p.groupby("source").to_s.max())
    f["previous_suspicion"] = fill(p.groupby("target").from_s.max())
    f["suspicious_senders"] = fill(p[p.from_s > 1.5].groupby("target").size())
    f["money_from_suspicious"] = fill(p.groupby("target").flow_s.sum()) / f.sum_in.clip(lower=1)
    main = p.sort_values("sum").groupby("source").tail(1).set_index("source")       # where most of the money goes
    shared = p[p.from_s > 1.5].groupby("target").size()
    f["main_receiver_pass"] = fill(main.to_pass)
    f["main_receiver_share"] = np.where(f.sum_out > 0, fill(main["sum"]) / f.sum_out.clip(lower=1), 0)
    f["others_using_receiver"] = fill(main.target.map(shared).fillna(0))
    return f, account_only


def rule_score(f):
    """The best simple score I found on the training networks: many one-time senders and money that leaves quickly."""
    fast = .5 * f.pass_24h + .5 * f.pass_96h
    newer = 1 + .5 * (f.age < 180)
    return (np.minimum(f.one_time_senders, 8) * fast ** 2 * newer * np.log1p(f.sum_in) * (f.person == 1)).fillna(0)


def judge(score, accounts, alerts=ALERTS):
    order = np.argsort(-np.asarray(score), kind="stable")[:alerts]
    hit = accounts.mule.to_numpy()[order]
    ring = accounts.ring.to_numpy()
    caught = [np.isin(np.flatnonzero(ring == r), order).mean() for r in range(ring.max() + 1)]
    return dict(precision=hit.mean(), recall=hit.sum() / accounts.mule.sum(), rings_half=np.mean(np.array(caught) >= .5),
                rings_any=np.mean(np.array(caught) > 0), innocent=int((1 - hit).sum()), average_precision=average_precision_score(accounts.mule, score))


def boosted(seed=0):
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=1.0, random_state=seed)


def training_table(seeds, styles):
    parts = []
    for seed in seeds:
        tx, accounts = network(seed, styles)
        f, own = features(tx, accounts)
        parts.append((f, accounts.mule))
    return pd.concat([a for a, _ in parts]), np.concatenate([b for _, b in parts]), own


def train():
    X, y, own = training_table(TRAIN, ("fast", "patient"))
    X2, y2, _ = training_table(RETRAIN, ("layered",))
    everything = list(X.columns)
    return {"Account": (boosted().fit(X[own], y), own), "Network": (boosted().fit(X, y), everything),
            "Retrained": (boosted().fit(pd.concat([X, X2]), np.concatenate([y, y2])), everything)}


def score_all(models, f):
    return {"Rules": rule_score(f).to_numpy(), **{k: m.predict_proba(f[c])[:, 1] for k, (m, c) in models.items()}}


def main():
    models = train()
    rows, wrong = [], []
    for test, seeds, styles in (("Same styles", TEST_A, ("fast", "patient")), ("New style", TEST_B, ("layered",))):
        for seed in seeds:
            tx, accounts = network(seed, styles)
            f, _ = features(tx, accounts)
            for name, s in score_all(models, f).items():
                for alerts in (50, 100, 200):
                    rows.append(dict(test=test, seed=seed, model=name, alerts=alerts, **judge(s, accounts, alerts)))
                top = np.argsort(-s, kind="stable")[:ALERTS]
                wrong.append(accounts.iloc[top].role.value_counts().rename((test, name)))
    table = pd.DataFrame(rows)
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    table.to_csv(results / "scores.csv", index=False, float_format="%.5f")
    mean = table.groupby(["test", "alerts", "model"]).mean(numeric_only=True).drop(columns="seed")
    print(mean.round(3).to_string())
    who = pd.concat(wrong, axis=1).fillna(0).T.groupby(level=[0, 1]).mean()
    who.to_csv(results / "who_gets_flagged.csv", float_format="%.2f")
    print(who.round(1).to_string())
    gaps = {}
    for test in table.test.unique():
        t = table[(table.test == test) & (table.alerts == ALERTS)].pivot(index="seed", columns="model", values="precision")
        for other in ("Rules", "Account", "Retrained"):
            d = (t["Network"] - t[other]).to_numpy()
            gaps[f"{test}: Network less {other}"] = dict(gap=d.mean(), se=d.std(ddof=1) / len(d) ** .5, wins=int((d > 0).sum()), of=len(d))
    (results / "gaps.json").write_text(json.dumps(gaps, indent=1))
    print(json.dumps(gaps, indent=1))
    return models


if __name__ == "__main__":
    main()
