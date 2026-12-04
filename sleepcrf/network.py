"""Part II: discrete Bayesian network over hypnogram summaries (from the CRF) plus literature-based variables.

Data flow: decoded hypnograms -> per-recording summaries (REAL, from the CRF) -> bin edges + baseline spread
(REAL) -> synthetic referral cohort generated under STATED assumptions -> CPTs by counting with a pseudocount.
Only CRFConf | Fragmentation is estimated from the real recordings directly.
"""
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

try:
    from pgmpy.models import DiscreteBayesianNetwork as _BN
except ImportError:                                       # pgmpy < 1.0
    from pgmpy.models import BayesianNetwork as _BN

from .io import LABEL_COL, REC_KEYS

STATES = {"Age": ["Young", "Middle", "Older"], "Condition": ["Healthy", "Insomnia", "Narcolepsy"],
          "N3Share": ["Low", "Mid", "High"], "SleepEff": ["Low", "Mid", "High"],
          "REMLatency": ["Short", "Typical", "Long"], "Fragmentation": ["Low", "Mid", "High"], "CRFConf": ["Low", "High"]}
EDGES = [("Age", "N3Share"), ("Age", "SleepEff"), ("Condition", "SleepEff"), ("Condition", "REMLatency"),
         ("Condition", "Fragmentation"), ("Fragmentation", "CRFConf")]
CRF_DERIVED = ["N3Share", "SleepEff", "REMLatency", "Fragmentation", "CRFConf"]


#hypnogram -> per-recording summaries
def hypnogram_summaries(df: pd.DataFrame, pred: pd.Series, conf: pd.Series) -> pd.DataFrame:
    """One row per recording from a DECODED hypnogram (30 s epochs). Sleep period = first to last non-W epoch."""
    rows = []
    for (s, r), rec in df.groupby(REC_KEYS):
        p, c = pred.loc[rec.index].to_numpy(), conf.loc[rec.index].to_numpy()
        asleep = np.flatnonzero(p != "W")
        if len(asleep) == 0:
            continue
        a, b = asleep[0], asleep[-1]
        seg, cs = p[a:b + 1], c[a:b + 1]
        spt = len(seg)
        tst = int((seg != "W").sum())
        rem = np.flatnonzero(seg == "REM")
        rows.append({"Subject_ID": s, "Recording_ID": r, "spt_hours": spt * 0.5 / 60, "sleep_eff": tst / spt,
                     "waso_min": (spt - tst) * 0.5, "n3_share": float((seg == "N3").sum()) / tst,
                     "rem_latency_min": rem[0] * 0.5 if len(rem) else np.nan,
                     "frag_per_hour": float((seg[1:] != seg[:-1]).sum()) / (spt * 0.5 / 60), "mean_conf": float(cs.mean())})
    return pd.DataFrame(rows)


@dataclass
class Bins:
    n3: tuple; eff: tuple; frag: tuple; conf: float
    rem: tuple = (15.0, 90.0)           # minutes: <15 = sleep-onset-REM range (ICSD-3), 90 ~ textbook typical latency


def fit_bins(summ: pd.DataFrame) -> Bins:
    q = lambda c: tuple(summ[c].quantile([1 / 3, 2 / 3]).to_numpy())
    return Bins(q("n3_share"), q("sleep_eff"), q("frag_per_hour"), float(summ["mean_conf"].median()))


def discretise(summ: pd.DataFrame, b: Bins) -> pd.DataFrame:
    tri = lambda x, e, names: pd.Series(np.array(names)[np.digitize(x, e)], index=x.index)
    rem = summ["rem_latency_min"].fillna(1e9)
    return pd.DataFrame({"N3Share": tri(summ["n3_share"], b.n3, STATES["N3Share"]),
                         "SleepEff": tri(summ["sleep_eff"], b.eff, STATES["SleepEff"]),
                         "REMLatency": tri(rem, b.rem, STATES["REMLatency"]),
                         "Fragmentation": tri(summ["frag_per_hour"], b.frag, STATES["Fragmentation"]),
                         "CRFConf": (np.where(summ["mean_conf"] > b.conf, "High", "Low") if "mean_conf" in summ else None)}, index=summ.index)


#stated assumptions + synthetic cohort
@dataclass
class Assumptions:
    """Every number the synthetic referral cohort rests on. Directions come from the cited sources; MAGNITUDES (in SD
    units of the real cohort) are assumptions, not values read off the papers. Re-estimate on local data."""
    age_prior: dict = field(default_factory=lambda: {"Young": .30, "Middle": .40, "Older": .30})
    condition_prior: dict = field(default_factory=lambda: {"Healthy": .55, "Insomnia": .35, "Narcolepsy": .10})  # clinic's referral mix (assumed)
    n3_age: dict = field(default_factory=lambda: {"Young": +.6, "Middle": 0., "Older": -.9})      # N3 share falls with age (Ohayon 2004; Kocevska 2021)
    eff_age: dict = field(default_factory=lambda: {"Young": +.3, "Middle": 0., "Older": -.5})     # efficiency falls with age (same sources)
    eff_cond: dict = field(default_factory=lambda: {"Healthy": 0., "Insomnia": -1.0, "Narcolepsy": -.4})   # Baglioni 2014 for insomnia
    frag_cond: dict = field(default_factory=lambda: {"Healthy": 0., "Insomnia": +.7, "Narcolepsy": +.8})   # Baglioni 2014; Stephansen 2018
    remlat_cond: dict = field(default_factory=lambda: {"Healthy": 0., "Insomnia": +.3, "Narcolepsy": -1.5})  # log-SD units; ICSD-3-TR; Stephansen 2018
    p_soremp: dict = field(default_factory=lambda: {"Healthy": .02, "Insomnia": .02, "Narcolepsy": .50})   # REM within 15 min, assumed


def simulate_cohort(summ: pd.DataFrame, a: Assumptions, n: int = 30000, seed: int = 0) -> pd.DataFrame:
    """Continuous summaries for n synthetic referrals. Baseline mean/SD come from the REAL decoded recordings."""
    rng = np.random.default_rng(seed)
    age = rng.choice(list(a.age_prior), n, p=list(a.age_prior.values()))
    cond = rng.choice(list(a.condition_prior), n, p=list(a.condition_prior.values()))
    m = lambda c: (summ[c].mean(), summ[c].std())
    (mn3, sn3), (me, se), (mf, sf) = m("n3_share"), m("sleep_eff"), m("frag_per_hour")
    logrem = np.log(summ["rem_latency_min"].dropna().clip(lower=1))
    mr, sr = logrem.mean(), logrem.std()
    n3 = mn3 + sn3 * (np.vectorize(a.n3_age.get)(age) + rng.normal(0, 1, n))
    eff = me + se * (np.vectorize(a.eff_age.get)(age) + np.vectorize(a.eff_cond.get)(cond) + rng.normal(0, 1, n))
    frag = mf + sf * (np.vectorize(a.frag_cond.get)(cond) + rng.normal(0, 1, n))
    rem = np.exp(mr + sr * (np.vectorize(a.remlat_cond.get)(cond) + rng.normal(0, 1, n)))
    sor = rng.random(n) < np.vectorize(a.p_soremp.get)(cond)
    rem = np.where(sor, rng.uniform(1, 15, n), rem)
    return pd.DataFrame({"Age": age, "Condition": cond, "n3_share": np.clip(n3, 0, 1), "sleep_eff": np.clip(eff, 0, 1),
                         "frag_per_hour": np.clip(frag, 0, None), "rem_latency_min": rem})


#build, save, load
def _cpd(var, parents, counts: pd.DataFrame, pseudo: float):
    """CPT by counting: P(var | parents) with a pseudocount in every cell (a prior, and it shows in the answers)."""
    pc = [STATES[p] for p in parents]
    if parents:
        tab = counts.groupby(parents + [var]).size().unstack(var).reindex(columns=STATES[var]).fillna(0)
        idx = pd.MultiIndex.from_product(pc, names=parents) if len(parents) > 1 else pd.Index(pc[0], name=parents[0])
        tab = tab.reindex(idx).fillna(0) + pseudo
        vals = tab.div(tab.sum(axis=1), axis=0).to_numpy().T
    else:
        t = counts[var].value_counts().reindex(STATES[var]).fillna(0) + pseudo
        vals = (t / t.sum()).to_numpy()[:, None]
    return TabularCPD(var, len(STATES[var]), vals, evidence=parents or None,
                      evidence_card=[len(s) for s in pc] or None, state_names={v: STATES[v] for v in [var] + parents})


def build_network(summ_real: pd.DataFrame, bins: Bins, a: Assumptions, pseudo: float = 1.0, n_sim: int = 30000, seed: int = 0):
    sim = simulate_cohort(summ_real, a, n_sim, seed)
    sim = pd.concat([sim[["Age", "Condition"]], discretise(sim, bins).drop(columns="CRFConf")], axis=1)
    real = discretise(summ_real, bins)
    model = _BN(EDGES)
    cpds = [_cpd(v, [p for p, c in EDGES if c == v], real if v == "CRFConf" else sim, pseudo)
            if v not in ("Age", "Condition") else None for v in STATES]
    prior = lambda v, d: TabularCPD(v, len(STATES[v]), np.array([[d[s]] for s in STATES[v]]), state_names={v: STATES[v]})
    cpds[0], cpds[1] = prior("Age", a.age_prior), prior("Condition", a.condition_prior)
    model.add_cpds(*cpds)
    assert model.check_model()
    return model, sim


def save_network(model, path) -> None:
    out = {"edges": [list(e) for e in model.edges()], "states": STATES, "cpds": {}}
    for c in model.get_cpds():
        out["cpds"][c.variable] = {"parents": list(c.variables[1:]), "values": c.get_values().tolist()}
    open(path, "w").write(json.dumps(out, indent=1))


def load_network(path):
    d = json.load(open(path))
    model = _BN([tuple(e) for e in d["edges"]])
    for v, c in d["cpds"].items():
        par = c["parents"]
        model.add_cpds(TabularCPD(v, len(STATES[v]), np.array(c["values"]), evidence=par or None,
                                  evidence_card=[len(STATES[p]) for p in par] or None,
                                  state_names={x: STATES[x] for x in [v] + par}))
    assert model.check_model()
    return model


#inference
def exact_query(model, variables, evidence=None) -> pd.Series:
    f = VariableElimination(model).query(variables, evidence=evidence or {}, show_progress=False)
    names = f.state_names[variables[0]]
    return pd.Series(f.values, index=names, name="exact") if len(variables) == 1 else f


def map_query(model, variables, evidence=None) -> dict:
    """Most probable joint assignment of `variables` given the evidence (other nodes summed out): exact variable
    elimination for the joint posterior over `variables`, then its argmax. Done by hand rather than with pgmpy's
    map_query, whose behaviour for a subset of variables differs between versions."""
    f = VariableElimination(model).query(list(variables), evidence=evidence or {}, joint=True, show_progress=False)
    k = np.unravel_index(int(np.argmax(f.values)), f.values.shape)
    return {v: f.state_names[v][i] for v, i in zip(f.variables, k)}


def likelihood_weighted_samples(model, evidence=None, n=10000, seed=0) -> pd.DataFrame:
    """Own forward sampler with likelihood weighting (no dependence on pgmpy's sampler, whose internals differ between
    versions). Nodes are visited parents-first; an evidence node is clamped to its observed state and multiplies the
    sample's weight by P(observed state | sampled parents); every other node is drawn from its CPT column."""
    import networkx as nx
    rng = np.random.default_rng(seed)
    evidence = evidence or {}
    idx, weight = {}, np.ones(n)
    for node in nx.topological_sort(model):
        cpd = model.get_cpds(node)
        parents = list(cpd.variables[1:])
        names = cpd.state_names[node]
        table = np.asarray(cpd.get_values(), dtype=float)             # (states, product of parent states)
        if parents:
            dims = [len(cpd.state_names[p]) for p in parents]
            col = np.ravel_multi_index(tuple(idx[p] for p in parents), dims)
        else:
            col = np.zeros(n, dtype=int)
        probs = table[:, col]                                          # (states, n)
        if node in evidence:
            k = names.index(evidence[node])
            idx[node] = np.full(n, k)
            weight = weight * probs[k]
        else:
            u = rng.random(n)
            idx[node] = np.minimum((u[None, :] > np.cumsum(probs, axis=0)).sum(axis=0), len(names) - 1)
    out = pd.DataFrame({v: np.array(model.get_cpds(v).state_names[v])[idx[v]] for v in idx})
    out["_weight"] = weight
    return out


def sampled_posterior(model, var, evidence=None, n=10000, seed=0) -> pd.Series:
    """Likelihood-weighted estimate of P(var | evidence)."""
    s = likelihood_weighted_samples(model, evidence, n, seed)
    p = s["_weight"].groupby(s[var]).sum().reindex(STATES[var]).fillna(0)
    return p / p.sum()


def sampled_map(model, variables, evidence=None, n=20000, seed=0) -> pd.Series:
    """Heaviest weighted joint assignment among samples (approximate MAP); returns the top 5 with their weight share."""
    s = likelihood_weighted_samples(model, evidence, n, seed)
    j = s["_weight"].groupby([s[v] for v in variables]).sum().sort_values(ascending=False)
    return (j / j.sum()).head(5)


def monte_carlo_error(model, var, evidence, sizes=(100, 1000, 10000, 100000), seed=0) -> pd.DataFrame:
    ex = exact_query(model, [var], evidence)
    rows = []
    for n in sizes:
        est = sampled_posterior(model, var, evidence, n, seed)
        rows.append({"samples": n, **{f"P({s})": round(est[s], 4) for s in est.index}, "max_abs_error": round(float((est - ex).abs().max()), 4)})
    rows.append({"samples": "exact", **{f"P({s})": round(ex[s], 4) for s in ex.index}, "max_abs_error": 0.0})
    return pd.DataFrame(rows)


#independence checks on the REAL recordings
def _mi(x, y):
    t = pd.crosstab(x, y).to_numpy().astype(float)
    p = t / t.sum()
    px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log(p[nz] / (px @ py)[nz])).sum())


def independence_test(d: pd.DataFrame, x: str, y: str, z: str = None, n_perm: int = 2000, seed: int = 0) -> dict:
    """Permutation test of X independent of Y (given Z): permute Y (within Z strata). Statistic: (conditional) mutual information."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in d.groupby(z)] if z else [d]
    stat = lambda gs: sum(len(g) / len(d) * _mi(g[x], g[y]) for g in gs)
    obs = stat(groups)
    ge = 0
    for _ in range(n_perm):
        perm = [g.assign(**{y: rng.permutation(g[y].to_numpy())}) for g in groups]
        ge += stat(perm) >= obs
    return {"X": x, "Y": y, "given": z or "-", "n": len(d), "MI_nats": round(obs, 4), "perm_p": round((ge + 1) / (n_perm + 1), 4)}


def cpt_table(model, var: str) -> pd.DataFrame:
    """A CPT as states x parent-combinations, readable in a notebook."""
    c = model.get_cpds(var)
    par = list(c.variables[1:])
    cols = pd.MultiIndex.from_product([c.state_names[p] for p in par], names=par) if len(par) > 1 else \
        (pd.Index(c.state_names[par[0]], name=par[0]) if par else ["prior"])
    return pd.DataFrame(c.get_values(), index=[f"{var}={s}" for s in c.state_names[var]], columns=cols).round(3)


def subgraph_checks(model) -> pd.DataFrame:
    """d-connection of the end nodes of each basic subgraph, without and with the middle node observed."""
    cases = [("chain", "Condition", "Fragmentation", "CRFConf"), ("fork", "REMLatency", "Condition", "Fragmentation"),
             ("immorality (collider)", "Age", "SleepEff", "Condition")]
    rows = []
    for name, a, mid, c in cases:
        rows.append({"subgraph": name, "ends": f"{a} , {c}", "middle": mid,
                     "dependent, middle unobserved": model.is_dconnected(a, c),
                     "dependent, middle observed": model.is_dconnected(a, c, observed=[mid])})
    return pd.DataFrame(rows)
