"""Compare freshly produced results with the numbers reported in the report
(frozen in results/reference/). Prints a table per experiment and an overall
verdict.

    python scripts/compare_to_reference.py

Tolerance: a session-return difference passes if it is within
max(0.5, 3 x the reported seed standard deviation). Retraining is seeded,
but PyTorch training is not bit-identical across machines and library
versions, so small differences are expected; what must hold is the ordering
of policies and the sign of every paired comparison.
"""
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
REF = os.path.join(RES, "reference")


def load(d, name):
    p = os.path.join(d, name)
    return json.load(open(p)) if os.path.exists(p) else None


def check_main(mode):
    ref, new = load(REF, f"analysis_{mode}.json"), load(RES, f"analysis_{mode}.json")
    if ref is None or new is None:
        print(f"\n[{mode}] skipped: missing {'reference' if ref is None else 'fresh'} results")
        return None
    print(f"\n[{mode}] session return per policy (held-out users)")
    print(f"{'Policy':24s} {'report':>8s} {'fresh':>8s} {'diff':>7s}  tol    ok")
    ok_all = True
    for name, r in ref["policies"].items():
        if name not in new["policies"]:
            print(f"{name:24s} missing in fresh results"); ok_all = False; continue
        a = r["mean"]["session_return"]; b = new["policies"][name]["mean"]["session_return"]
        tol = max(0.5, 3 * r["seed_std"]["session_return"])
        ok = abs(a - b) <= tol; ok_all &= ok
        print(f"{name:24s} {a:8.2f} {b:8.2f} {b - a:+7.2f}  {tol:4.2f}   {'yes' if ok else 'NO'}")
    rank = lambda P: [n for n, _ in sorted(P.items(), key=lambda kv: -kv[1]["mean"]["session_return"])]
    same = rank(ref["policies"]) == rank(new["policies"])
    print(f"policy ranking identical: {'yes' if same else 'NO'}")
    if not same:
        print("  report:", rank(ref["policies"])); print("  fresh: ", rank(new["policies"]))
    return ok_all and same


def check_paired(mode):
    fn = "paired_stats.json" if mode == "synthetic" else f"paired_stats_{mode}.json"
    ref, new = load(REF, fn), load(RES, fn)
    if ref is None or new is None:
        print(f"[{mode}] paired stats skipped"); return None
    print(f"[{mode}] DQN (gamma=0.9) paired gain, sign must match and CI must exclude zero on the same side")
    ok_all = True
    for name, r in ref.items():
        n = new.get(name)
        if n is None:
            print(f"  {name}: missing"); ok_all = False; continue
        sign_ok = (r["mean_diff"] > 0) == (n["mean_diff"] > 0)
        ci_ok = (n["ci95"][0] > 0) if r["ci95"][0] > 0 else (n["ci95"][1] < 0) if r["ci95"][1] < 0 else True
        ok = sign_ok and ci_ok; ok_all &= ok
        print(f"  vs {name:22s} report {r['mean_diff']:+.2f} [{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}]"
              f"  fresh {n['mean_diff']:+.2f} [{n['ci95'][0]:+.2f},{n['ci95'][1]:+.2f}]  {'yes' if ok else 'NO'}")
    return ok_all


def check_sweep():
    ref, new = load(REF, "sweep_bait_harm.json"), load(RES, "sweep_bait_harm.json")
    if ref is None or new is None:
        print("\n[sweep] skipped"); return None
    print("\n[sweep] DQN (gamma=0.9) minus myopic oracle, by clickbait harm (sign must match)")
    ok_all = True
    for r, n in zip(ref, new):
        g = lambda s: next(d["summary"]["session_return"][0] for d in s["dqn"] if d["gamma"] == 0.9)
        o = lambda s: s["baselines"]["Myopic oracle"]["session_return"][0]
        dr, dn = g(r) - o(r), g(n) - o(n)
        ok = (dr > 0) == (dn > 0); ok_all &= ok
        print(f"  h={r['bait_harm']:<5} report {dr:+.2f}  fresh {dn:+.2f}  {'yes' if ok else 'NO'}")
    return ok_all


if __name__ == "__main__":
    results = [check_main("synthetic"), check_paired("synthetic"), check_sweep(),
               check_main("kuairec"), check_paired("kuairec")]
    ran = [r for r in results if r is not None]
    verdict = "ALL CHECKS PASSED" if ran and all(ran) else "SOME CHECKS FAILED" if ran else "NOTHING TO CHECK"
    print(f"\n{verdict} ({sum(bool(r) for r in ran)}/{len(ran)} groups passed, {len(results) - len(ran)} skipped)")
    sys.exit(0 if ran and all(ran) else 1)
