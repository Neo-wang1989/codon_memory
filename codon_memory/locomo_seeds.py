"""LoCoMo 多种子显著性聚合：多次随机抽样运行事实层评测，合并统计。

流程：
1. 对每个种子运行 locomo_facts.run_eval（随机抽对话与问题），
   每个种子结果增量存 data/locomo_seeds_{seed}.json（run_eval 会覆写共享文件，
   因此逐种子立即落盘，避免丢失）；
2. 全部种子跑完后（或 --merge 直接读取已有存档）合并配对结果，
   计算合并 McNemar p 值与逐种子均值；
3. 合并结果存 data/locomo_seeds_results.json。

用法：python -m codon_memory.locomo_seeds --seeds 0,1,2,3,4 --convs 3 --questions-per-conv 20
      python -m codon_memory.locomo_seeds --merge
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List

from .data_real import OllamaEmbedder
from .locomo_experiment import load_locomo, mcnemar_p
from .locomo_facts import run_eval

RESULTS_JSON = Path("data/locomo_seeds_results.json")


def merge(arrays: List[List[bool]]) -> List[bool]:
    out: List[bool] = []
    for a in arrays:
        out.extend(a)
    return out


def merge_saved() -> Dict:
    """读取 data/locomo_seeds_*.json 存档，合并统计。"""
    files = sorted(Path("data").glob("locomo_seeds_[0-9]*.json"))
    if not files:
        raise SystemExit("没有找到 locomo_seeds_*.json 存档")
    per_seed = []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        per_seed.append(d)
    return aggregate(per_seed)


def aggregate(per_seed: List[dict]) -> Dict:
    pooled = {"full": merge([p["judged"]["full"] for p in per_seed]),
              "rag": merge([p["judged"]["rag"] for p in per_seed]),
              "fact": merge([p["judged"]["fact"] for p in per_seed])}
    n_total = len(pooled["full"])
    acc_pooled = {k: sum(v) / len(v) for k, v in pooled.items()}
    p_fact_rag = mcnemar_p(pooled["fact"], pooled["rag"])
    p_fact_full = mcnemar_p(pooled["fact"], pooled["full"])
    p_full_rag = mcnemar_p(pooled["full"], pooled["rag"])

    def discord(a, b):
        return {"b01": sum(1 for x, y in zip(a, b) if x and not y),
                "b10": sum(1 for x, y in zip(a, b) if not x and y)}

    d_fr = discord(pooled["fact"], pooled["rag"])
    d_ff = discord(pooled["fact"], pooled["full"])
    d_fur = discord(pooled["full"], pooled["rag"])

    per_seed_acc = {k: [p["acc"][k] for p in per_seed]
                    for k in ("full", "rag", "fact")}
    mean_sd = {k: (statistics.mean(v), statistics.stdev(v) if len(v) > 1
                    else 0.0) for k, v in per_seed_acc.items()}

    print("\n===== LoCoMo 多种子合并（LLM 裁判）=====")
    print(f"总题数: {n_total}（{len(per_seed)} 个种子）")
    for k in ("full", "rag", "fact"):
        m, sd = mean_sd[k]
        print(f"{k:<5} 合并准确率 {acc_pooled[k]:.1%} "
              f"({sum(pooled[k])}/{n_total}) | 逐种子均值 {m:.1%}±{sd:.1%}")
    print(f"McNemar: fact vs rag p={p_fact_rag:.4f} "
          f"(不一致 {d_fr['b01']}/{d_fr['b10']}), "
          f"fact vs full p={p_fact_full:.4f} "
          f"(不一致 {d_ff['b01']}/{d_ff['b10']}), "
          f"full vs rag p={p_full_rag:.4f} "
          f"(不一致 {d_fur['b01']}/{d_fur['b10']})")
    # 准确率差异的 95% 近似置信区间（配对差，正态近似）
    import math
    cis = {}
    for k1, k2 in (("fact", "rag"), ("fact", "full"), ("full", "rag")):
        diffs = [int(x) - int(y) for x, y in zip(pooled[k1], pooled[k2])]
        mean = sum(diffs) / len(diffs)
        sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / len(diffs))
        se = sd / math.sqrt(len(diffs))
        cis[f"{k1}_vs_{k2}"] = {"diff": mean, "ci95": [mean - 1.96 * se,
                                                        mean + 1.96 * se]}
    print(f"差异±95%CI: " + ", ".join(
        f"{k} {v['diff']:+.3f}[{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]"
        for k, v in cis.items()))

    out = {"n_total": n_total, "n_seeds": len(per_seed),
           "per_seed": [{k: p[k] for k in ("seed", "n", "acc", "coverage")}
                        for p in per_seed],
           "acc_pooled": acc_pooled,
           "mean_sd": mean_sd,
           "mcnemar": {"fact_vs_rag": p_fact_rag,
                       "fact_vs_full": p_fact_full,
                       "full_vs_rag": p_full_rag},
           "discordant": {"fact_vs_rag": d_fr,
                          "fact_vs_full": d_ff,
                          "full_vs_rag": d_fur},
           "diff_ci95": cis}
    RESULTS_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    return out


def main(argv=None) -> Dict:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="LoCoMo 多种子显著性聚合")
    parser.add_argument("--chat-model", type=str, default="deepseek-v4-flash")
    parser.add_argument("--seeds", type=str, default="1,2,3,4")
    parser.add_argument("--convs", type=int, default=2)
    parser.add_argument("--questions-per-conv", type=int, default=10)
    parser.add_argument("--char-budget", type=int, default=50000)
    parser.add_argument("--merge", action="store_true",
                        help="仅合并已有 locomo_seeds_*.json 存档")
    args = parser.parse_args(argv)

    if args.merge:
        return merge_saved()

    samples = load_locomo()
    embedder = OllamaEmbedder(model_name="bge-m3")
    from .api_client import ApiChatClient
    chat = ApiChatClient(model=args.chat_model).chat

    per_seed: List[dict] = []
    for s in (int(x) for x in args.seeds.split(",")):
        res = run_eval(samples, chat, embedder, seed=s,
                       convs=args.convs,
                       questions_per_conv=args.questions_per_conv,
                       char_budget=args.char_budget)
        per_seed.append({"seed": s, "n": res["n"],
                         "acc": res["acc"], "judged": res["judged"],
                         "coverage": res["coverage"]})
        save = Path(f"data/locomo_seeds_{s}.json")
        save.write_text(json.dumps(per_seed[-1], ensure_ascii=False,
                                   indent=2), encoding="utf-8")
        print(f"种子{s}: n={res['n']}, "
              f"full={res['acc']['full']:.1%}, "
              f"rag={res['acc']['rag']:.1%}, "
              f"fact={res['acc']['fact']:.1%}", flush=True)
    return aggregate(per_seed)


if __name__ == "__main__":
    main()
