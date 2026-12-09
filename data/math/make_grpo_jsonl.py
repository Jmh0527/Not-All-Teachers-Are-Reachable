#!/usr/bin/env python3
"""DAPO-Math-17k parquet -> ms-swift GRPO jsonl

上游 DAPO 数据 (dapo_math_17k/data/train-00000-of-00001.parquet) 的 prompt 是
"Answer: $Answer" 题面格式, 这里转成 ms-swift GRPO 训练用的
{"messages": [{"role":"user","content": ...}], "solution": ...} 格式,
并把答题指令换成 \boxed{} 格式。转换结果与本仓库的
dapo_math_17k_grpo.jsonl 逐条一致 (17398/17398 完全匹配)。

用法:
    python make_grpo_jsonl.py            # 校验模式: 重算并与现有 jsonl 对比
    python make_grpo_jsonl.py --write    # 覆盖写出 dapo_math_17k_grpo.jsonl

依赖: pyarrow
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PARQUET = os.path.join(HERE, "dapo_math_17k/data/train-00000-of-00001.parquet")
OUT = os.path.join(HERE, "dapo_math_17k_grpo.jsonl")

# 上游 parquet 的题面前缀 / 后缀 (逐字)
PREFIX = (
    "Solve the following math problem step by step. The last line of your "
    "response should be of the form Answer: $Answer (without quotes) where "
    "$Answer is the answer to the problem."
)
SUFFIX_MARK = "Remember to put your answer on its own line after"
# 本仓库 jsonl 使用的答题指令后缀
TAIL = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def convert(row):
    content = row["prompt"][0]["content"]
    assert content.startswith(PREFIX), content[:80]
    body = content[len(PREFIX):]
    k = body.rfind(SUFFIX_MARK)
    if k >= 0:
        body = body[:k]
    problem = body.strip()
    return {
        "messages": [{"role": "user", "content": problem + TAIL}],
        "solution": row["reward_model"]["ground_truth"],
    }


def main():
    import pyarrow.parquet as pq

    rows = pq.read_table(PARQUET).to_pylist()
    out = [convert(r) for r in rows]

    if "--write" not in sys.argv:
        cur = [json.loads(line) for line in open(OUT, encoding="utf-8")]
        bad = [i for i, (a, b) in enumerate(zip(out, cur)) if a != b]
        print(f"parquet {len(out)} 条 / jsonl {len(cur)} 条 / 不一致 {len(bad)} 条")
        if len(out) != len(cur):
            print("❌ 条数不一致")
            sys.exit(1)
        if bad:
            print(f"❌ 首个不一致: 第 {bad[0]} 条")
            sys.exit(1)
        print("✅ 转换规则与已发布 jsonl 完全一致")
        return

    with open(OUT, "w", encoding="utf-8") as f:
        for d in out:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"✅ 写出 {len(out)} 条 -> {OUT}")


if __name__ == "__main__":
    main()
