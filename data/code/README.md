# Code RL Training Data (code_17k)

This dataset trains the Qwen3-4B code specialist with GRPO. It contains 17,398 problems, matching the size of the math training set. The resulting RL model serves as the code teacher in multi-teacher OPD. The metadata version is used in the combined math and code training set.

## Files

| File | Rows | Purpose |
| --- | ---: | --- |
| `code_17k_grpo.jsonl` | 17,398 | Code-only GRPO training. Its fields match the math GRPO schema. |
| `code_17k_grpo_meta.jsonl` | 17,398 | The same problems with `data_source`, `opd_teacher`, and `ground_truth` fields for multi-teacher OPD. |

## Data composition

The four sources contain competition programming problems with natural-language statements and executable test cases. We sample 17,398 problems proportionally across sources.

| Source | Description | Source pool | Sampled |
| --- | --- | ---: | ---: |
| `codecontests` | DeepMind AlphaCode's Code Contests dataset, which includes Codeforces, AtCoder, and CodeChef problems. | 9,639 | 6,634 |
| `taco` | TACO (2023), which aggregates problems from sites including Codeforces, AtCoder, and CodeChef and annotates algorithmic topics and difficulty. | 9,579 | 6,593 |
| `apps` | APPS (Hendrycks et al., 2021), with introductory, interview, and competition difficulty levels. | 3,462 | 2,382 |
| `codeforces` | A separate Codeforces subset with original titles, time limits, and memory limits. | 2,596 | 1,789 |

We deduplicate across sources by hashing each complete problem statement with MD5. We keep problems whose `ground_truth` contains nonempty `inputs` and `outputs` lists of the same length. The resulting pool contains 25,276 problems. We sample without replacement within each source and shuffle with seed 42. The selected problems range from introductory exercises to difficult Division 1 problems.

## Fields

| Field | Description |
| --- | --- |
| `messages[0].content` | The problem statement followed by instructions to solve it in Python and present the code in a fenced Python block. |
| `solution` | A JSON string containing test-case `inputs` and `outputs`. |

The GRPO file contains `messages` and `solution`, following the schema of `dapo_math_17k_grpo.jsonl`. The metadata version adds `data_source` (one of the four sources), `opd_teacher` (set to `code`), and `ground_truth` (a copy of `solution`). Domain-routed training uses `opd_teacher` to select the code teacher. In GeoMix and ProbMix, both teachers score each sample regardless of its tag.

## Grading

The `prime_code` sandbox extracts the Python code block from a completion and runs every test case with a five-second timeout per case. It awards 1 if all cases pass and 0 otherwise. The median is 43 test cases per problem, with a range of 1 to 1,440. For math, `math_verify` checks the answer in `\boxed{}`.

Training problems retain their source formatting.