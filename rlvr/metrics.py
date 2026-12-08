"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_finite_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, and k must be ints")
    if n < 1 or not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, and families must be dicts")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b, and families must be non-empty dicts with identical keys")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters must be a positive int")
    if type(seed) is not int:
        raise ValueError("seed must be an int")

    by_family: dict[str, list[float]] = defaultdict(list)
    deltas_all: list[float] = []
    for task_id in sorted(a):
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("Task ID must be a non-empty str")
        val_a = a[task_id]
        val_b = b[task_id]
        fam = families[task_id]
        if not _is_finite_number(val_a) or not _is_finite_number(val_b):
            raise ValueError("Scores in a and b must be finite numbers")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("Family name must be a non-empty str")
        delta = float(val_a) - float(val_b)
        by_family[fam].append(delta)
        deltas_all.append(delta)

    point_estimate = sum(deltas_all) / len(deltas_all)
    family_groups = [by_family[fam] for fam in sorted(by_family)]
    total_n = len(deltas_all)

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for group in family_groups:
            m = len(group)
            for _ in range(m):
                total += group[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return float(point_estimate), float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _aggregate_group(group_rows: list[dict], by_id: dict[str, list[dict]], k_list: tuple[int, ...]) -> dict:
    total = len(group_rows)
    greedy_rows = [row for row in group_rows if row["greedy"]]
    result = {}
    for k in k_list:
        scores = [
            pass_at_k(
                sum(1 for r in id_rows if not r["greedy"]),
                sum(r["correct"] for r in id_rows if not r["greedy"]),
                k,
            )
            for id_rows in by_id.values()
        ]
        result[f"pass_at_{k}"] = sum(scores) / len(scores)
    result["greedy_accuracy"] = sum(r["correct"] for r in greedy_rows) / len(greedy_rows)
    result["format_rate"] = sum(1 for r in group_rows if r["formatted"]) / total
    result["truncation_rate"] = sum(1 for r in group_rows if r["truncated"]) / total
    result["mean_length"] = sum(r["length"] for r in group_rows) / total
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(k_list, (list, tuple)) or not k_list:
        raise ValueError("k_list must be a non-empty sequence of positive ints")
    if any(type(k) is not int or k < 1 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list must contain unique positive ints")
    k_tuple = tuple(k_list)

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = defaultdict(list)
    by_ckpt_id: dict[tuple[str, str], list[dict]] = defaultdict(list)
    pair_family: dict[tuple[str, str], str] = {}
    seen_sample_idx: set[tuple[str, str, int]] = set()

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not isinstance(ckpt, str) or not ckpt.strip():
            raise ValueError("checkpoint must be a non-empty str")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("family must be a non-empty str")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("id must be a non-empty str")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted, and truncated must be bools")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if type(length) is not int or length < 0:
            raise ValueError("length must be a non-negative int")

        pair = (ckpt, task_id)
        if pair in pair_family and pair_family[pair] != fam:
            raise ValueError(f"Inconsistent family for {pair}")
        pair_family[pair] = fam

        key = (ckpt, task_id, sample_idx)
        if key in seen_sample_idx:
            raise ValueError(f"Duplicate sample_idx for {pair}: {sample_idx}")
        seen_sample_idx.add(key)

        by_ckpt[ckpt].append(row)
        by_ckpt_id[pair].append(row)

    max_k = max(k_tuple)
    for pair, pair_rows in by_ckpt_id.items():
        greedy_count = sum(1 for r in pair_rows if r["greedy"])
        sampled_count = len(pair_rows) - greedy_count
        if greedy_count != 1 or sampled_count < 1:
            raise ValueError(f"Each (checkpoint, id) must have 1 greedy and >=1 sampled row: {pair}")
        if max_k > sampled_count:
            raise ValueError(f"k={max_k} exceeds sampled count {sampled_count} for {pair}")

    summary: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt):
        ckpt_rows = by_ckpt[ckpt]
        ckpt_by_id: dict[str, list[dict]] = defaultdict(list)
        by_fam_rows: dict[str, list[dict]] = defaultdict(list)
        by_fam_id: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
        for row in ckpt_rows:
            ckpt_by_id[row["id"]].append(row)
            by_fam_rows[row["family"]].append(row)
            by_fam_id[row["family"]][row["id"]].append(row)

        entry = _aggregate_group(ckpt_rows, ckpt_by_id, k_tuple)
        entry["by_family"] = {
            fam: _aggregate_group(by_fam_rows[fam], by_fam_id[fam], k_tuple)
            for fam in sorted(by_fam_rows)
        }
        summary[ckpt] = entry

    return summary
