#!/usr/bin/env python3
"""量化闭环归档漂移巡检（只读）。

1. 锚点：归档 json 的 `anchors` 是否仍命中磁盘行号。
2. 清单：测试名 / 公开项 / 函数名在「归档起点 → HEAD → 工作树」三点间对比，列出被删项。

用法（仓根）：python3 docs/audit/quant/drift_scan.py    退出码 1 = 存在失效锚点。
"""
import collections
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
AUDIT = "docs/audit/2026-12-04-quant-precision-closure.json"

# 锚点组 → 文件；锚点名 → 定位正则（测试由 rstest! 宏声明，按名字整词定位；未列出者按 `fn|struct <锚点名>` 定位）。
ANCHOR_PATHS = {
    "codec.rs": "src/dtype/codec.rs",
    "reference.rs": "src/reference.rs",
    "profile.rs": "src/profile.rs",
    "device/registry.rs": "src/device/registry.rs",
    "device/registry.toml": ".cargo/device/registry.toml",
    "device/operators.toml": ".cargo/device/operators.toml",
    "testkit/cross.rs": "testkit/src/cross.rs",
    "testkit/unit.rs": "testkit/src/unit.rs",
    "verify.toml": ".cargo/testkit/verify.toml",
}
ANCHOR_RULES = {
    "codec.rs": {
        "registry_table": r"^static CODECS",
        "de_q6_k_low_nibble_mask_fix": r"ql\[ql_base \+ l\] & 0xF",
        "test_block_metadata": r"\bcodec_block_metadata_registered\b",
        "test_zero_block": r"\bkquant_roundtrip_zero_block\b",
        "test_reconstruct_pattern": r"\bkquant_roundtrip_reconstructs_pattern\b",
        "test_batch_packable": r"\bquantize_dequant_batch_roundtrip_packable_families\b",
        "test_precision_floor": r"\bkquant_precision_floor_per_family\b",
        "test_precision_signal": r"fn precision_signal",
    },
    "reference.rs": {
        "RefQuantMatmul": r"struct RefQuantMatmul",
        "weight_dequant": r"codec::dequant\(wd, packed",
        "factory_ref_qmatmul": r'\("ref-qmatmul", RefQuantMatmul\)',
        "test_numeric": r"\breference_quant_matmul_numeric\w*",
        "test_packable_families": r"\breference_quant_matmul_packable_families\w*",
        "test_rejects_non_quant": r"\breference_quant_matmul_rejects_non_quant\w*",
    },
    "profile.rs": {"ToleranceSpec": r"^pub struct ToleranceSpec"},
    "device/registry.rs": {
        "counts_assertion": r"assert_eq!\(kernels\.kernels\.len\(\), 40\)",
        "ref_qmatmul_dtypes": r'find\("ref-qmatmul"\)\.dtypes',
    },
    "device/registry.toml": {"ref_qmatmul_dtypes": r'^dtypes = \["q8_0"'},
    "device/operators.toml": {"matmul_dtypes": r'^dtypes = \["f32"'},
    "testkit/cross.rs": {
        "test_quant": r"cross_quant_rows_cover_families_on_reference",
        "run_matrix": r"^pub\(crate\) fn run_matrix",
        "CrossRow": r"^pub\(crate\) struct CrossRow",
    },
    "verify.toml": {"cross_quant": r"^\[\[cross\.quant\]\]"},
}


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout


def source(rev, path):
    if rev is None:
        with open(os.path.join(REPO, path), encoding="utf-8", errors="replace") as handle:
            return handle.read()
    return git("show", f"{rev}:{path}")


def rust_files(rev):
    if rev is None:
        found = []
        for root, dirs, names in os.walk(REPO):
            dirs[:] = [d for d in dirs if d not in ("target", ".git")]
            found += [os.path.relpath(os.path.join(root, n), REPO) for n in names if n.endswith(".rs")]
        return sorted(found)
    return [p for p in git("ls-tree", "-r", "--name-only", rev).splitlines() if p.endswith(".rs")]


def locate(src, group, key):
    pattern = ANCHOR_RULES.get(group, {}).get(key) or r"\b(?:fn|struct|enum|trait)\s+%s\b" % re.escape(key)
    match = re.search(pattern, src, re.M)
    return src.count("\n", 0, match.start()) + 1 if match else None


def scan_anchors():
    with open(os.path.join(REPO, AUDIT), encoding="utf-8") as handle:
        anchors = json.load(handle)["anchors"]
    stale = 0
    for group, items in anchors.items():
        src = source(None, ANCHOR_PATHS[group])
        for key, expected in items.items():
            actual = locate(src, group, key)
            if actual == expected:
                continue
            stale += 1
            print(f"  STALE {group}:{key} 归档 {expected} → 磁盘 {actual}")
    print(f"锚点 {sum(len(v) for v in anchors.values())} 项，失效 {stale}")
    return stale


TEST_ATTR = re.compile(r"#\[\s*(?:\w+::)*test\b[^\]]*\]")
PUB_ITEM = re.compile(
    r"^\s*pub(?:\([^)]*\))?\s+(?:async\s+|const\s+|unsafe\s+)*(?:fn|struct|enum|trait|type|const|static|mod)\s+(\w+)", re.M
)
FN_NAME = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+(\w+)", re.M)


def test_names(src):
    names = set(re.findall(r"rstest!\s*\(\s*(\w+)", src))
    lines = src.splitlines()
    for index, line in enumerate(lines):
        if TEST_ATTR.search(line):
            for follow in lines[index + 1:index + 8]:
                match = re.search(r"\bfn\s+(\w+)", follow)
                if match:
                    names.add(match.group(1))
                    break
    for passed in re.findall(r"names\s*=\s*\(([^)]*)\)", src):  # 宏生成测试按传入名计入
        names.update(re.findall(r"(?<![$:\w])[a-z_][a-z_0-9]*", passed))
    return names


def inventory(rev):
    table = collections.defaultdict(lambda: (set(), set(), set()))
    for path in rust_files(rev):
        src = source(rev, path)
        table[path] = (test_names(src), set(PUB_ITEM.findall(src)), set(FN_NAME.findall(src)))
    return table


def flatten(table, slot):
    return {(path, name) for path, items in table.items() for name in items[slot]}


def scan_inventory(base):
    points = (("起点", inventory(base)), ("HEAD", inventory("HEAD")), ("工作树", inventory(None)))
    labels = ("测试名", "公开项", "函数名")
    for slot, label in enumerate(labels):
        sets = [flatten(table, slot) for _, table in points]
        sizes = "  ".join(f"{name} {len(items)}" for (name, _), items in zip(points, sets))
        lost = (sets[0] - sets[1]) | (sets[1] - sets[2])
        print(f"{label}：{sizes}｜被删 {len(lost)}")
        grouped = collections.defaultdict(list)
        for path, name in sorted(lost):
            stage = "起点→HEAD 已提交" if (path, name) not in sets[1] else "HEAD→工作树 未提交"
            grouped[(stage, path)].append(name)
        for (stage, path), names in sorted(grouped.items()):
            shown = ", ".join(names[:8]) + (" …" if len(names) > 8 else "")
            print(f"  - [{stage}] {path}（{len(names)}）：{shown}")


def main():
    with open(os.path.join(REPO, AUDIT), encoding="utf-8") as handle:
        audit = json.load(handle)
    head = git("rev-parse", "--short", "HEAD").strip()
    print(f"归档起点 {audit['audit_origin_commit']} → HEAD {head} → 工作树")
    stale = scan_anchors()
    scan_inventory(audit["audit_origin_commit"])
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
