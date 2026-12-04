#!/usr/bin/env python3
"""P0.5 建尺补采：§2 口径中现有 `cargo xtask audit --json` 尚未产出、但可本机只读采集的字段。

采集项（全部只读，不改业务代码；口径在 P0.5 冻结）：
  - string_dispatch : C2 禁字符串分派。backend/dtype/op 名称字符串字面量出现在
                      注册表/装配器模块之外的 match/if 条件中的计数与锚点。
  - undocumented_pub: pub 项定义行之前无连续 `///` 文档注释的计数（Q3）。
  - untested_pub    : pub 项名字未在任何文件的测试段出现的计数（Q3 / T1 每 pub≥1 test）。
  - dead_pub        : pub 项在全仓除定义行外引用为 0 的计数（Q5 / M5）。
  - L_test          : 测试手写行（文件内 #[cfg(test)] 段 + testkit 测试段），M1 单列只增不减。

用法: python3 scan_gaps.py <repo_root>   (输出 JSON 到 stdout)
"""
import os, re, json, sys, collections

ROOT = sys.argv[1] if len(sys.argv) > 1 else '/Users/fei/Documents/llm'
ROOTS = ['src', 'xtask/src', 'testkit/src', 'agent/src']

# 注册表 / 装配器模块：C2 允许 backend/dtype/op 名称分派的唯一位置。
REGISTRY_FILES = {
    'src/registry.rs', 'src/device/registry.rs', 'src/nn/registry.rs',
    'src/nn/assembly.rs', 'src/nn/kind.rs', 'src/api/dispatch.rs',
    'src/api/contract.rs', 'src/prof/operator.rs', 'src/reference.rs',
}

# C2 关注的分派轴字面量（后端 / dtype / op 名）。
BACKEND = ['cuda', 'musa', 'rocm', 'opencl', 'vulkan', 'sycl', 'metal', 'metal-mps', 'cpu', 'remote']
DTYPE = ['f32', 'f16', 'bf16', 'f64', 'q4', 'q8', 'q4k', 'q6k', 'q8_0', 'q4_0']
OP = ['matmul', 'softmax', 'rms_norm', 'layer_norm', 'silu', 'gelu', 'argmax', 'embedding']
DISPATCH_LITERALS = set(BACKEND + DTYPE + OP)


def files():
    out = []
    for d in ROOTS:
        base = os.path.join(ROOT, d)
        if not os.path.isdir(base):
            continue
        for dp, _, fns in os.walk(base):
            if '/target' in dp:
                continue
            for f in fns:
                if f.endswith('.rs') and not f.endswith('.gen.rs'):
                    out.append(os.path.join(dp, f))
    return sorted(out)


def strip_comments_strings(src):
    """去注释与字符串体，保留代码骨架（用于 match/if 条件与引用计数）。"""
    out = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == '/' and i + 1 < n and src[i+1] == '/':
            while i < n and src[i] != '\n':
                i += 1
        elif c == '/' and i + 1 < n and src[i+1] == '*':
            i += 2
            while i + 1 < n and not (src[i] == '*' and src[i+1] == '/'):
                i += 1
            i += 2
        elif c == '"':
            out.append('""')
            i += 1
            while i < n and src[i] != '"':
                if src[i] == '\\':
                    i += 1
                i += 1
            i += 1
        else:
            out.append(c)
            i += 1
    return ''.join(out)


def test_flags(lines):
    """标记每行是否处于 #[cfg(test)] 段（简单括号配平）。"""
    flags = [False] * len(lines)
    depth = 0
    in_test = False
    test_depth = 0
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not in_test and (s.startswith('#[cfg(test)]') or s.startswith('mod tests')):
            if s.startswith('mod tests') or 'cfg(test)' in s:
                in_test = True
                test_depth = depth
        flags[i] = in_test
        depth += ln.count('{') - ln.count('}')
        if in_test and depth <= test_depth and ('}' in ln):
            in_test = False
    return flags


PUB_RE = re.compile(r'^\s*pub(?:\([^)]*\))?\s+(?:async\s+)?(?:unsafe\s+)?(?:fn|struct|enum|trait|const|type|mod|union)\s+([A-Za-z_]\w*)')


def main():
    fs = files()
    raw = {f: open(f, encoding='utf-8', errors='replace').read() for f in fs}
    stripped = {f: strip_comments_strings(raw[f]) for f in fs}
    rel = {f: os.path.relpath(f, ROOT) for f in fs}

    # ── string_dispatch：非注册表文件中 match/if 条件里的分派轴字面量 ──
    dispatch_hits = []
    lit_re = re.compile(r'(?:==|!=|match|if)\s*[^"\n]*"(' + '|'.join(re.escape(x) for x in sorted(DISPATCH_LITERALS)) + r')"')
    for f in fs:
        r = rel[f]
        if r in REGISTRY_FILES or not r.startswith('src/'):
            continue
        for no, ln in enumerate(raw[f].split('\n')):
            if lit_re.search(ln):
                dispatch_hits.append((r, no + 1, ln.strip()[:80]))

    # ── pub 项：文档 / 测试触达 / 死引用 ──
    undocumented, untested, dead = [], [], []
    # 汇总所有测试段文本（用于测试触达判定）
    test_corpus = []
    for f in fs:
        lines = raw[f].split('\n')
        flags = test_flags(lines)
        for i, ln in enumerate(lines):
            if flags[i]:
                test_corpus.append(ln)
    test_text = '\n'.join(test_corpus)

    for f in fs:
        lines = raw[f].split('\n')
        flags = test_flags(lines)
        for i, ln in enumerate(lines):
            if flags[i]:
                continue  # 只统计生产段 pub
            m = PUB_RE.match(ln)
            if not m:
                continue
            name = m.group(1)
            # 文档：定义行之前最近的非空行须为 /// 或 #[doc
            j = i - 1
            while j >= 0 and lines[j].strip() == '':
                j -= 1
            documented = j >= 0 and (lines[j].strip().startswith('///') or lines[j].strip().startswith('#[doc'))
            if not documented:
                undocumented.append((rel[f], i + 1, name))
            # 测试触达：名字在任一测试段出现
            if not re.search(r'\b' + re.escape(name) + r'\b', test_text):
                untested.append((rel[f], i + 1, name))
            # 死引用：名字在全仓（去注释字符串后）出现次数 <=1（仅定义处）
            occurrences = 0
            for g in fs:
                occurrences += len(re.findall(r'\b' + re.escape(name) + r'\b', stripped[g]))
            if occurrences <= 1:
                dead.append((rel[f], i + 1, name))

    # ── L_test：测试手写行 ──
    l_test = 0
    l_prod = 0
    for f in fs:
        lines = raw[f].split('\n')
        flags = test_flags(lines)
        for i, ln in enumerate(lines):
            code = strip_comments_strings(ln).strip()
            if not code:
                continue
            if flags[i]:
                l_test += 1
            else:
                l_prod += 1

    out = {
        'root': ROOT,
        'string_dispatch': {'count': len(dispatch_hits),
                            'anchors': [{'file': a, 'line': b, 'text': c} for a, b, c in dispatch_hits[:40]]},
        'undocumented_pub': {'count': len(undocumented),
                             'anchors': [{'file': a, 'line': b, 'name': c} for a, b, c in undocumented[:30]]},
        'untested_pub': {'count': len(untested),
                         'anchors': [{'file': a, 'line': b, 'name': c} for a, b, c in untested[:30]]},
        'dead_pub': {'count': len(dead),
                     'anchors': [{'file': a, 'line': b, 'name': c} for a, b, c in dead[:30]]},
        'L_test_handwritten': l_test,
        'L_prod_scanned': l_prod,
        'note': '临时采集器（P0.5），口径冻结后迁入 xtask audit；正则为近似口径，contract 自证见 canary。',
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
