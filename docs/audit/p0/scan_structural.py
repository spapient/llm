#!/usr/bin/env python3
"""P0 结构测绘：生产/测试切分、结构同构簇、枚举族散布、pub 消费面、双份事实。"""
import os, re, json, collections, hashlib

ROOT = '/Users/fei/Documents/llm'
ROOTS = ['src', 'xtask/src', 'testkit/src', 'agent/src', 'examples', 'fuzz']

def files():
    out = []
    for d in ROOTS:
        for dp, _, fns in os.walk(os.path.join(ROOT, d)):
            if '/target' in dp:
                continue
            for f in fns:
                if f.endswith('.rs'):
                    out.append(os.path.join(dp, f))
    return sorted(out)

def strip_comments_strings(src):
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
        elif c == 'r' and i + 1 < n and src[i+1] in '#"':
            j = i + 1
            hashes = 0
            while j < n and src[j] == '#':
                hashes += 1; j += 1
            if j < n and src[j] == '"':
                j += 1
                end = '"' + '#' * hashes
                k = src.find(end, j)
                k = n if k < 0 else k + len(end)
                out.append(' ' * (k - i)); i = k
            else:
                out.append(c); i += 1
        elif c == '"':
            j = i + 1
            while j < n:
                if src[j] == '\\':
                    j += 2; continue
                if src[j] == '"':
                    j += 1; break
                j += 1
            out.append(' ' * (j - i)); i = j
        elif c == "'":
            m = re.match(r"'(\\.|[^\\'])'", src[i:])
            if m:
                out.append(' ' * len(m.group(0))); i += len(m.group(0))
            else:
                out.append(c); i += 1
        else:
            out.append(c); i += 1
    return ''.join(out)

KEYWORDS = set('''fn let mut if else match for while loop return impl self Self struct enum trait where
pub use mod crate super as in ref const static unsafe move dyn async await Some None Ok Err true false
break continue type extern cfg feature test'''.split())

TOK = re.compile(r'[A-Za-z_][A-Za-z0-9_]*|\d+\.\d+|\d+|::|->|=>|[-+*/%<>=!&|^.,;:(){}\[\]]')

def norm_tokens(code):
    toks = TOK.findall(code)
    out = []
    for t in toks:
        if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', t):
            out.append(t if t in KEYWORDS else 'I')
        elif re.fullmatch(r'\d+(\.\d+)?', t):
            out.append('N')
        else:
            out.append(t)
    return out

def shingles(toks, k=5):
    return {hash(tuple(toks[i:i+k])) for i in range(max(0, len(toks) - k + 1))}

def split_prod_test(lines):
    """返回 bool 列表：True=测试段。按 #[cfg(test)] 后开启的块整段计。"""
    is_test = [False] * len(lines)
    depth = 0
    pending = False
    test_depth = None
    for idx, line in enumerate(lines):
        if re.match(r'\s*#\[cfg\(test\)\]', line):
            pending = True
        depth_before = depth
        depth += line.count('{') - line.count('}')
        if pending and re.search(r'\b(mod|fn)\b', line) and '{' in line:
            test_depth = depth_before
            pending = False
        if test_depth is not None:
            if depth > test_depth or (depth == test_depth and '{' not in line):
                is_test[idx] = True
            if depth <= test_depth and idx > 0 and test_depth is not None:
                is_test[idx] = True
                test_depth = None
    return is_test

def extract_fns(text):
    """粗粒度提取 fn 体：返回 [(name, start_line, end_line, body_text)]"""
    lines = text.split('\n')
    out = []
    i = 0
    pat = re.compile(r'^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern\s+"[^"]*"\s+)?fn\s+([A-Za-z_]\w*)')
    while i < len(lines):
        m = pat.match(lines[i])
        if m:
            depth = 0
            started = False
            start = i
            body = []
            j = i
            while j < len(lines):
                depth += lines[j].count('{') - lines[j].count('}')
                if '{' in lines[j]:
                    started = True
                body.append(lines[j])
                if started and depth <= 0:
                    break
                j += 1
            out.append((m.group(1), start + 1, j + 1, '\n'.join(body)))
            i = j + 1
        else:
            i += 1
    return out

def main():
    fs = files()
    total_prod = total_test = 0
    prod_by_mod = collections.Counter()
    test_by_mod = collections.Counter()
    raw = {}
    for f in fs:
        text = open(f, encoding='utf-8', errors='replace').read()
        raw[f] = text
        lines = text.split('\n')
        flags = split_prod_test(lines)
        prod = sum(1 for l, t in zip(lines, flags) if not t and l.strip())
        test = sum(1 for l, t in zip(lines, flags) if t and l.strip())
        rel = os.path.relpath(f, ROOT)
        parts = rel.split('/')
        mod = parts[1] if parts[0] == 'src' and len(parts) > 2 else (parts[0] if parts[0] != 'src' else os.path.basename(f)[:-3])
        total_prod += prod; total_test += test
        prod_by_mod[mod] += prod; test_by_mod[mod] += test

    print('== 1. 生产/测试切分 ==')
    print(f'生产非空行 {total_prod}  文件内测试非空行 {total_test}  占比 {total_test/(total_prod+total_test):.1%}')
    print(f'{"模块":22s} {"生产":>7s} {"测试":>7s} {"测试占比":>8s}')
    for m in sorted(prod_by_mod, key=lambda x: -prod_by_mod[x])[:24]:
        p, t = prod_by_mod[m], test_by_mod[m]
        print(f'{m:22s} {p:7d} {t:7d} {t/(p+t) if p+t else 0:8.1%}')

    print('\n== 2. 结构同构簇（归一化后 5-gram Jaccard ≥0.80，体长 ≥10 行）==')
    fns = []
    for f in fs:
        rel = os.path.relpath(f, ROOT)
        if not (rel.startswith('src/') or rel.startswith('testkit/') or rel.startswith('xtask/') or rel.startswith('agent/')):
            continue
        text = strip_comments_strings(raw[f])
        lines = text.split('\n')
        flags = split_prod_test(lines)
        for no, line in enumerate(lines):
            if flags[no]:
                lines[no] = ''
        for name, s, e, body in extract_fns('\n'.join(lines)):
            toks = norm_tokens(body)
            if len(toks) < 40:
                continue
            fns.append({'file': rel, 'name': name, 'start': s, 'end': e,
                        'lines': e - s + 1, 'tok': len(toks), 'sh': shingles(toks)})
    idx = collections.defaultdict(list)
    for k, fn in enumerate(fns):
        for h in fn['sh']:
            idx[h].append(k)
    pairs = set()
    for h, ks in idx.items():
        if len(ks) > 40:
            continue
        for a in range(len(ks)):
            for b in range(a + 1, len(ks)):
                pairs.add((ks[a], ks[b]))
    edges = []
    for a, b in pairs:
        A, B = fns[a], fns[b]
        if min(A['tok'], B['tok']) / max(A['tok'], B['tok']) < 0.6:
            continue
        if A['file'] == B['file'] and abs(A['start'] - B['start']) < 3:
            continue
        inter = len(A['sh'] & B['sh'])
        sim = inter / len(A['sh'] | B['sh'])
        if sim >= 0.80:
            edges.append((sim, a, b))
    parent = list(range(len(fns)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry: parent[ry] = rx
    for sim, a, b in edges:
        union(a, b)
    clusters = collections.defaultdict(list)
    for sim, a, b in edges:
        clusters[find(a)].append(sim)
    groups = collections.defaultdict(list)
    for k, fn in enumerate(fns):
        r = find(k)
        if r in clusters:
            groups[r].append(fn)
    ranked = sorted(groups.values(), key=lambda g: -(len(g) - 1) * min(x['lines'] for x in g))
    saved = 0
    for g in ranked:
        mins = min(x['lines'] for x in g)
        gain = (len(g) - 1) * max(0, mins - 6)
        saved += gain
        print(f'簇 x{len(g)} 最小体 {mins} 行 预计可消 {gain} 行')
        for x in sorted(g, key=lambda y: -y['lines'])[:6]:
            print(f'    {x["file"]}:{x["start"]}-{x["end"]}  {x["name"]}  ({x["lines"]} 行)')
    print(f'合计 {len(ranked)} 簇，预计可消 {saved} 行')

    print('\n== 3. 枚举族散布（同族变体跨文件出现 => S1 笛卡尔积）==')
    fam = collections.defaultdict(lambda: collections.defaultdict(set))
    for f in fs:
        rel = os.path.relpath(f, ROOT)
        text = strip_comments_strings(raw[f])
        for m in re.finditer(r'\b([A-Z][A-Za-z0-9]*)::([A-Z][A-Za-z0-9_]*)\b', text):
            fam[m.group(1)][rel].add(m.group(2))
    stats = []
    for k, v in fam.items():
        variants = set().union(*v.values())
        if len(variants) >= 6 and len(v) >= 2:
            stats.append((len(v), len(variants), k, v))
    stats.sort(reverse=True)
    for nf, nv, k, v in stats[:14]:
        print(f'{k:26s} 变体{nv:3d} 跨{nf:3d}文件  合计引用{sum(len(x) for x in v.values()):4d}')
        top = sorted(v.items(), key=lambda kv: -len(kv[1]))[:5]
        print('    ' + '; '.join(f'{os.path.basename(f)}:{len(s)}' for f, s in top))

    print('\n== 4. 配置矩阵（cfg(feature) 分布）==')
    cfg = collections.Counter()
    cfg_files = collections.defaultdict(set)
    for f in fs:
        rel = os.path.relpath(f, ROOT)
        for m in re.finditer(r'cfg\(feature\s*=\s*"([^"]+)"\)', raw[f]):
            cfg[m.group(1)] += 1
            cfg_files[m.group(1)].add(rel)
    for k, c in cfg.most_common(18):
        print(f'{k:12s} {c:4d} 处 / {len(cfg_files[k]):3d} 文件')

    print('\n== 5. pub 消费面（生产段引用次数 <=1 视为薄壳候选）==')
    decl = re.compile(r'^\s*pub\s+(?:fn|struct|enum|trait|const|type)\s+([A-Za-z_]\w*)')
    items = []
    for f in fs:
        rel = os.path.relpath(f, ROOT)
        for no, line in enumerate(raw[f].split('\n'), 1):
            m = decl.match(line)
            if m:
                items.append((rel, no, m.group(1), line.strip()[:70]))
    allnames = collections.Counter()
    for f in fs:
        text = strip_comments_strings(raw[f])
        for m in re.finditer(r'[A-Za-z_]\w*', text):
            allnames[m.group(0)] += 1
    weak = [(r, n, nm, s) for (r, n, nm, s) in items if allnames[nm] <= 1]
    weak_same = [(r, n, nm, s) for (r, n, nm, s) in items if allnames[nm] == 2]
    print(f'pub 声明总数 {len(items)}；全仓仅出现 1 次（零外部引用）{len(weak)}；仅 2 次 {len(weak_same)}')
    for r, n, nm, s in weak[:25]:
        print(f'    {r}:{n}  {s}')
    print('   --- 仅 2 次（单消费候选，抽 12 条）---')
    for r, n, nm, s in weak_same[:12]:
        print(f'    {r}:{n}  {s}')

    print('\n== 6. 双份事实（同一字面量同时出现在代码与 .cargo TOML）==')
    code_lit = collections.Counter()
    for f in fs:
        rel = os.path.relpath(f, ROOT)
        if not rel.startswith('src/'):
            continue
        text = raw[f]
        for m in re.finditer(r'"([A-Za-z_][A-Za-z0-9_.\-]{4,})"', text):
            code_lit[m.group(1)] += 1
    toml_text = []
    for dp, _, fns2 in os.walk(os.path.join(ROOT, '.cargo')):
        for f in fns2:
            if f.endswith('.toml'):
                try:
                    toml_text.append(open(os.path.join(dp, f), encoding='utf-8', errors='replace').read())
                except OSError:
                    pass
    blob = '\n'.join(toml_text)
    both = [(lit, c) for lit, c in code_lit.items() if re.search(r'\b' + re.escape(lit) + r'\b', blob)]
    both.sort(key=lambda x: -x[1])
    print(f'代码字面量 {len(code_lit)} 种；与 TOML 同现 {len(both)} 种；同现且代码内 ≥2 次 {sum(1 for _, c in both if c >= 2)} 种')
    print('    ' + ', '.join(f'{l}({c})' for l, c in both[:18]))

    print('\n== 7. 生产段红线锚点 ==')
    for pat, label in [(r'\.unwrap\(\)', 'unwrap'), (r'\.expect\(', 'expect'), (r'\bpanic!', 'panic')]:
        hits = []
        for f in fs:
            rel = os.path.relpath(f, ROOT)
            if not rel.startswith('src/'):
                continue
            lines = raw[f].split('\n')
            flags = split_prod_test(lines)
            for no, line in enumerate(lines):
                if flags[no]:
                    continue
                s = strip_comments_strings(line)
                if re.search(pat, s):
                    hits.append((rel, no + 1, line.strip()[:70]))
        print(f'{label}: {len(hits)} 处')
        for h in hits[:8]:
            print(f'    {h[0]}:{h[1]}  {h[2]}')

if __name__ == '__main__':
    main()
