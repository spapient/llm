#!/usr/bin/env python3
"""P0 补充测绘：S1 分派面行数、单实现契约、函数粒度、同名辅助跨模块。"""
import os, re, collections, json

ROOT = '/Users/fei/Documents/llm'
ROOTS = ['src', 'xtask/src', 'testkit/src', 'agent/src']

def files():
    out = []
    for d in ROOTS:
        for dp, _, fns in os.walk(os.path.join(ROOT, d)):
            if '/target' in dp: continue
            for f in fns:
                if f.endswith('.rs'): out.append(os.path.join(dp, f))
    return sorted(out)

def strip(src):
    out=[]; i=0; n=len(src)
    while i<n:
        c=src[i]
        if c=='/' and i+1<n and src[i+1]=='/':
            while i<n and src[i]!='\n': i+=1
        elif c=='/' and i+1<n and src[i+1]=='*':
            i+=2
            while i+1<n and not(src[i]=='*' and src[i+1]=='/'): i+=1
            i+=2
        elif c=='"':
            j=i+1
            while j<n:
                if src[j]=='\\': j+=2; continue
                if src[j]=='"': j+=1; break
                j+=1
            out.append(' '*(j-i)); i=j
        else:
            out.append(c); i+=1
    return ''.join(out)

fs = files()
src = {}

print('== A. S1 分派面：match 块内按枚举族展开的行数 ==')
fam_re = re.compile(r'\b([A-Z][A-Za-z0-9]*)::')
tot_dispatch = collections.Counter()
per_file = collections.defaultdict(collections.Counter)
for f in fs:
    rel = os.path.relpath(f, ROOT)
    text = strip(open(f, encoding='utf-8', errors='replace').read())
    lines = text.split('\n')
    i = 0
    while i < len(lines):
        if re.match(r'\s*match\b', lines[i]) and '{' in lines[i] or re.match(r'\s*match\b', lines[i]):
            depth = 0; started = False; j = i; body = []
            while j < len(lines):
                depth += lines[j].count('{') - lines[j].count('}')
                if '{' in lines[j]: started = True
                body.append(lines[j])
                if started and depth <= 0: break
                j += 1
            fams = collections.Counter(m.group(1) for m in fam_re.finditer('\n'.join(body)))
            fams.pop('Self', None)
            fams.pop('Some', None); fams.pop('None', None); fams.pop('Ok', None); fams.pop('Err', None)
            if fams:
                top, cnt = fams.most_common(1)[0]
                if cnt >= 3:
                    tot_dispatch[top] += len(body)
                    per_file[rel][top] += len(body)
            i = j + 1
        else:
            i += 1
print(f'{"枚举族":22s} {"分派块总行":>10s}')
for k, v in tot_dispatch.most_common(14):
    print(f'{k:22s} {v:10d}')
print(f'合计 {sum(tot_dispatch.values())} 行（占 src 生产段 {sum(tot_dispatch.values())/44054:.1%}）')
print('--- 分派面最大的文件 ---')
rank = sorted(((sum(c.values()), f, c) for f, c in per_file.items()), reverse=True)[:10]
for tot, f, c in rank:
    print(f'{tot:6d}  {f}  ' + ', '.join(f'{k}:{v}' for k, v in c.most_common(4)))

print('\n== B. 契约实现数（单实现 trait = S4 薄壳候选）==')
traits = collections.defaultdict(list)
impls = collections.Counter()
for f in fs:
    rel = os.path.relpath(f, ROOT)
    text = strip(open(f, encoding='utf-8', errors='replace').read())
    for m in re.finditer(r'\bpub\s+trait\s+([A-Za-z_]\w*)', text):
        traits[m.group(1)].append(rel)
    for m in re.finditer(r'\bimpl(?:<[^>]*>)?\s+([A-Za-z_]\w*)\s+for\s+', text):
        impls[m.group(1)] += 1
single = [(k, impls[k], v[0]) for k, v in traits.items() if impls[k] <= 1]
zero = [(k, v[0]) for k, v in traits.items() if impls[k] == 0]
print(f'pub trait 总数 {len(traits)}；0 实现 {len(zero)}；1 实现 {len(single)}')
print('--- 0 实现 ---')
for k, f in zero[:20]: print(f'    {k:28s} {f}')
print('--- 1 实现（抽 20）---')
for k, n, f in single[:20]: print(f'    {k:28s} impl×{n}  {f}')

print('\n== C. 函数粒度（>120 行的长函数 = 职责混杂信号）==')
pat = re.compile(r'^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern\s+"[^"]*"\s+)?fn\s+([A-Za-z_]\w*)')
longs = []
count = collections.Counter()
for f in fs:
    rel = os.path.relpath(f, ROOT)
    lines = open(f, encoding='utf-8', errors='replace').read().split('\n')
    i = 0
    while i < len(lines):
        m = pat.match(lines[i])
        if m:
            depth = 0; started = False; j = i
            while j < len(lines):
                depth += lines[j].count('{') - lines[j].count('}')
                if '{' in lines[j]: started = True
                if started and depth <= 0: break
                j += 1
            ln = j - i + 1
            count[rel] += 1
            if ln >= 120: longs.append((ln, rel, i + 1, m.group(1)))
            i = j + 1
        else:
            i += 1
print(f'函数总数 {sum(count.values())}；≥120 行 {len(longs)} 个，合计 {sum(x[0] for x in longs)} 行')
for ln, rel, no, nm in sorted(longs, reverse=True)[:15]:
    print(f'    {ln:5d} 行  {rel}:{no}  {nm}')

print('\n== D. 同名函数跨模块（潜在重复语义）==')
byname = collections.defaultdict(set)
for f in fs:
    rel = os.path.relpath(f, ROOT)
    text = strip(open(f, encoding='utf-8', errors='replace').read())
    for m in re.finditer(r'\bfn\s+([A-Za-z_]\w*)', text):
        byname[m.group(1)].add(rel)
multi = [(k, v) for k, v in byname.items() if len({os.path.dirname(x) for x in v}) >= 3 and len(k) > 3]
multi.sort(key=lambda kv: -len(kv[1]))
for k, v in multi[:18]:
    print(f'    {k:26s} {len(v):2d} 文件  ' + ', '.join(sorted({os.path.dirname(x) for x in v})[:5]))
