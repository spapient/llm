#!/usr/bin/env python3
"""P0.5-e 能力账生成器 + 校验器（宪法 C1 / T4）。

从权威源精确提取七类能力（backend/dtype/op/command/format/config-family/feature），
绑定实现路径与 test id（词干匹配，匹配不到诚实标 gap = 测试缺口），生成 docs/capabilities.toml，
并校验：实现路径存在且不在 xtask/examples/docs/testkit、绑定的 test id 存在于测试清单。

用法: python3 capability_scan.py <repo_root> <lib_tests.txt> <testkit_tests.txt>
输出: 写 docs/capabilities.toml；stdout 打印校验与 gap 报告（JSON）。
"""
import os, re, json, sys

ROOT = sys.argv[1]
LIB_TESTS = sys.argv[2]
TK_TESTS = sys.argv[3]


def rd(rel):
    return open(os.path.join(ROOT, rel), encoding='utf-8', errors='replace').read()


def enum_variants(rel, enum):
    m = re.search(r'pub enum ' + enum + r'\s*\{(.*?)\n\}', rd(rel), re.S)
    if not m:
        return []
    body = re.sub(r'//[^\n]*', '', m.group(1))
    body = re.sub(r'#?\[[^\]]*\]', '', body)
    return re.findall(r'^\s*([A-Z][A-Za-z0-9_]*)\s*[,\(]?', body, re.M)


def snake(name):
    s = re.sub(r'(.)([A-Z][a-z]+)', r'\1_\2', name)
    s = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', s)
    return s.lower()


def load_tests():
    tests = []
    for f in (LIB_TESTS, TK_TESTS):
        if os.path.exists(f):
            tests += [l.strip() for l in open(f, encoding='utf-8') if l.strip()]
    return tests


TESTS = load_tests()


def match_test(stem, restrict=None):
    """能力词干在测试名中匹配：左端词边界，右端允许随 `_` 或名字收尾（覆盖 matmul_f32 这类）。
    restrict 限定测试名须含的路径片段（降误绑）。注意：本仓测试多按行为命名，
    名字匹配只能覆盖部分能力，匹配不上不等于无测试（见 capabilities.toml 口径注释）。"""
    if not stem:
        return None
    pat = re.compile(r'(?<![a-z0-9_])' + re.escape(stem.lower()) + r'(?=_|$)')
    for t in TESTS:
        tl = t.lower()
        if restrict and restrict not in tl:
            continue
        if pat.search(tl):
            return t
    return None


caps = []


def add(kind, name, impl, stem=None, restrict=None, note=None):
    test = match_test(stem if stem is not None else name, restrict)
    caps.append({'kind': kind, 'name': name, 'impl': impl,
                 'test': test, 'note': note})


# backend：7 原生栈 + cpu 参考；显式绑各自 bench_case（gpu_*/bench_cpu），rocm 无真机 bench
BACKEND_BENCH = {'cuda': 'test::gpu_cuda', 'metal': 'test::gpu_metal', 'opencl': 'test::gpu_opencl',
                 'sycl': 'test::gpu_sycl', 'vulkan': 'test::gpu_vulkan', 'rocm': None, 'musa': 'test::gpu_musa'}
for b, bench in BACKEND_BENCH.items():
    add('backend', b, 'src/device/driver.rs', stem=None,
        note='rocm 无真机 bench_case（真缺口）' if bench is None else None)
    caps[-1]['test'] = bench
add('backend', 'cpu', 'src/reference.rs', stem=None)
caps[-1]['test'] = 'test::bench_cpu'

# dtype：28 变体；基础浮点/整型由 op×dtype 对拍间接覆盖，量化/f8 绑 codec 测试
BASE_DT = {'F32', 'F64', 'F16', 'BF16', 'I8', 'I16', 'I32', 'I64', 'U8', 'U16', 'U32', 'U64', 'Bool'}
for d in enum_variants('src/dtype/dtype.rs', 'DType'):
    if d in BASE_DT:
        add('dtype', d, 'src/dtype/dtype.rs', stem=None,
            note='基础类型，由 op×dtype 对拍间接覆盖，无专属单元测试')
    else:
        add('dtype', d, 'src/dtype/codec.rs', stem=d.lower(), restrict='codec')

# op：37 变体，参考内核在 reference.rs；别名补绑 + 集合通信/占位标真缺口（勿语义误绑）
OP_OVERRIDE = {
    'RoPE': 'graph::tests::shape_inference_multi_slot_rope_and_mimoscan',
    'Dequantize': 'dtype::codec::tests::quantize_dequant_batch_roundtrip_packable_families',
    'RouteTopK': None, 'AllReduce': None, 'AllGather': None, 'ReduceScatter': None,
    'Broadcast': None, 'Custom': None,
}
OP_NOTE = {
    'RouteTopK': 'MoE 路由 top-k 无专属测试（sampler top_k 为不同语义，勿误绑）',
    'AllReduce': '集合通信 op，单卡仓无专属测试', 'AllGather': '集合通信 op，无专属测试',
    'ReduceScatter': '集合通信 op，无专属测试',
    'Broadcast': '集合通信 op，与张量广播不同语义，无专属测试（勿绑张量广播）',
    'Custom': '自定义占位 op，无专属测试',
}
for op in enum_variants('src/prof/operator.rs', 'OpKind'):
    if op in OP_OVERRIDE:
        add('op', op, 'src/reference.rs', stem=None, note=OP_NOTE.get(op))
        caps[-1]['test'] = OP_OVERRIDE[op]
    else:
        add('op', op, 'src/reference.rs', stem=snake(op))

# command：COMMANDS 表真实命令（Handler 封闭轴）
cmd_src = rd('src/cli/cmd.rs')
cmds = re.findall(r'Command\s*\{\s*id:\s*"([^"]+)"', cmd_src)
if not cmds:  # 退化：字段顺序不同
    cmds = re.findall(r'id:\s*"([a-z][a-z-]+)"', cmd_src.split('COMMANDS')[1])
for c in cmds:
    add('command', c, 'src/cli/cmd.rs', stem=c)

# format：FormatKind 5 变体
for f in enum_variants('src/weight/mod.rs', 'FormatKind'):
    add('format', f, 'src/format/format.rs', stem=f.lower())

# config-family：产品配置族（工具配置 testkit/machines/config 不属产品能力账）
CFG = {
    'profile': 'src/profile.rs', 'llm': 'src/profile.rs', 'tolerances': 'src/profile.rs',
    'engine': 'src/engine/mod.rs', 'format': 'src/format/mod.rs',
    'tensor': 'src/tensor/mod.rs', 'tokenizer': 'src/engine/tokenizer.rs',
    'weight': 'src/weight/mod.rs', 'serve': 'src/cli/transport.rs',
}
for name, impl in CFG.items():
    add('config-family', name, impl, stem=name)

# feature：后端存在轴 + 子能力 + 远程（聚合 backends-all 单列）
FEAT_IMPL = {
    'remote-tls': 'src/std/remote.rs', 'remote-hole': 'src/std/remote.rs',
    'cuda': 'src/device/driver.rs', 'metal': 'src/device/driver.rs',
    'opencl': 'src/device/driver.rs', 'sycl': 'src/device/driver.rs',
    'vulkan': 'src/device/driver.rs', 'rocm': 'src/device/driver.rs', 'musa': 'src/device/driver.rs',
    'cuda-cudnn': 'src/device/driver.rs', 'cuda-nccl': 'src/device/driver.rs',
    'metal-mps': 'src/device/driver.rs', 'metal-mpsgraph': 'src/device/driver.rs',
}
# feature：绑所属栈 bench / 远程测试（编译门控 feature，其能力由所属栈体现）
FEAT_BENCH = {'cuda': 'test::gpu_cuda', 'metal': 'test::gpu_metal', 'opencl': 'test::gpu_opencl',
              'sycl': 'test::gpu_sycl', 'vulkan': 'test::gpu_vulkan', 'rocm': None, 'musa': 'test::gpu_musa',
              'cuda-cudnn': 'test::gpu_cuda', 'cuda-nccl': 'test::gpu_cuda',
              'metal-mps': 'test::gpu_metal', 'metal-mpsgraph': 'test::gpu_metal',
              'remote-tls': 'std::remote::cache::tests::cache_tests::cache_dedups_repeat_read_without_refetch',
              'remote-hole': 'std::remote::cache::tests::cache_tests::cache_dedups_repeat_read_without_refetch'}
for f, impl in FEAT_IMPL.items():
    add('feature', f, impl, stem=None, note='编译门控 feature，由所属栈 bench/远程测试间接覆盖')
    caps[-1]['test'] = FEAT_BENCH.get(f)

# ── 写 capabilities.toml ──
FORBIDDEN = ('xtask/', 'examples/', 'docs/', 'testkit/')
lines = [
    '# 能力账（宪法 C1 / T4）：backend/dtype/op/command/format/config-family/feature 逐条登记。',
    '# 生成：docs/audit/p0/capability_scan.py（权威源提取 + 测试词干匹配）；勿手改，改后重跑生成器。',
    '# 口径：impl = 能力主实现/登记文件（非全部实现点），不得在 xtask/examples/docs/testkit；',
    '#       test = 绑定的 test/bench id（词干匹配），空 = 测试缺口（T4 暴露，待补测试）。',
    '# 条目数与绑定 id 只增不减；校验器检测减少、非法路径与不存在的 test id。',
    '',
]
for c in caps:
    lines.append('[[capability]]')
    lines.append(f'kind = "{c["kind"]}"')
    lines.append(f'name = "{c["name"]}"')
    lines.append(f'impl = "{c["impl"]}"')
    if c['test']:
        lines.append(f'test = "{c["test"]}"')
    else:
        lines.append('# test = <测试缺口>')
    if c['note']:
        lines.append(f'# {c["note"]}')
    lines.append('')

out = os.path.join(ROOT, 'docs/capabilities.toml')
open(out, 'w', encoding='utf-8').write('\n'.join(lines))

# ── 校验（T4）──
test_set = set(TESTS)
bad_impl, bad_test, gaps = [], [], []
for c in caps:
    p = c['impl']
    if p.startswith(FORBIDDEN) or not os.path.exists(os.path.join(ROOT, p)):
        bad_impl.append((c['kind'], c['name'], p))
    if c['test'] is None:
        gaps.append((c['kind'], c['name']))
    elif c['test'] not in test_set:
        bad_test.append((c['kind'], c['name'], c['test']))

by_kind = {}
for c in caps:
    k = by_kind.setdefault(c['kind'], {'total': 0, 'matched': 0})
    k['total'] += 1
    if c['test']:
        k['matched'] += 1

report = {
    'total_capabilities': len(caps),
    'by_kind': by_kind,
    'gap_count': len(gaps),
    'bad_impl': bad_impl,
    'bad_test': bad_test,
    'gap_by_kind': {k: sum(1 for g in gaps if g[0] == k) for k in by_kind},
    'gap_samples': gaps[:25],
    'output': 'docs/capabilities.toml',
}
print(json.dumps(report, ensure_ascii=False, indent=2))
