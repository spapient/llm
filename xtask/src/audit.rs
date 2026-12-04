//! 静态度量采集器（M1–M5），供宪法基线冻结与每轮五数复核。
//!
//! 口径冻结自 §2：L 手写 LOC、D 同构重复、R 行级复用率、A 架构环/跨层、Q 生产段红线与
//! Error 出口。采集纯本地扫描，不 spawn clippy/cov；这两项由对应门禁阶段产出，本模块置空，
//! 避免手填度量数字（F12）。行号锚点以源码文本为准，类型解析为词面近似，正式语义分析留 P2。

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// 扫描根：源码仓内需要计入度量的目录（排除 target 与生成文件）。
const ROOTS: &[&str] = &["src", "xtask/src", "testkit/src", "agent/src"];

/// 层号：号小为底，号大为顶；首段目录映射，未列出的不计跨层判定。
/// 反向引用 = 下层文件 use 了层号更高的模块。
fn layer_of(module: &str) -> i32 {
    match module {
        "api" | "std" | "tensor" | "dtype" | "shape" | "alloc" | "compress" | "data" | "meta"
        | "prof" | "tile" | "storage" | "registry" | "graph" | "strategy" | "profile"
        | "identity" | "capability" => 0,
        "nn" | "weight" | "format" | "reference" | "train" => 1,
        "device" | "engine" | "pipeline" | "context" => 2,
        "cli" => 3,
        _ => -1,
    }
}

/// 一个源文件的采集结果。
struct FileReport {
    path: String,
    module: String,
    layer: i32,
    code: usize,
    blanks: usize,
    comments: usize,
    prod_unwrap_expect: usize,
    prod_panic: usize,
    prod_unsafe: usize,
    pub_items: Vec<String>,
    uses: Vec<String>,
    error_enums: usize,
    trait_defs: Vec<String>,
    trait_impls: Vec<String>,
    /// 目标为泛型占位（`for T` / `for Vec<T>` 等 blanket 适配）的 trait 名。
    blanket_impls: Vec<String>,
    concern_mask: u8,
    test_code: usize,
    string_dispatch: Vec<String>,
    undocumented_pub: usize,
}

/// 递归收集 `.rs` 文件，排除 `target` 与 `*.gen.rs`。
fn collect_rs(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.file_name().is_some_and(|n| n == "target") {
            continue;
        }
        if path.is_dir() {
            collect_rs(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs")
            && !path.file_name().is_some_and(|n| n == "gen.rs")
        {
            out.push(path);
        }
    }
}

/// 取文件所属模块名：src 下首段目录（文件直挂 src 用文件名去扩展名）。
fn module_of(path: &Path) -> String {
    let parts: Vec<_> = path.components().map(|c| c.as_os_str()).collect();
    let rel = path
        .strip_prefix("src")
        .or_else(|_| path.strip_prefix("xtask/src"))
        .or_else(|_| path.strip_prefix("testkit/src"))
        .or_else(|_| path.strip_prefix("agent/src"));
    let name = match rel.ok().and_then(|r| r.components().next()) {
        Some(first) => first.as_os_str().to_string_lossy().into_owned(),
        None => parts
            .last()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default(),
    };
    name.strip_suffix(".rs").unwrap_or(&name).to_owned()
}

/// 标记每行是否处于 `#[cfg(test)]` 段（简单括号配平）。
///
/// 旧口径在首个 `#[cfg(test)]` 处切掉文件尾，对"生产-测试交替"的文件（如 device/driver.rs
/// 宏生成的各栈模块）会把测试模块之后的生产代码误判为测试，导致 L.code 漏算、string_dispatch
/// 漏报、L.test 虚高。改为逐行括号配平，正确识别任意位置的测试段（与 scan_gaps.py 同口径；
/// 字符串/注释内的 `{}` 参与配平，属已知近似）。
fn test_flags(lines: &[String]) -> Vec<bool> {
    let mut flags = vec![false; lines.len()];
    let mut depth = 0i32;
    let mut in_test = false;
    let mut test_depth = 0i32;
    for (i, line) in lines.iter().enumerate() {
        let s = line.trim_start();
        if !in_test && (s.starts_with("#[cfg(test)]") || s.starts_with("mod tests")) {
            in_test = true;
            test_depth = depth;
        }
        flags[i] = in_test;
        depth += line.matches('{').count() as i32 - line.matches('}').count() as i32;
        if in_test && depth <= test_depth && line.contains('}') {
            in_test = false;
        }
    }
    flags
}

/// 分类一行：blank / comment / code。
fn classify(line: &str) -> &'static str {
    let t = line.trim();
    if t.is_empty() {
        "blank"
    } else if t.starts_with("//") || t.starts_with("/*") || t.starts_with("*") {
        "comment"
    } else {
        "code"
    }
}

/// 提取 pub 定义名：`pub fn/struct/enum/trait/type <Name>`。
fn pub_names(line: &str, out: &mut Vec<String>) {
    let t = line.trim();
    for kw in ["fn", "struct", "enum", "trait", "type"] {
        if let Some(rest) = t.strip_prefix(&format!("pub {kw} ")) {
            let name = rest
                .split(|c: char| c.is_whitespace() || c == '(' || c == '<' || c == '{' || c == ':')
                .next()
                .unwrap_or_default();
            if !name.is_empty() {
                out.push(name.to_owned());
            }
        }
    }
}

/// C2 允许 backend/dtype/op 名称分派的注册表/装配器模块（相对仓根路径）。
const REGISTRY_FILES: &[&str] = &[
    "src/registry.rs",
    "src/device/registry.rs",
    "src/nn/registry.rs",
    "src/nn/assembly.rs",
    "src/nn/kind.rs",
    "src/api/dispatch.rs",
    "src/api/contract.rs",
    "src/prof/operator.rs",
    "src/reference.rs",
];

/// 分派轴字符串字面量（后端 / dtype / op 名），C2 禁在注册表外 match/if 分派。
const DISPATCH_LITERALS: &[&str] = &[
    "cuda",
    "musa",
    "rocm",
    "opencl",
    "vulkan",
    "sycl",
    "metal",
    "metal-mps",
    "cpu",
    "remote",
    "f32",
    "f16",
    "bf16",
    "f64",
    "q4",
    "q8",
    "q4k",
    "q6k",
    "q8_0",
    "q4_0",
    "matmul",
    "softmax",
    "rms_norm",
    "layer_norm",
    "silu",
    "gelu",
    "argmax",
    "embedding",
];

/// 该行是否同时含条件关键字（`==`/`!=`/`match`/`if`/`matches!`）与分派轴字符串字面量。
fn is_dispatch_line(line: &str) -> bool {
    let has_cond = line.contains("==")
        || line.contains("!=")
        || line.contains("match")
        || line.contains("if ")
        || line.contains("matches!");
    has_cond
        && DISPATCH_LITERALS
            .iter()
            .any(|lit| line.contains(&format!("\"{lit}\"")))
}

/// 该文件是否 `src/` 下且非注册表/装配器模块（C2 字符串分派扫描范围）。
fn is_dispatch_scannable(path: &Path) -> bool {
    let rel = path.display().to_string();
    rel.starts_with("src/") && !REGISTRY_FILES.contains(&rel.as_str())
}

/// 提取 pub 项定义名（含 pub/pub(..)/async/unsafe 修饰与 fn/struct/enum/trait/const/type/mod/union）。
/// `pub const fn` 的名字按 scan_gaps PUB_RE 同口径取为 `fn`（已知近似，对 untested/dead 无害）。
fn pub_item_name(line: &str) -> Option<String> {
    let mut t = line.trim_start();
    t = t.strip_prefix("pub")?;
    if t.starts_with('(') {
        let end = t.find(')')?;
        t = &t[end + 1..];
    }
    t = t.trim_start();
    for kw in ["async ", "unsafe ", "default "] {
        if let Some(rest) = t.strip_prefix(kw) {
            t = rest.trim_start();
        }
    }
    for kw in [
        "fn ", "struct ", "enum ", "trait ", "const ", "type ", "mod ", "union ",
    ] {
        if let Some(rest) = t.strip_prefix(kw) {
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                return Some(name);
            }
        }
    }
    None
}

/// 是否 pub 项定义行（Q3 文档覆盖判定）。
fn is_pub_item(line: &str) -> bool {
    pub_item_name(line).is_some()
}

/// 去行/块注释与字符串体，保留代码骨架（dead_pub 引用计数用；对齐 scan_gaps strip_comments_strings 近似口径）。
fn strip_comments_strings(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut it = src.chars().peekable();
    while let Some(c) = it.next() {
        let next = it.peek().copied();
        match c {
            '/' if next == Some('/') => {
                for c in it.by_ref() {
                    if c == '\n' {
                        out.push('\n');
                        break;
                    }
                }
            }
            '/' if next == Some('*') => {
                it.next();
                let mut prev = ' ';
                for c in it.by_ref() {
                    if prev == '*' && c == '/' {
                        break;
                    }
                    prev = c;
                }
            }
            '"' => {
                while let Some(c) = it.next() {
                    if c == '\\' {
                        it.next();
                        continue;
                    }
                    if c == '"' {
                        break;
                    }
                }
                out.push(' ');
            }
            _ => out.push(c),
        }
    }
    out
}

/// 分词出 `\w+` 标识符流（与 `\b name \b` 词边界匹配等价）。
fn idents(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|s| !s.is_empty())
}

/// M5：untested_pub（测试语料未触达）/dead_pub（全仓去注释字符串后仅定义处出现，≤1）。
/// 返回 (untested 锚点, dead 锚点)，锚点形如 `path:line:name`。
fn pub_quality(reports: &[FileReport]) -> (Vec<String>, Vec<String>) {
    // 第一遍：收集生产段 pub 项与名字集合，并缓存 (lines, flags, stripped)。
    struct Scan {
        lines: Vec<String>,
        flags: Vec<bool>,
        stripped: String,
    }
    let mut scans = Vec::new();
    let mut pub_items: Vec<(String, usize, String)> = Vec::new();
    let mut pub_names: HashSet<String> = HashSet::new();
    for report in reports {
        let Ok(text) = std::fs::read_to_string(&report.path) else {
            continue;
        };
        let lines: Vec<String> = text.lines().map(str::to_owned).collect();
        let flags = test_flags(&lines);
        for (i, line) in lines.iter().enumerate() {
            if !flags[i] {
                if let Some(name) = pub_item_name(line) {
                    pub_names.insert(name.clone());
                    pub_items.push((report.path.clone(), i + 1, name));
                }
            }
        }
        scans.push(Scan {
            flags,
            stripped: strip_comments_strings(&text),
            lines,
        });
    }
    // 第二遍：测试段 raw 分词（仅 pub 名）入 test_idents；全仓 stripped 分词计数（仅 pub 名）。
    let mut test_idents: HashSet<String> = HashSet::new();
    let mut code_counts: HashMap<String, usize> = HashMap::new();
    for scan in &scans {
        for (i, line) in scan.lines.iter().enumerate() {
            if scan.flags[i] {
                for tok in idents(line) {
                    if pub_names.contains(tok) {
                        test_idents.insert(tok.to_owned());
                    }
                }
            }
        }
        for tok in idents(&scan.stripped) {
            if pub_names.contains(tok) {
                *code_counts.entry(tok.to_owned()).or_insert(0) += 1;
            }
        }
    }
    flag_untested_dead(&pub_items, &test_idents, &code_counts)
}

/// untested/dead 判定：untested=测试语料未触达；dead=全仓去注释字符串后仅定义处（≤1）。
fn flag_untested_dead(
    pub_items: &[(String, usize, String)],
    test_idents: &HashSet<String>,
    code_counts: &HashMap<String, usize>,
) -> (Vec<String>, Vec<String>) {
    let mut untested = Vec::new();
    let mut dead = Vec::new();
    for (path, line, name) in pub_items {
        if !test_idents.contains(name) {
            untested.push(format!("{path}:{line}:{name}"));
        }
        if code_counts.get(name).copied().unwrap_or(0) <= 1 {
            dead.push(format!("{path}:{line}:{name}"));
        }
    }
    (untested, dead)
}

/// 统计生产段无文档 pub 项：向前跳过空行与 `#[...]` 属性行，最近 `///`/`#[doc`/`//!` 即 documented。
fn undocumented_pub_count(lines: &[String], flags: &[bool]) -> usize {
    let mut count = 0;
    for (i, line) in lines.iter().enumerate() {
        if flags[i] || !is_pub_item(line) {
            continue;
        }
        let mut j = i;
        let mut documented = false;
        while j > 0 {
            j -= 1;
            let t = lines[j].trim_start();
            if t.is_empty() {
                continue;
            }
            if flags[j] {
                break; // 文档不跨测试模块查找
            }
            if t.starts_with("///") || t.starts_with("#[doc") || t.starts_with("//!") {
                documented = true;
                break;
            }
            if t.starts_with("#[") {
                continue;
            }
            break;
        }
        if !documented {
            count += 1;
        }
    }
    count
}

/// 提取 `use crate::<Module>` 首段模块名。
fn use_modules(line: &str, out: &mut Vec<String>) {
    let t = line.trim();
    if let Some(rest) = t.strip_prefix("use crate::") {
        let head = rest.split("::").next().unwrap_or_default();
        if !head.is_empty() && head != "crate" {
            out.push(head.to_owned());
        }
    }
}

/// 判断是否 `[pub(crate)] enum <Name>Error` 定义行（错误类型出口计数用）。
fn is_error_enum(line: &str) -> bool {
    let t = line.trim_start();
    let t = match t.strip_prefix("pub(crate) ") {
        Some(rest) => rest,
        None => match t.strip_prefix("pub ") {
            Some(rest) => rest,
            None => t,
        },
    };
    let Some(rest) = t.strip_prefix("enum ") else {
        return false;
    };
    rest.split(|c: char| c.is_whitespace() || c == '{' || c == '<')
        .next()
        .is_some_and(|name| name.ends_with("Error"))
}

/// 提取 trait 定义名（pub / pub(crate) / 私有都收；固有 type/struct 不收）。
fn trait_def(line: &str, out: &mut Vec<String>) {
    let t = line.trim_start();
    let t = match t.strip_prefix("pub(crate) ") {
        Some(rest) => rest,
        None => match t.strip_prefix("pub ") {
            Some(rest) => rest,
            None => t,
        },
    };
    let Some(rest) = t.strip_prefix("trait ") else {
        return;
    };
    let name = rest
        .split(|c: char| c.is_whitespace() || c == '<' || c == ':' || c == '{')
        .next()
        .unwrap_or_default();
    if !name.is_empty() {
        out.push(name.to_owned());
    }
}

/// 解析 impl 头：返回 (trait 名, 是否 blanket 适配到泛型占位)。两种形态都认：
/// `impl Trait<Args> for X`（泛型参数挂 trait 名后）与 `impl<G> Trait for X`（泛型段在 impl 后）；
/// 固有实现 `impl Foo {` 没有 `for` 关键字，排除。
fn impl_trait(line: &str) -> Option<(String, bool)> {
    let rest = line.trim_start().strip_prefix("impl")?;
    let mut rest = rest.trim_start();
    if rest.starts_with('<') {
        let close = rest.find('>')?;
        rest = rest[close + 1..].trim_start();
    }
    let tokens: Vec<&str> = rest.split_whitespace().collect();
    let for_pos = tokens.iter().position(|&w| w == "for")?;
    let trait_side = tokens[..for_pos].join(" ");
    let name = trait_side.split('<').next().unwrap_or(&trait_side);
    let name = name.rsplit("::").next().unwrap_or(name);
    if name.is_empty() {
        return None;
    }
    let target: String = tokens[for_pos + 1..]
        .iter()
        .copied()
        .take_while(|w| !w.contains('{') && *w != "where")
        .collect::<Vec<_>>()
        .join(" ");
    Some((name.to_owned(), is_blanket_target(&target)))
}

/// 目标是否为泛型占位：裸单字母参数、引用/切片包裹的参数。具体类型（`f32`、
/// `CpuBackend`、`&'a str`、`Foo<G>` 容器族）不算 blanket。
fn is_blanket_target(target: &str) -> bool {
    let t = target.trim();
    let t = t.strip_prefix("&mut ").unwrap_or(t);
    let t = t.strip_prefix('&').unwrap_or(t).trim_start();
    let t = t.split_whitespace().last().unwrap_or(t);
    let t = t.split('{').next().unwrap_or(t).trim();
    let t = t
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(t);
    t.len() == 1 && t.chars().next().is_some_and(|c| c.is_ascii_uppercase())
}

/// 职责分类位掩码：1=数据结构(struct/enum)，2=契约(trait)，4=FFI(unsafe/extern)。
/// 旧口径“type_count>1”几乎命中所有文件，不构成负债依据；新口径只在 ≥2 类共存时记混杂。
fn concern_mask(line: &str) -> u8 {
    let t = line.trim_start();
    let mut mask = 0u8;
    let stripped = match t.strip_prefix("pub(crate) ") {
        Some(r) => r,
        None => match t.strip_prefix("pub ") {
            Some(r) => r,
            None => t,
        },
    };
    if stripped.starts_with("struct ") || stripped.starts_with("enum ") {
        mask |= 1;
    }
    if stripped.starts_with("trait ") {
        mask |= 2;
    }
    if keyword_count(line, "unsafe") > 0 || stripped.starts_with("extern ") {
        mask |= 4;
    }
    mask
}

fn analyze(path: &Path) -> Option<FileReport> {
    let text = std::fs::read_to_string(path).ok()?;
    let lines: Vec<String> = text.lines().map(str::to_owned).collect();
    let flags = test_flags(&lines);
    let scannable = is_dispatch_scannable(path);
    let mut code = 0;
    let mut blanks = 0;
    let mut comments = 0;
    let mut pub_items = Vec::new();
    let mut uses = Vec::new();
    let mut error_enums = 0;
    let mut trait_defs = Vec::new();
    let mut trait_impls = Vec::new();
    let mut blanket_impls = Vec::new();
    let mut mask = 0u8;
    let mut prod_unwrap_expect = 0;
    let mut prod_panic = 0;
    let mut prod_unsafe = 0;
    let mut string_dispatch = Vec::new();
    for (i, (line, is_test)) in lines.iter().zip(&flags).enumerate() {
        if *is_test {
            continue;
        }
        let is_code = classify(line) == "code";
        match classify(line) {
            "blank" => blanks += 1,
            "comment" => comments += 1,
            _ => code += 1,
        }
        if is_code {
            let code_line = strip_strings(line);
            prod_unwrap_expect +=
                count_matches(&code_line, "unwrap(") + count_matches(&code_line, "expect(");
            prod_panic += count_matches(&code_line, "panic!");
            prod_unsafe += keyword_count(&code_line, "unsafe");
            if scannable && is_dispatch_line(line) {
                string_dispatch.push(format!("{}:{}", path.display(), i + 1));
            }
        }
        pub_names(line, &mut pub_items);
        use_modules(line, &mut uses);
        trait_def(line, &mut trait_defs);
        if let Some((name, blanket)) = impl_trait(line) {
            trait_impls.push(name.clone());
            if blanket {
                blanket_impls.push(name);
            }
        }
        mask |= concern_mask(line);
        if is_error_enum(line) {
            error_enums += 1;
        }
    }
    let test_code = lines
        .iter()
        .zip(&flags)
        .filter(|(line, is_test)| **is_test && classify(line) == "code")
        .count();
    let undocumented_pub = undocumented_pub_count(&lines, &flags);
    let module = module_of(path);
    Some(FileReport {
        path: path.display().to_string(),
        layer: layer_of(&module),
        code,
        blanks,
        comments,
        prod_unwrap_expect,
        prod_panic,
        prod_unsafe,
        pub_items,
        uses,
        error_enums,
        trait_defs,
        trait_impls,
        blanket_impls,
        concern_mask: mask,
        test_code,
        string_dispatch,
        undocumented_pub,
        module,
    })
}

fn count_matches(text: &str, needle: &str) -> usize {
    text.matches(needle).count()
}

/// 剔除字符串/字符字面量内容（替换为空格），避免引号内的红线探测词被计入生产红线。
fn strip_strings(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_str = false;
    let mut in_char = false;
    let mut escape = false;
    for c in line.chars() {
        if escape {
            escape = false;
            out.push(' ');
            continue;
        }
        match c {
            '\\' if in_str => {
                escape = true;
                out.push(' ');
            }
            '"' if !in_char => {
                in_str = !in_str;
                out.push(' ');
            }
            '\'' if !in_str => {
                in_char = !in_char;
                out.push(' ');
            }
            _ if in_str || in_char => out.push(' '),
            _ => out.push(c),
        }
    }
    out
}

/// 首个词边界命中位置：前后字符均非字母数字/下划线，避免命中 `prod_unsafe` 等标识符子串。
fn find_boundary(text: &str, kw: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let needle = kw.as_bytes();
    if needle.is_empty() {
        return None;
    }
    let mut start = 0;
    while let Some(rel) = text[start..].find(kw) {
        let pos = start + rel;
        let prev = pos.checked_sub(1).map(|b| bytes[b]).unwrap_or(0);
        let next = bytes.get(pos + needle.len()).copied().unwrap_or(0);
        let boundary = |c: u8| !(c.is_ascii_alphanumeric() || c == b'_');
        if boundary(prev) && boundary(next) {
            return Some(pos);
        }
        start = pos + 1;
    }
    None
}

/// 关键字词边界计数：前后字符均非字母数字/下划线。
fn keyword_count(line: &str, kw: &str) -> usize {
    let mut count = 0;
    let mut start = 0;
    while let Some(pos) = find_boundary(&line[start..], kw) {
        count += 1;
        start = start + pos + 1;
    }
    count
}

/// 词边界判定文本是否含该标识符（M3 引用判定，区别于子串包含）。
fn has_ident(text: &str, name: &str) -> bool {
    find_boundary(text, name).is_some()
}

/// 行规范化：去首尾空白、压空格、标识符与数字字面量归一为 `_`，符号保留，供同构重复窗口哈希。
fn normalize(line: &str) -> String {
    line.split_whitespace()
        .map(|tok| {
            let alnum: String = tok.chars().filter(|c| c.is_alphanumeric()).collect();
            let literal = alnum.chars().all(|c| c.is_ascii_digit());
            let ident = alnum.chars().next().is_some_and(|c| c.is_alphabetic());
            if alnum.is_empty() || literal || ident {
                "_".to_owned()
            } else {
                tok.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// M2：8 行窗口同构重复簇数；冗余行按跨文件出现的去重规范化行计，避免滑动窗口重叠放大。
fn duplication(reports: &[FileReport]) -> (usize, usize) {
    const WINDOW: usize = 8;
    let mut windows: HashMap<String, HashSet<String>> = HashMap::new();
    let mut line_files: HashMap<String, HashSet<String>> = HashMap::new();
    for report in reports {
        let Ok(text) = std::fs::read_to_string(&report.path) else {
            continue;
        };
        let raw: Vec<String> = text.lines().map(str::to_owned).collect();
        let flags = test_flags(&raw);
        let norm: Vec<String> = raw
            .iter()
            .zip(&flags)
            .filter(|(_, is_test)| !**is_test)
            .map(|(line, _)| normalize(line))
            .collect();
        for line in &norm {
            if !line.trim().is_empty() {
                line_files
                    .entry(line.clone())
                    .or_default()
                    .insert(report.path.clone());
            }
        }
        for window in norm.windows(WINDOW) {
            windows
                .entry(window.join("\n"))
                .or_default()
                .insert(report.path.clone());
        }
    }
    let clusters = windows.values().filter(|files| files.len() > 1).count();
    let duplicated = line_files.values().filter(|files| files.len() > 1).count();
    (clusters, duplicated)
}

/// M3：pub 名被 ≥2 个非定义文件以标识符词边界引用，计入 shared；比率为 shared/total。
/// 词边界判定（前后非字母数字/下划线），不做子串包含，避免同族拼接寄生命中。
fn reuse(reports: &[FileReport]) -> (usize, usize) {
    let mut defined: HashMap<String, String> = HashMap::new();
    for report in reports {
        for name in &report.pub_items {
            defined.entry(name.clone()).or_insert(report.path.clone());
        }
    }
    let text_by_file: HashMap<&str, String> = reports
        .iter()
        .map(|r| {
            (
                r.path.as_str(),
                std::fs::read_to_string(&r.path).unwrap_or_default(),
            )
        })
        .collect();
    let mut shared = 0;
    for (name, def_file) in &defined {
        let refs = reports
            .iter()
            .filter(|r| &r.path != def_file && has_ident(&text_by_file[r.path.as_str()], name))
            .count();
        if refs >= 2 {
            shared += 1;
        }
    }
    (shared, defined.len())
}

/// M4：跨层反向引用边与依赖环数；返回计数、环数与反向边清单（from 模块 → to 模块）。
fn architecture(reports: &[FileReport]) -> (usize, usize, Vec<(String, String)>) {
    let mut cross = 0;
    let mut edges: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut cross_edges: Vec<(String, String)> = Vec::new();
    for report in reports {
        for target in &report.uses {
            let target_layer = layer_of(target);
            if report.layer >= 0 && target_layer > report.layer {
                cross += 1;
                cross_edges.push((report.module.clone(), target.clone()));
            }
            edges.entry(&report.path).or_default().push(target);
        }
    }
    let cycles = count_cycles(&edges, reports);
    (cross, cycles, cross_edges)
}

/// 三色 DFS 检测有向环；节点为文件，边为 use 目标（模块级近似）。
fn count_cycles(edges: &HashMap<&str, Vec<&str>>, reports: &[FileReport]) -> usize {
    let mut state: HashMap<&str, u8> = HashMap::new();
    let mut cycles = 0;
    for report in reports {
        if state.get(report.path.as_str()).copied().unwrap_or(0) == 0
            && dfs_cycle(report.path.as_str(), edges, &mut state)
        {
            cycles += 1;
        }
    }
    cycles
}

fn dfs_cycle<'a>(
    node: &'a str,
    edges: &HashMap<&'a str, Vec<&'a str>>,
    state: &mut HashMap<&'a str, u8>,
) -> bool {
    state.insert(node, 1);
    let mut has = false;
    if let Some(targets) = edges.get(node) {
        for &target in targets {
            match state.get(target).copied().unwrap_or(0) {
                1 => {
                    has = true;
                }
                2 => {}
                _ => has |= dfs_cycle(target, edges, state),
            }
        }
    }
    state.insert(node, 2);
    has
}

/// 汇总一次扫描，返回序列化为 JSON 的字符串与各维度计数。
pub fn run(write: bool) -> i32 {
    let mut files = Vec::new();
    for root in ROOTS {
        collect_rs(Path::new(root), &mut files);
    }
    let reports: Vec<FileReport> = files.iter().filter_map(|p| analyze(p)).collect();

    let code = reports.iter().map(|r| r.code).sum::<usize>();
    let blanks = reports.iter().map(|r| r.blanks).sum::<usize>();
    let comments = reports.iter().map(|r| r.comments).sum::<usize>();
    let (clusters, duplicated) = duplication(&reports);
    let (shared, total_pub) = reuse(&reports);
    let (cross, cycles, cross_edges) = architecture(&reports);
    let prod_unwrap_expect = reports.iter().map(|r| r.prod_unwrap_expect).sum::<usize>();
    let prod_panic = reports.iter().map(|r| r.prod_panic).sum::<usize>();
    let prod_unsafe = reports.iter().map(|r| r.prod_unsafe).sum::<usize>();
    let error_enum_count = reports.iter().map(|r| r.error_enums).sum::<usize>();
    let test_code = reports.iter().map(|r| r.test_code).sum::<usize>();
    let string_dispatch: Vec<String> = reports
        .iter()
        .flat_map(|r| r.string_dispatch.iter().cloned())
        .collect();
    let undocumented_pub = reports.iter().map(|r| r.undocumented_pub).sum::<usize>();
    let (untested_pub, dead_pub) = pub_quality(&reports);
    let multi_concern: Vec<String> = reports
        .iter()
        .filter(|r| r.concern_mask.count_ones() >= 2)
        .map(|r| r.path.clone())
        .collect();

    let defined_traits: HashSet<&str> = reports
        .iter()
        .flat_map(|r| r.trait_defs.iter())
        .map(String::as_str)
        .collect();
    let mut impl_count: HashMap<&str, u32> = HashMap::new();
    for report in &reports {
        for name in &report.trait_impls {
            *impl_count.entry(name.as_str()).or_insert(0) += 1;
        }
    }
    let impl_of = |name: &str| impl_count.get(name).copied().unwrap_or(0);
    let zero_impl: Vec<&str> = defined_traits
        .iter()
        .copied()
        .filter(|d| impl_of(d) == 0)
        .collect();
    let single_impl: Vec<&str> = defined_traits
        .iter()
        .copied()
        .filter(|d| impl_of(d) == 1)
        .collect();
    let traits_total = defined_traits.len();

    let duplication_pct = if code == 0 {
        0.0
    } else {
        duplicated as f64 / code as f64
    };
    let reuse_ratio = if total_pub == 0 {
        0.0
    } else {
        shared as f64 / total_pub as f64
    };

    let zero_names: Vec<String> = zero_impl.iter().map(|s| s.to_string()).collect();
    let single_names: Vec<String> = single_impl.iter().map(|s| s.to_string()).collect();
    let blanket_names: Vec<String> = reports
        .iter()
        .flat_map(|r| r.blanket_impls.iter())
        .cloned()
        .collect::<HashSet<String>>()
        .into_iter()
        .collect();
    let json = serde_json(
        &reports.len(),
        code,
        blanks,
        comments,
        clusters,
        duplicated,
        duplication_pct,
        shared,
        total_pub,
        reuse_ratio,
        cycles,
        cross,
        cross_edges,
        total_pub,
        multi_concern,
        traits_total,
        zero_names,
        single_names,
        blanket_names,
        prod_unwrap_expect,
        prod_panic,
        prod_unsafe,
        error_enum_count,
        test_code,
        string_dispatch,
        undocumented_pub,
        untested_pub,
        dead_pub,
    );

    if write {
        let dir = Path::new("docs/audit");
        let _ = std::fs::create_dir_all(dir);
        let stamp = chrono_day();
        let path = dir.join(format!("{stamp}.json"));
        if std::fs::write(&path, &json).is_err() {
            eprintln!("audit: failed to write {}", path.display());
            return 2;
        }
        println!("wrote {}", path.display());
    }
    println!("{json}");
    0
}

/// 当日日期戳 `YYYY-MM-DD`；不引 chrono，按 UTC+8 本地日历日期串（基线绑定本机画像）。
fn chrono_day() -> String {
    let local = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        + 8 * 3600;
    let days = (local / 86_400) as i64;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}")
}

/// 公历反推（Howard Hinnant 历法），仅用于基线文件名日期。
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 39_167) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[allow(clippy::too_many_arguments)]
fn serde_json(
    files: &usize,
    code: usize,
    blanks: usize,
    comments: usize,
    clusters: usize,
    duplicated: usize,
    duplication_pct: f64,
    shared: usize,
    total_pub: usize,
    reuse_ratio: f64,
    cycles: usize,
    cross: usize,
    cross_edges: Vec<(String, String)>,
    pub_items: usize,
    multi_concern: Vec<String>,
    traits_total: usize,
    zero_names: Vec<String>,
    single_names: Vec<String>,
    blanket_names: Vec<String>,
    prod_unwrap_expect: usize,
    prod_panic: usize,
    prod_unsafe: usize,
    error_enum_count: usize,
    test_code: usize,
    string_dispatch: Vec<String>,
    undocumented_pub: usize,
    untested_pub: Vec<String>,
    dead_pub: Vec<String>,
) -> String {
    let dispatch_n = string_dispatch.len();
    let dispatch_sites = string_dispatch
        .iter()
        .map(|s| format!("\"{s}\""))
        .collect::<Vec<_>>()
        .join(", ");
    let untested_n = untested_pub.len();
    let untested_sites = untested_pub
        .iter()
        .map(|s| format!("\"{s}\""))
        .collect::<Vec<_>>()
        .join(", ");
    let dead_n = dead_pub.len();
    let dead_sites = dead_pub
        .iter()
        .map(|s| format!("\"{s}\""))
        .collect::<Vec<_>>()
        .join(", ");
    let concerns = multi_concern
        .iter()
        .map(|p| format!("\"{p}\""))
        .collect::<Vec<_>>()
        .join(", ");
    let zero_n = zero_names.len();
    let single_n = single_names.len();
    let blanket_n = blanket_names.len();
    let zero_list = zero_names
        .iter()
        .map(|p| format!("\"{p}\""))
        .collect::<Vec<_>>()
        .join(", ");
    let single_list = single_names
        .iter()
        .map(|p| format!("\"{p}\""))
        .collect::<Vec<_>>()
        .join(", ");
    let blanket_list = blanket_names
        .iter()
        .map(|p| format!("\"{p}\""))
        .collect::<Vec<_>>()
        .join(", ");
    let edges = cross_edges
        .iter()
        .map(|(from, to)| format!("{{\"from\": \"{from}\", \"to\": \"{to}\"}}"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "{{\n  \"date\": \"{day}\",\n  \"L\": {{ \"files\": {files}, \"code\": {code}, \"blanks\": {blanks}, \"comments\": {comments}, \"test\": {test_code}, \"excluded_gen\": [] }},\n  \"D\": {{ \"min_lines\": 8, \"clusters\": {clusters}, \"duplicated_lines\": {duplicated}, \"duplication_pct\": {duplication_pct:.4} }},\n  \"R\": {{ \"shared_pub_lines\": {shared}, \"total_impl_lines\": {total_pub}, \"ratio\": {reuse_ratio:.4} }},\n  \"A\": {{ \"cycles\": {cycles}, \"cross_layer_refs\": {cross}, \"cross_layer_edges\": [{edges}], \"pub_items\": {pub_items}, \"string_dispatch\": {dispatch_n}, \"string_dispatch_sites\": [{dispatch_sites}], \"multi_concern_files\": [{concerns}], \"traits\": {{ \"total\": {traits_total}, \"zero_impl\": {zero_n}, \"single_impl\": {single_n}, \"zero_impl_names\": [{zero_list}], \"single_impl_names\": [{single_list}], \"blanket_impl\": {blanket_n}, \"blanket_impl_names\": [{blanket_list}] }} }},\n  \"Q\": {{ \"clippy_warnings\": null, \"coverage_pct\": null, \"prod_unwrap_expect\": {prod_unwrap_expect}, \"prod_panic\": {prod_panic}, \"prod_unsafe\": {prod_unsafe}, \"error_enum_count\": {error_enum_count}, \"undocumented_pub\": {undocumented_pub}, \"untested_pub\": {untested_n}, \"untested_pub_sites\": [{untested_sites}], \"dead_pub\": {dead_n}, \"dead_pub_sites\": [{dead_sites}] }}\n}}",
        day = chrono_day(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm::rstest;

    rstest!(layer_ordering_matches_bottom_to_top, [] {
        assert!(layer_of("api") < layer_of("nn"));
        assert!(layer_of("nn") < layer_of("device"));
        assert!(layer_of("device") < layer_of("cli"));
        assert_eq!(layer_of("unknown"), -1);
    });

    rstest!(test_flags_marks_test_region, [] {
        let lines = vec![
            "let a = 1;".into(),
            "#[cfg(test)]".into(),
            "mod tests {".into(),
            "}".into(),
        ];
        let flags = test_flags(&lines);
        assert!(!flags[0]);
        assert!(flags[1] && flags[2]);
    });

    rstest!(test_flags_recovers_production_after_test_module, [] {
        // 生产-测试-生产交替：测试模块闭合后的生产代码必须回到生产段（旧"首个cfg(test)切尾"口径在此切错）。
        let lines: Vec<String> = vec![
            "pub fn prod_a() {}".into(),
            "#[cfg(test)]".into(),
            "mod tests {".into(),
            "    #[test]".into(),
            "    fn t() { assert!(true); }".into(),
            "}".into(),
            "pub fn prod_b() {}".into(),
        ];
        let flags = test_flags(&lines);
        assert!(!flags[0], "prod_a 是生产");
        assert!(flags[2] && flags[4], "测试模块内是测试");
        assert!(!flags[6], "测试模块闭合后的 prod_b 必须回到生产段");
    });

    rstest!(dispatch_line_requires_condition_and_literal, [] {
        assert!(is_dispatch_line("if driver.name == \"cuda\" {"));
        assert!(is_dispatch_line("match kind { \"matmul\" => 1, _ => 0 }"));
        assert!(!is_dispatch_line("let s = \"cuda\";"));
        assert!(!is_dispatch_line("if flag { do_it(); }"));
    });

    rstest!(pub_item_recognizes_modifiers_and_forms, [] {
        assert!(is_pub_item("pub fn run() {"));
        assert!(is_pub_item("pub(crate) struct Context {"));
        assert!(is_pub_item("pub async fn serve() {"));
        assert!(is_pub_item("pub const MAX: usize = 1;"));
        assert!(!is_pub_item("fn private() {"));
        assert!(!is_pub_item("pub use crate::x;"));
    });

    rstest!(undocumented_pub_skips_attributes_to_find_doc, [] {
        let lines: Vec<String> = vec![
            "/// documented".into(),
            "#[derive(Clone)]".into(),
            "pub struct A {".into(),
            "pub struct B {".into(),
        ];
        let flags = vec![false; lines.len()];
        assert_eq!(undocumented_pub_count(&lines, &flags), 1);
    });

    rstest!(strip_comments_strings_drops_comment_and_string_idents, [] {
        let src = "Run; // Run\nlet s = \"Run\"; /* Run */ Run";
        let out = strip_comments_strings(src);
        assert_eq!(idents(&out).filter(|t| *t == "Run").count(), 2);
    });

    rstest!(untested_dead_flagging_logic, [] {
        let pub_items = vec![
            ("a.rs".to_string(), 1, "Used".to_string()),
            ("a.rs".to_string(), 2, "Cold".to_string()),
            ("a.rs".to_string(), 3, "Tested".to_string()),
        ];
        let test_idents: HashSet<String> = ["Used", "Tested"].iter().map(|s| s.to_string()).collect();
        let code_counts: HashMap<String, usize> = [
            ("Used".to_string(), 3),
            ("Cold".to_string(), 1),
            ("Tested".to_string(), 1),
        ]
        .into_iter()
        .collect();
        let (untested, dead) = flag_untested_dead(&pub_items, &test_idents, &code_counts);
        assert_eq!(untested, vec!["a.rs:2:Cold"]);
        assert!(dead.contains(&"a.rs:2:Cold".to_string()));
        assert!(dead.contains(&"a.rs:3:Tested".to_string()));
        assert!(!dead.contains(&"a.rs:1:Used".to_string()));
    });

    rstest!(module_of_strips_root_file_suffix, [] {
        assert_eq!(module_of(Path::new("src/strategy.rs")), "strategy");
        assert_eq!(module_of(Path::new("src/identity.rs")), "identity");
        assert_eq!(module_of(Path::new("src/api/operator.rs")), "api");
    });

    rstest!(pub_names_extract_definition, [] {
        let mut out = Vec::new();
        pub_names("pub struct Context {", &mut out);
        assert_eq!(out, vec!["Context"]);
        out.clear();
        pub_names("pub fn run(x: u8) -> i32 {", &mut out);
        assert_eq!(out, vec!["run"]);
    });

    rstest!(normalize_drops_identifiers_and_literals, [] {
        assert_eq!(normalize("let x = 42;"), normalize("let y = 7;"));
    });

    rstest!(redline_excludes_doc_comment_lines, [] {
        // 模块 doc 注释里的 `.expect("numel")` 示例片段不计入生产红线；comment 行不进 code 分支。
        let doc = "//!     assert_eq!(shape.numel_checked().expect(\"numel\"), 24);";
        assert_eq!(classify(doc), "comment");
        assert_eq!(count_matches(doc, "expect("), 1);
        let code = "let v = shape.numel_checked().expect(\"numel\");";
        assert_eq!(classify(code), "code");
    });

    rstest!(keyword_count_respects_identifier_boundary, [] {
        assert_eq!(keyword_count("let _ = unsafe { x };", "unsafe"), 1);
        assert_eq!(keyword_count("unsafe fn alloc(&self) -> *mut u8", "unsafe"), 1);
        assert_eq!(keyword_count("prod_unsafe: usize,", "unsafe"), 0);
        assert_eq!(keyword_count("unsafe_extern_fn", "unsafe"), 0);
    });

    rstest!(has_ident_respects_identifier_boundary, [] {
        assert!(has_ident("let x = DataLoader::new();", "DataLoader"));
        assert!(!has_ident("let x = DataLoader::new();", "Loader"));
        assert!(!has_ident("leading_zeros()", "zeros"));
        assert!(has_ident("crate::profile::Config", "Config"));
    });

    rstest!(strip_strings_removes_quoted_redline_tokens, [] {
        let quoted = r#"let s = "unwrap( panic! unsafe expect(";"#;
        let stripped = strip_strings(quoted);
        assert_eq!(count_matches(&stripped, "unwrap("), 0);
        assert_eq!(count_matches(&stripped, "panic!"), 0);
        assert_eq!(keyword_count(&stripped, "unsafe"), 0);
        let real = "let v = x.unwrap();";
        assert_eq!(count_matches(&strip_strings(real), "unwrap("), 1);
    });

    rstest!(trait_def_collects_pub_and_private, [] {
        let mut out = Vec::new();
        trait_def("pub trait Forward<CpuBackend, f32> {", &mut out);
        trait_def("trait KernelOp {", &mut out);
        trait_def("pub struct NotTrait {", &mut out);
        assert_eq!(out, vec!["Forward", "KernelOp"]);
    });

    rstest!(impl_trait_recognizes_both_generic_forms, [] {
        assert_eq!(
            impl_trait("impl Forward<CpuBackend, f32> for StubModule {"),
            Some(("Forward".into(), false))
        );
        assert_eq!(
            impl_trait("impl<G: Scalar> Numeric for Foo<G> {"),
            Some(("Numeric".into(), false))
        );
        assert_eq!(
            impl_trait("impl crate::prof::Module for Bar {"),
            Some(("Module".into(), false))
        );
        assert_eq!(impl_trait("impl Foo {"), None);
    });

    rstest!(impl_trait_flags_blanket_generic_target, [] {
        assert_eq!(
            impl_trait("impl<T: Boundary> BoundaryOp for T {"),
            Some(("BoundaryOp".into(), true))
        );
        assert_eq!(
            impl_trait("impl<T> Conn for T where T: Read + Write + Send + 'static {}"),
            Some(("Conn".into(), true))
        );
        assert_eq!(
            impl_trait("impl<T: Clone> OverlayMerge for Vec<T> {"),
            Some(("OverlayMerge".into(), false))
        );
        assert_eq!(
            impl_trait("impl<'a> FromSource<'a, Value> for &'a str {"),
            Some(("FromSource".into(), false))
        );
        assert_eq!(
            impl_trait("impl Numeric for f32 {"),
            Some(("Numeric".into(), false))
        );
    });

    rstest!(concern_mask_separates_data_contract_ffi, [] {
        assert_eq!(concern_mask("pub struct Frame {"), 1);
        assert_eq!(concern_mask("pub trait Port {"), 2);
        assert_eq!(concern_mask("unsafe fn alloc(&self) -> *mut u8 {"), 4);
        assert_eq!(concern_mask("pub struct Bridge { unsafe extern \"C\" fn go(); }"), 1 | 4);
        assert_eq!(concern_mask("fn plain() {}"), 0);
    });
}
