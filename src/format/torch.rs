//! torch `.bin` / `.pth` 检查点：ZIP 容器 + 受限 pickle 重建栈机（内联私有 [`pickle`] 模块），
//! 存储字节按张量 offset/len 切片物化主机视图。读取重建 `_rebuild_tensor_v2` 张量；
//! 写出按同一受限 pickle 线序装配 `data.pkl` 与 `data/<key>` 存储条目，精度限于存储映射清单。

use crate::format::{archive, insert_view, plan, FormatKind, WeightFormat};
use crate::std::error::{FrameError, Result};
use crate::weight::WeightBag;

use pickle::{run as rebuild, write as write_pickle, PickleEntry};

pub(crate) struct TorchFormat;

impl WeightFormat for TorchFormat {
    fn kind(&self) -> FormatKind {
        FormatKind::Torch
    }

    fn read(&self, bytes: &[u8]) -> Result<WeightBag> {
        let archive = archive::Archive::parse(bytes)?;
        let pkl = archive.data_suffix("data.pkl")?;
        let tensors = rebuild(pkl)?;
        if tensors.is_empty() {
            return Err(FrameError::Format("torch: no rebuilt tensor".into()));
        }
        let mut bag = WeightBag::new(FormatKind::Torch);
        for tensor in tensors {
            let storage = archive.storage_bytes(&tensor.storage_key)?;
            let end = tensor
                .offset
                .checked_add(tensor.len)
                .ok_or_else(|| FrameError::Format("torch: range overflow".into()))?;
            let slice = storage
                .get(tensor.offset..end)
                .ok_or_else(|| {
                    FrameError::Format(format!("torch: storage '{}' truncated", tensor.storage_key))
                })?
                .to_vec();
            insert_view(&mut bag, &tensor.name, tensor.dtype, &tensor.shape, slice)?;
        }
        Ok(bag)
    }

    fn write(&self, bag: &WeightBag, out: &mut Vec<u8>) -> Result<()> {
        let planned = plan(bag)?;
        let mut pickles = Vec::new();
        let mut storage: Vec<(String, Vec<u8>)> = Vec::new();
        for item in &planned {
            let key = pickles.len().to_string();
            pickles.push(PickleEntry {
                name: item.name.to_string(),
                dtype: item.dtype,
                shape: item.shape.clone(),
                storage_key: key.clone(),
            });
            storage.push((format!("data/{key}"), item.bytes.clone()));
        }
        if pickles.is_empty() {
            return Err(FrameError::Format("torch: empty checkpoint".into()));
        }
        let pkl = write_pickle(&pickles)?;
        let mut archive: Vec<(&str, &[u8])> = vec![("data.pkl", &pkl)];
        for (name, bytes) in &storage {
            archive.push((name.as_str(), bytes.as_slice()));
        }
        *out = archive::build_stored(&archive);
        Ok(())
    }
}

mod pickle {
    //! 受限 pickle 栈机：解释 torch `data.pkl` 流，只重建 `_rebuild_tensor_v2` 张量与
    //! `OrderedDict` 容器；opcode 表即能力清单，未知 opcode / 可调用对象 / 存储类显式拒绝，
    //! 不执行任意代码、不猜结果。
    //!
    //! 结构损坏 / 越界 / 栈下溢归 [`FrameError::Format`]；能力清单外的 opcode、全局、存储类型、
    //! 非连续布局归 `unsupported` 前缀的 [`FrameError::Format`]。

    use crate::dtype::DType;
    use crate::std::error::{FrameError, Result};

    /// 栈上中间值：容器、全局句柄、持久化存储与重建占位。
    #[derive(Clone)]
    pub(crate) enum Value {
        Str(String),
        Int(i64),
        Scalar,
        Tuple(Vec<Value>),
        List(Vec<Value>),
        Dict(Vec<(Value, Value)>),
        Global { module: String, name: String },
        Storage { key: String, dtype: DType },
        Tensor,
        Marker,
    }

    /// 一条重建出的张量描述：名字、元素类型、形状、存储键与存储内字节区间。
    #[derive(Clone, Debug)]
    pub(crate) struct Rebuilt {
        pub(crate) name: String,
        pub(crate) dtype: DType,
        pub(crate) shape: Vec<usize>,
        pub(crate) storage_key: String,
        pub(crate) offset: usize,
        pub(crate) len: usize,
    }

    /// 跑完一条 pickle 流，返回重建出的张量描述。
    pub(crate) fn run(pkl: &[u8]) -> Result<Vec<Rebuilt>> {
        Vm::run(pkl)
    }

    struct Cursor<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> Cursor<'a> {
        fn new(bytes: &'a [u8]) -> Self {
            Self { bytes, pos: 0 }
        }

        fn read_u8(&mut self) -> Result<u8> {
            let value = self
                .bytes
                .get(self.pos)
                .copied()
                .ok_or_else(|| FrameError::Format("pickle: truncated stream".into()))?;
            self.pos += 1;
            Ok(value)
        }

        fn take(&mut self, n: usize) -> Result<&'a [u8]> {
            let end = self
                .pos
                .checked_add(n)
                .ok_or_else(|| FrameError::Format("pickle: offset overflow".into()))?;
            let slice = self
                .bytes
                .get(self.pos..end)
                .ok_or_else(|| FrameError::Format("pickle: truncated stream".into()))?;
            self.pos = end;
            Ok(slice)
        }

        fn read_uint(&mut self, width: usize) -> Result<u64> {
            let raw = self.take(width)?;
            let mut out = 0u64;
            for (slot, byte) in raw.iter().enumerate() {
                out |= (*byte as u64) << (8 * slot);
            }
            Ok(out)
        }

        fn read_text(&mut self, len: usize) -> Result<String> {
            let raw = self.take(len)?;
            std::str::from_utf8(raw)
                .map(str::to_string)
                .map_err(|_| FrameError::Format("pickle: string not utf-8".into()))
        }

        fn remaining(&self) -> &'a [u8] {
            &self.bytes[self.pos..]
        }

        fn total(&self) -> usize {
            self.bytes.len()
        }
    }

    struct Vm<'a> {
        stack: Vec<Value>,
        memo: Vec<Value>,
        cursor: Cursor<'a>,
        rebuilt: Vec<Rebuilt>,
    }

    type Handler = fn(&mut Vm<'_>, u8) -> Result<()>;

    /// opcode → 处理器；未列出的码位即能力清单外，分派时归 `unsupported`。
    fn handler(op: u8) -> Option<Handler> {
        Some(match op {
            b'\x80' | b'\x95' | b'G' => opaque,
            b'(' | b'}' | b']' | b')' | b'\x89' | b'\x88' => placeholder,
            b'\x81' => newobj,
            b'X' | b'\x8c' => string,
            b'c' | b'\x93' => global,
            b'K' | b'M' | b'J' | b'\x8a' | b'\x8b' => integer,
            b't' | b'\x85' | b'\x86' | b'\x87' => tuple,
            b'q' | b'r' | b'\x94' | b'h' | b'j' => memo_op,
            b'Q' => persistent_load,
            b'R' => reduce,
            b'u' | b's' => set_item,
            b'a' | b'e' => append,
            b'b' => discard,
            _ => return None,
        })
    }

    impl<'a> Vm<'a> {
        /// 跑完一条 pickle 流，返回重建出的张量描述。
        pub(crate) fn run(pkl: &'a [u8]) -> Result<Vec<Rebuilt>> {
            let mut vm = Vm {
                stack: Vec::new(),
                memo: Vec::new(),
                cursor: Cursor::new(pkl),
                rebuilt: Vec::new(),
            };
            vm.execute()?;
            Ok(vm.rebuilt)
        }

        fn execute(&mut self) -> Result<()> {
            loop {
                let op = self.cursor.read_u8()?;
                if op == b'.' {
                    return Ok(());
                }
                self.dispatch(op)?;
            }
        }

        fn dispatch(&mut self, op: u8) -> Result<()> {
            let handler = handler(op).ok_or_else(|| {
                FrameError::Format(format!("unsupported: pickle opcode 0x{op:02X}"))
            })?;
            handler(self, op)
        }

        fn pops(&mut self, n: usize) -> Result<Vec<Value>> {
            let at = self
                .stack
                .len()
                .checked_sub(n)
                .ok_or_else(|| FrameError::Format("pickle: stack underflow".into()))?;
            Ok(self.stack.split_off(at))
        }

        fn pop(&mut self) -> Result<Value> {
            self.stack
                .pop()
                .ok_or_else(|| FrameError::Format("pickle: stack underflow".into()))
        }

        fn pop_until_marker(&mut self) -> Result<Vec<Value>> {
            let mut items = Vec::new();
            loop {
                match self.pop()? {
                    Value::Marker => {
                        items.reverse();
                        return Ok(items);
                    }
                    other => items.push(other),
                }
            }
        }

        /// OrderedDict 键值对回写最近一条重建张量的名字（值侧为重建占位）。
        fn rename_last(&mut self, name: &str) {
            if let Some(last) = self.rebuilt.last_mut() {
                last.name = name.to_string();
            }
        }

        fn store_memo(&mut self, idx: usize) -> Result<()> {
            let value = self
                .stack
                .last()
                .ok_or_else(|| FrameError::Format("pickle: memo empty".into()))?
                .clone();
            if idx > self.cursor.total() {
                return Err(FrameError::Format(format!("pickle: memo index {idx}")));
            }
            if idx >= self.memo.len() {
                self.memo.resize(idx + 1, Value::Scalar);
            }
            self.memo[idx] = value;
            Ok(())
        }

        fn recall_memo(&mut self, idx: usize) -> Result<()> {
            let value = self
                .memo
                .get(idx)
                .ok_or_else(|| FrameError::Format("pickle: memo missing".into()))?
                .clone();
            self.stack.push(value);
            Ok(())
        }

        fn rebuild_tensor(&mut self, args: Value) -> Result<()> {
            let items = as_tuple(args)?;
            let mut tensor = rebuilt_of(&items)?;
            tensor.name = self.tensor_name();
            self.rebuilt.push(tensor);
            self.stack.push(Value::Tensor);
            Ok(())
        }

        fn tensor_name(&self) -> String {
            match self.stack.last() {
                Some(Value::Str(name)) => name.clone(),
                _ => self.rebuilt.len().to_string(),
            }
        }

        fn line(&mut self) -> Result<String> {
            let len = self
                .cursor
                .remaining()
                .iter()
                .position(|&byte| byte == b'\n')
                .ok_or_else(|| FrameError::Format("pickle: global newline missing".into()))?;
            let text = self.cursor.read_text(len)?;
            self.cursor.read_u8()?;
            Ok(text)
        }
    }

    fn opaque(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let width = match op {
            b'\x80' => 1,
            b'\x95' => 8,
            b'G' => 8,
            _ => 0,
        };
        vm.cursor.take(width)?;
        if op == b'G' {
            vm.stack.push(Value::Scalar);
        }
        Ok(())
    }

    fn newobj(vm: &mut Vm<'_>, _op: u8) -> Result<()> {
        vm.pop()?;
        vm.pop()?;
        Err(FrameError::Format(
            "unsupported: pickle newobj class".into(),
        ))
    }

    fn placeholder(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let value = match op {
            b'}' => Value::Dict(Vec::new()),
            b']' => Value::List(Vec::new()),
            b'(' => Value::Marker,
            _ => Value::Scalar,
        };
        vm.stack.push(value);
        Ok(())
    }

    fn string(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let len = usize::try_from(vm.cursor.read_uint(if op == b'X' { 4 } else { 1 })?)
            .map_err(|_| FrameError::Format("pickle: string length overflow".into()))?;
        let text = vm.cursor.read_text(len)?;
        vm.stack.push(Value::Str(text));
        Ok(())
    }

    fn global(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let (module, name) = match op {
            b'c' => {
                let module = vm.line()?;
                let name = vm.line()?;
                (module, name)
            }
            _ => {
                let name = into_str(&vm.pop()?)?;
                let module = into_str(&vm.pop()?)?;
                (module, name)
            }
        };
        vm.stack.push(Value::Global { module, name });
        Ok(())
    }

    fn integer(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let value = match op {
            b'M' => widen(vm, 2, false),
            b'J' => widen(vm, 4, true),
            b'\x8a' | b'\x8b' => {
                let size = if op == b'\x8b' { 4 } else { 1 };
                let width = usize::try_from(vm.cursor.read_uint(size)?)
                    .map_err(|_| FrameError::Format("pickle: integer length".into()))?;
                widen(vm, width, true)
            }
            _ => widen(vm, 1, false),
        }?;
        vm.stack.push(Value::Int(value));
        Ok(())
    }

    fn widen(vm: &mut Vm<'_>, width: usize, signed: bool) -> Result<i64> {
        if width > 8 {
            return Err(FrameError::Format("pickle: integer width".into()));
        }
        let raw = vm.cursor.take(width)?;
        let negative = signed && raw.last().is_some_and(|&last| last & 0x80 != 0);
        let mut buf = [if negative { 0xFF } else { 0 }; 8];
        buf[..width].copy_from_slice(raw);
        Ok(i64::from_le_bytes(buf))
    }

    fn tuple(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let items = match op {
            b't' => vm.pop_until_marker()?,
            _ => vm.pops(usize::from(op - 0x84))?,
        };
        vm.stack.push(Value::Tuple(items));
        Ok(())
    }

    fn discard(vm: &mut Vm<'_>, _op: u8) -> Result<()> {
        vm.pop().map(drop)
    }

    fn memo_op(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let idx = match op {
            b'q' | b'h' => usize::try_from(vm.cursor.read_uint(1)?)
                .map_err(|_| FrameError::Format("pickle: memo index".into()))?,
            b'r' | b'j' => usize::try_from(vm.cursor.read_uint(4)?)
                .map_err(|_| FrameError::Format("pickle: memo index".into()))?,
            _ => vm.memo.len(),
        };
        if matches!(op, b'h' | b'j') {
            vm.recall_memo(idx)
        } else {
            vm.store_memo(idx)
        }
    }

    fn persistent_load(vm: &mut Vm<'_>, _op: u8) -> Result<()> {
        let items = as_tuple(vm.pop()?)?;
        let (key, dtype) = storage_handle(&items)?;
        vm.stack.push(Value::Storage { key, dtype });
        Ok(())
    }

    fn reduce(vm: &mut Vm<'_>, _op: u8) -> Result<()> {
        let args = vm.pop()?;
        let Value::Global { module, name } = vm.pop()? else {
            return Err(FrameError::Format("pickle: reduce not a global".into()));
        };
        invoke(vm, &module, &name, args)
    }

    fn invoke(vm: &mut Vm<'_>, module: &str, name: &str, args: Value) -> Result<()> {
        match (module, name) {
            ("torch._utils", "_rebuild_tensor_v2") => vm.rebuild_tensor(args),
            ("collections", "OrderedDict") => {
                vm.stack.push(Value::Dict(Vec::new()));
                Ok(())
            }
            _ => Err(FrameError::Format(format!(
                "unsupported: pickle global {module}.{name}"
            ))),
        }
    }

    fn set_item(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let pairs = if op == b's' {
            let value = vm.pop()?;
            vec![(vm.pop()?, value)]
        } else {
            let items = vm.pop_until_marker()?;
            if !items.len().is_multiple_of(2) {
                return Err(FrameError::Format("pickle: setitems odd count".into()));
            }
            items
                .chunks(2)
                .map(|pair| (pair[0].clone(), pair[1].clone()))
                .collect()
        };
        for (key, value) in &pairs {
            if let (Value::Str(name), Value::Tensor) = (key, value) {
                vm.rename_last(name);
            }
        }
        match vm.stack.last_mut() {
            Some(Value::Dict(entries)) => {
                entries.extend(pairs);
                Ok(())
            }
            _ => Err(FrameError::Format("pickle: setitem on non-dict".into())),
        }
    }

    fn append(vm: &mut Vm<'_>, op: u8) -> Result<()> {
        let items = if op == b'a' {
            vec![vm.pop()?]
        } else {
            vm.pop_until_marker()?
        };
        match vm.stack.last_mut() {
            Some(Value::List(list)) => {
                list.extend(items);
                Ok(())
            }
            _ => Err(FrameError::Format("pickle: append on non-list".into())),
        }
    }

    fn as_tuple(value: Value) -> Result<Vec<Value>> {
        match value {
            Value::Tuple(items) => Ok(items),
            _ => Err(FrameError::Format("pickle: tuple expected".into())),
        }
    }

    fn into_str(value: &Value) -> Result<String> {
        match value {
            Value::Str(text) => Ok(text.clone()),
            _ => Err(FrameError::Format("pickle: string expected".into())),
        }
    }

    fn storage_handle(items: &[Value]) -> Result<(String, DType)> {
        let Some(Value::Str(tag)) = items.first() else {
            return Err(FrameError::Format("pickle: persistent id empty".into()));
        };
        if tag != "storage" {
            return Err(FrameError::Format(format!(
                "unsupported: pickle persistent tag {tag}"
            )));
        }
        let Some(Value::Global { name: class, .. }) = items.get(1) else {
            return Err(FrameError::Format("pickle: storage class missing".into()));
        };
        let dtype = STORAGE_DTYPES
            .iter()
            .find_map(|&(known, dtype)| (known == class).then_some(dtype))
            .ok_or_else(|| {
                FrameError::Format(format!("unsupported: pickle storage dtype {class}"))
            })?;
        let key = text_at(items, 2)?;
        Ok((key, dtype))
    }

    fn rebuilt_of(items: &[Value]) -> Result<Rebuilt> {
        let (key, dtype, wide) = head(items)?;
        let (shape, count) = layout(items)?;
        let width = dtype.scalar_bytes().max(1);
        let offset = scaled(usize::try_from(wide).ok(), width, "pickle offset")?;
        let len = scaled(Some(count), width, "pickle length")?;
        Ok(Rebuilt {
            name: String::new(),
            dtype,
            shape,
            storage_key: key.clone(),
            offset,
            len,
        })
    }

    fn head(items: &[Value]) -> Result<(&String, DType, i64)> {
        let Some(Value::Storage { key, dtype }) = items.first() else {
            return Err(FrameError::Format("pickle: rebuild storage missing".into()));
        };
        let Some(Value::Int(wide)) = items.get(1) else {
            return Err(FrameError::Format("pickle: rebuild offset missing".into()));
        };
        Ok((key, *dtype, *wide))
    }

    fn layout(items: &[Value]) -> Result<(Vec<usize>, usize)> {
        let shape = shape(items)?;
        let steps = strides(items)?;
        let count = contiguous(&shape, &steps)?;
        Ok((shape, count))
    }

    fn shape(items: &[Value]) -> Result<Vec<usize>> {
        tuple_at(items, 2, "shape")?.iter().map(dim).collect()
    }

    fn strides(items: &[Value]) -> Result<Vec<usize>> {
        tuple_at(items, 3, "stride")?.iter().map(step).collect()
    }

    fn scaled(count: Option<usize>, width: usize, what: &str) -> Result<usize> {
        count
            .and_then(|n| n.checked_mul(width))
            .ok_or_else(|| FrameError::Format(format!("pickle: {what} overflow")))
    }

    fn field<'v>(items: &'v [Value], idx: usize, missing: &str) -> Result<&'v Value> {
        items
            .get(idx)
            .ok_or_else(|| FrameError::Format(format!("pickle: {missing} missing")))
    }

    fn tuple_at<'v>(items: &'v [Value], idx: usize, what: &str) -> Result<&'v [Value]> {
        match field(items, idx, what)? {
            Value::Tuple(fields) => Ok(fields),
            _ => Err(FrameError::Format(format!("pickle: {what} not tuple"))),
        }
    }

    fn dim(value: &Value) -> Result<usize> {
        match value {
            Value::Int(wide) => usize::try_from(*wide)
                .map_err(|_| FrameError::Format("pickle: dim negative".into())),
            _ => Err(FrameError::Format("pickle: dim not integer".into())),
        }
    }

    fn step(value: &Value) -> Result<usize> {
        dim(value)
    }

    fn contiguous(shape: &[usize], steps: &[usize]) -> Result<usize> {
        if shape.len() != steps.len() {
            return Err(FrameError::Format("pickle: stride rank mismatch".into()));
        }
        let mut count = 1usize;
        for (&size, &step) in shape.iter().zip(steps).rev() {
            if size > 1 && step != count {
                return Err(FrameError::Format(format!(
                    "unsupported: pickle non-contiguous stride {step} != {count}"
                )));
            }
            count = count
                .checked_mul(size)
                .ok_or_else(|| FrameError::Format("pickle: shape product overflow".into()))?;
        }
        Ok(count)
    }

    fn text_at(items: &[Value], idx: usize) -> Result<String> {
        into_str(field(items, idx, "persistent key")?)
    }

    /// torch storage 类名 → 元素类型。
    const STORAGE_DTYPES: [(&str, DType); 10] = [
        ("FloatStorage", DType::F32),
        ("HalfStorage", DType::F16),
        ("BFloat16Storage", DType::BF16),
        ("DoubleStorage", DType::F64),
        ("LongStorage", DType::I64),
        ("IntStorage", DType::I32),
        ("ShortStorage", DType::I16),
        ("CharStorage", DType::I8),
        ("ByteStorage", DType::U8),
        ("BoolStorage", DType::Bool),
    ];

    /// 写出侧一条张量描述：名字、元素类型、形状与存储键。
    pub(crate) struct PickleEntry {
        pub(crate) name: String,
        pub(crate) dtype: DType,
        pub(crate) shape: Vec<usize>,
        pub(crate) storage_key: String,
    }

    /// 元素类型 → torch storage 类名（写出方向反查）；清单外精度显式拒绝。
    fn storage_class(dtype: DType) -> Result<&'static str> {
        STORAGE_DTYPES
            .iter()
            .find_map(|(class, known)| (*known == dtype).then_some(*class))
            .ok_or_else(|| {
                FrameError::Format(format!(
                    "unsupported: pickle storage dtype {}",
                    dtype.as_str()
                ))
            })
    }

    /// 序列化协议 2 pickle：`OrderedDict` 条目经 `_rebuild_tensor_v2` 重建；线序与读取栈机
    /// 能力清单对齐，不发出清单外 opcode / 全局。
    pub(crate) fn write(entries: &[PickleEntry]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        out.push(0x80);
        out.push(2);
        // OrderedDict()：全局 + 空参数元组 + REDUCE。
        emit_global(&mut out, "collections", "OrderedDict");
        out.push(b'(');
        out.push(b't');
        out.push(b'R');

        for entry in entries {
            let class = storage_class(entry.dtype)?;
            emit_str(&mut out, &entry.name);
            emit_global(&mut out, "torch._utils", "_rebuild_tensor_v2");
            out.push(b'('); // 参数元组起点
                            // persistent id 元组：("storage", <StorageClass>, <key>)，由 BINPERSID 消费。
            out.push(b'(');
            emit_str(&mut out, "storage");
            emit_global(&mut out, "torch", class);
            emit_str(&mut out, &entry.storage_key);
            out.push(b't');
            out.push(b'Q');
            // 存储内偏移 0。
            out.push(b'K');
            out.push(0);
            emit_tuple_usize(&mut out, &entry.shape);
            emit_tuple_usize(&mut out, &contiguous_strides(&entry.shape));
            out.push(b'\x88'); // None
            out.push(b'\x89'); // None
            out.push(b't'); // 参数元组闭合
            out.push(b'R');
            out.push(b's'); // SETITEM
        }
        out.push(b'.');
        Ok(out)
    }

    /// C 序连续步长：末维 1，向前累乘形状。
    fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![1usize; shape.len()];
        let mut acc = 1;
        for (slot, dim) in shape.iter().enumerate().rev() {
            strides[slot] = acc;
            acc *= dim;
        }
        strides
    }

    fn emit_global(out: &mut Vec<u8>, module: &str, name: &str) {
        out.push(b'c');
        out.extend_from_slice(module.as_bytes());
        out.push(b'\n');
        out.extend_from_slice(name.as_bytes());
        out.push(b'\n');
    }

    fn emit_str(out: &mut Vec<u8>, text: &str) {
        out.push(b'\x8c');
        out.push(text.len() as u8);
        out.extend_from_slice(text.as_bytes());
    }

    fn emit_tuple_usize(out: &mut Vec<u8>, values: &[usize]) {
        out.push(b'(');
        for &value in values {
            out.push(b'J');
            out.extend_from_slice(&(value as i32).to_le_bytes());
        }
        out.push(b't');
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::read_f32;
    use crate::weight::WeightEntry;

    crate::rstest!(torch_format_kind, [] {
        assert_eq!(TorchFormat.kind(), FormatKind::Torch);
    });

    crate::rstest!(torch_checkpoint_roundtrip, [] {
        let view = crate::test::fixture_f32(&[2], &[1.0, 2.0]);
        let mut bag = WeightBag::new(FormatKind::Torch);
        bag.insert("w", WeightEntry::new(view)).expect("insert");
        let mut out = Vec::new();
        TorchFormat.write(&bag, &mut out).expect("torch write");
        let back = TorchFormat.read(&out).expect("torch read");
        assert_eq!(
            read_f32(&back.get("w").expect("entry").tensor),
            vec![1.0, 2.0]
        );
    });

    crate::rstest!(torch_multi_entry_roundtrip, [] {
        let mut bag = WeightBag::new(FormatKind::Torch);
        bag.insert(
            "a",
            WeightEntry::new(crate::test::fixture_f32(&[2], &[3.0, 4.0])),
        )
        .expect("insert a");
        bag.insert(
            "b",
            WeightEntry::new(crate::test::fixture_f32(&[1], &[5.0])),
        )
        .expect("insert b");
        let mut out = Vec::new();
        TorchFormat.write(&bag, &mut out).expect("torch write");
        let back = TorchFormat.read(&out).expect("torch read");
        assert_eq!(back.entry_count(), 2);
        assert_eq!(read_f32(&back.get("a").expect("entry").tensor), vec![3.0, 4.0]);
        assert_eq!(read_f32(&back.get("b").expect("entry").tensor), vec![5.0]);
    });

    crate::rstest!(torch_bool_roundtrip, [] {
        let storage = crate::storage::Storage::from_host(
            vec![1u8, 0, 1],
            crate::dtype::DType::Bool,
            crate::device::DeviceId::cpu(),
        );
        let view = crate::tensor::TensorView::contiguous(
            storage,
            crate::std::shape::Shape::new(&[3]),
        )
        .expect("view");
        let mut bag = WeightBag::new(FormatKind::Torch);
        bag.insert("flag", WeightEntry::new(view)).expect("insert");
        let mut out = Vec::new();
        TorchFormat.write(&bag, &mut out).expect("torch write");
        let back = TorchFormat.read(&out).expect("torch read");
        let bytes = back
            .get("flag")
            .expect("entry")
            .tensor
            .storage()
            .host_bytes()
            .expect("host bytes");
        assert_eq!(bytes, &[1u8, 0, 1]);
    });

    crate::rstest!(torch_archive_roundtrip, [] {
        // data.pkl: protocol 2 OrderedDict，键 `w` 指向 storage 0 的 2 元素 F32 段。
        let pkl = torch_pkl("w", 0, &[2]);
        let storage: Vec<u8> = [1.0f32, 2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let archive = zip_archive(&[("data.pkl", &pkl), ("data/0", &storage)]);
        let bag = TorchFormat.read(&archive).expect("torch read");
        assert_eq!(bag.entry_count(), 1);
        let view = bag.get("w").expect("entry").tensor.clone();
        assert_eq!(read_f32(&view), vec![1.0, 2.0]);
    });

    /// 构造协议 2 pickle：OrderedDict { key: rebuild_tensor_v2(storage(0, FloatStorage), 0, [2], [2]) }。
    fn torch_pkl(key: &str, storage: u32, shape: &[usize]) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(0x80);
        out.push(2);
        // OrderedDict()：全局 + 空参数元组 + REDUCE。
        out.push(b'c');
        out.extend_from_slice(b"collections\n");
        out.extend_from_slice(b"OrderedDict\n");
        out.push(b'(');
        out.push(b't');
        out.push(b'R');
        out.push(b'q');
        out.push(0);
        out.push(b'\x8c');
        out.push(key.len() as u8);
        out.extend_from_slice(key.as_bytes());
        out.push(b'q');
        out.push(1);
        out.push(b'c');
        out.extend_from_slice(b"torch._utils\n");
        out.extend_from_slice(b"_rebuild_tensor_v2\n");
        out.push(b'q');
        out.push(2);
        out.push(b'(');
        // persistent id 元组先入栈，再由 BINPERSID 消费。
        out.push(b'(');
        out.push(b'\x8c');
        out.push(7);
        out.extend_from_slice(b"storage");
        out.push(b'c');
        out.extend_from_slice(b"torch\n");
        out.extend_from_slice(b"FloatStorage\n");
        let storage_id = storage.to_string();
        out.push(b'\x8c');
        out.push(storage_id.len() as u8);
        out.extend_from_slice(storage_id.as_bytes());
        out.push(b't');
        out.push(b'Q');
        out.push(b'K');
        out.push(0);
        out.push(b'(');
        for dim in shape {
            out.push(b'J');
            out.extend_from_slice(&(*dim as i32).to_le_bytes());
        }
        out.push(b't');
        // 连续布局：内层步长 1，外层按形状递减；单维形状步长恒为 1。
        out.push(b'(');
        if shape.len() == 1 {
            out.push(b'J');
            out.extend_from_slice(&1i32.to_le_bytes());
        } else {
            for dim in shape {
                out.push(b'J');
                out.extend_from_slice(&(*dim as i32).to_le_bytes());
            }
        }
        out.push(b't');
        out.push(b'\x88');
        out.push(b'\x89');
        out.push(b't');
        out.push(b'R');
        out.push(b's');
        out.push(b'.');
        out
    }

    /// 最小 STORED ZIP：手工本地头 + EOCD（测试夹具，不参与生产打包路径）。
    fn zip_archive(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        let mut central = Vec::new();
        let mut offset = 0u32;
        for (name, data) in entries {
            let name_bytes = name.as_bytes();
            let local: [u8; 30] = {
                let mut h = [0u8; 30];
                h[0..4].copy_from_slice(&0x0403_4B50u32.to_le_bytes());
                h[4..6].copy_from_slice(&20u16.to_le_bytes());
                h[8..10].copy_from_slice(&0u16.to_le_bytes());
                h[10..12].copy_from_slice(&0u16.to_le_bytes());
                h[12..14].copy_from_slice(&0u16.to_le_bytes());
                h[26..28].copy_from_slice(&(name_bytes.len() as u16).to_le_bytes());
                h[28..30].copy_from_slice(&0u16.to_le_bytes());
                h
            };
            body.extend_from_slice(&local);
            body.extend_from_slice(name_bytes);
            body.extend_from_slice(data);

            let mut cd = [0u8; 46];
            cd[0..4].copy_from_slice(&0x0201_4B50u32.to_le_bytes());
            cd[4..6].copy_from_slice(&20u16.to_le_bytes());
            cd[10..12].copy_from_slice(&0u16.to_le_bytes());
            cd[20..24].copy_from_slice(&(data.len() as u32).to_le_bytes());
            cd[28..30].copy_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            cd[42..46].copy_from_slice(&offset.to_le_bytes());
            central.extend_from_slice(&cd);
            central.extend_from_slice(name_bytes);
            offset = body.len() as u32;
        }
        let mut eocd = [0u8; 22];
        eocd[0..4].copy_from_slice(&0x0605_4B50u32.to_le_bytes());
        eocd[10..12].copy_from_slice(&(entries.len() as u16).to_le_bytes());
        eocd[12..16].copy_from_slice(&(central.len() as u32).to_le_bytes());
        eocd[16..20].copy_from_slice(&(body.len() as u32).to_le_bytes());
        body.extend_from_slice(&central);
        body.extend_from_slice(&eocd);
        body
    }
}
