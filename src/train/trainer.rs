//! 训练单步编排门面：把「清梯度 → 前向 → 反向 → 优化器步进」收敛为一条固定管线。
//!
//! 反向图 [`GradGraph`] 与优化器 [`Optimizer`] 已各自闭环；本层只负责按固定顺序编排，
//! 不重复实现反传规则或参数更新。前向计算、损失求值与图登记由 [`TrainStep`] 闭包产出：
//! 自动图登记（层前向同步挂 adjoint、算子反向规则、损失梯度接图）属后端 / adjoint 落地后的
//! P1/P2 事项，当前闭包显式交付一张已登记图与根梯度，编排层不伪造未落地的自动微分链。

use crate::api::{ExecutionContext, KernelRunner};
use crate::prof::module::Module;
use crate::prof::parameter::ParameterSet;
use crate::std::error::Result;
use crate::tensor::TensorView;

use super::trace::gradient_view;
use super::{GradGraph, LrScheduler, Optimizer, OptimizerSnapshot, Trace, TrainConfig};

/// 前向闭包产物：标量损失 + 已登记反向图 + 根梯度（与图根边一一对应）。
///
/// `loss` 仅作日志 / 监控回传，不参与反传；反传入口是 [`graph`](Self::graph) 与
/// [`root_grads`](Self::root_grads)。标量损失的上游根梯度通常为 `1.0`。
pub struct TrainStep {
    /// 本步标量损失（`LossOutput::scalar` 口径）。
    pub loss: f32,
    /// 本步已登记的反向图；图随每步重建，不跨步复用。
    pub graph: GradGraph,
    /// 根梯度列表，顺序与 [`GradGraph::set_root`] 登记的根边对齐。
    pub root_grads: Vec<TensorView>,
}

/// 单步训练编排器：持有优化器实例与可选学习率调度器，按固定管线驱动参数集完成一次
/// 反传与更新。调度器按全局步数计算乘子，在优化器步进前回填本步学习率。
pub struct Trainer {
    optimizer: Box<dyn Optimizer>,
    scheduler: Option<Box<dyn LrScheduler>>,
    /// 优化器基线学习率；调度器乘子作用于该锚点。
    base_lr: f32,
    /// 已执行的训练步数（调度器因子入参，从 0 起）。
    step_count: u64,
}

impl Trainer {
    /// 从训练配置构造：先递归校验子配置，再经优化器 / 调度器工厂实例化；损失配置只校验、不在此装配。
    pub fn from_config(config: &TrainConfig) -> Result<Self> {
        config.validate()?;
        let optimizer = config
            .optimizer
            .build_with_groups(config.param_groups.clone())?;
        let base_lr = config.optimizer.base_lr();
        let scheduler = match &config.scheduler {
            Some(scheduler) => Some(scheduler.clone().build()?),
            None => None,
        };
        Ok(Self {
            optimizer,
            scheduler,
            base_lr,
            step_count: 0,
        })
    }

    /// 断点续训：按配置重建优化器 / 调度器与分组，回填优化器状态并把全局步数拨到
    /// `step`；回填后续跑与连续训练轨迹一致（见 [`Optimizer::restore`]）。
    pub fn resume(config: &TrainConfig, snapshot: &OptimizerSnapshot, step: u64) -> Result<Self> {
        let mut trainer = Self::from_config(config)?;
        trainer.optimizer.restore(snapshot)?;
        trainer.step_count = step;
        Ok(trainer)
    }

    /// 直接持有优化器实例装配（测试 / 自定义优化器轨用）；无调度器，基线 lr 恒定。
    pub fn with_optimizer(optimizer: Box<dyn Optimizer>) -> Self {
        let base_lr = optimizer.current_lr();
        Self {
            optimizer,
            scheduler: None,
            base_lr,
            step_count: 0,
        }
    }

    /// 优化器名（日志 / 对账锚点）。
    pub fn optimizer_name(&self) -> &str {
        self.optimizer.name()
    }

    /// 当前生效学习率（调度器回填后 / 恒定基线，监控对账用）。
    pub fn current_lr(&self) -> f32 {
        self.optimizer.current_lr()
    }

    /// 已执行训练步数。
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    /// 跑一步训练闭环，返回本步标量损失。
    ///
    /// 管线：
    /// 1. [`Optimizer::zero_grad`] 清掉参数集上一步残留梯度；
    /// 2. 执行前向闭包，产出 [`TrainStep`]（前向 / 损失 / 图登记 / 根梯度在闭包内完成）；
    /// 3. [`GradGraph::backward`] 把根梯度反传到各叶子参数的梯度槽；
    /// 4. 若挂调度器，按当前步数计算 `base_lr · factor(step)` 回填优化器；
    /// 5. [`Optimizer::step`] 按梯度槽更新参数张量，步数 +1。
    pub fn step<F>(
        &mut self,
        params: &mut ParameterSet,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        forward: F,
    ) -> Result<f32>
    where
        F: FnOnce(&mut ParameterSet, &dyn ExecutionContext, &dyn KernelRunner) -> Result<TrainStep>,
    {
        self.optimizer.zero_grad(params);
        let step = forward(params, ctx, registry)?;
        step.graph
            .backward(&step.root_grads, params, ctx, registry)?;
        if let Some(scheduler) = &self.scheduler {
            let lr = self.base_lr * scheduler.factor(self.step_count);
            self.optimizer.set_lr(lr);
        }
        self.optimizer.step(params, ctx, registry)?;
        self.step_count += 1;
        Ok(step.loss)
    }

    /// 无缝反向单步：闭包只在 [`Trace`] 上做「层前向登记 + [`Trace::loss`] 损失登记」，
    /// 返回标量损失；根梯度（标量 1.0）装配、图反传、优化器步进全部收敛进本方法——
    /// 对标 PyTorch `loss → backward → optimizer.step` 训练循环，调用方不再手工交付
    /// [`TrainStep`] 的图与根梯度。
    pub fn step_loss<F>(
        &mut self,
        params: &mut ParameterSet,
        ctx: &dyn ExecutionContext,
        registry: &dyn crate::api::KernelRegistry,
        forward: F,
    ) -> Result<f32>
    where
        F: FnOnce(
            &mut Trace,
            &mut ParameterSet,
            &dyn ExecutionContext,
            &dyn crate::api::KernelRegistry,
        ) -> Result<f32>,
    {
        self.optimizer.zero_grad(params);
        let mut trace = Trace::new();
        let loss = forward(&mut trace, params, ctx, registry)?;
        let graph = trace.into_graph();
        let root = gradient_view(&[1], vec![1.0], ctx.device())?;
        graph.backward(&[root], params, ctx, registry)?;
        if let Some(scheduler) = &self.scheduler {
            let lr = self.base_lr * scheduler.factor(self.step_count);
            self.optimizer.set_lr(lr);
        }
        self.optimizer.step(params, ctx, registry)?;
        self.step_count += 1;
        Ok(loss)
    }

    /// 层树一步训练闭环：参数树汇集 → 清梯度 → 前向闭包产出图与根梯度 → 反传 → 优化器步进 →
    /// 梯度与更新后权重双回填回层实例。
    ///
    /// 与 [`step`](Self::step) 的区别：本轨直接收一棵 [`Module`] 参数树，汇集 / 回写由编排器自动完成，
    /// 调用方无需手工构造与回拷 `ParameterSet`；前向录制仍由闭包在参数集上完成，编排层不伪造自动微分链。
    pub fn step_module<F>(
        &mut self,
        module: &mut dyn Module,
        ctx: &dyn ExecutionContext,
        registry: &dyn KernelRunner,
        forward: F,
    ) -> Result<f32>
    where
        F: FnOnce(&mut ParameterSet, &dyn ExecutionContext, &dyn KernelRunner) -> Result<TrainStep>,
    {
        let mut params = module.collect_parameters();
        self.optimizer.zero_grad(&mut params);
        let step = forward(&mut params, ctx, registry)?;
        step.graph
            .backward(&step.root_grads, &mut params, ctx, registry)?;
        if let Some(scheduler) = &self.scheduler {
            let lr = self.base_lr * scheduler.factor(self.step_count);
            self.optimizer.set_lr(lr);
        }
        self.optimizer.step(&mut params, ctx, registry)?;
        module.import_grads(&params)?;
        module.import_tensors(&params)?;
        self.step_count += 1;
        Ok(step.loss)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prof::module::ModuleTree;
    use crate::prof::parameter::Parameter;
    use crate::test::{fixture_cpu_ctx, fixture_f32, fixture_reference_registry, read_f32};
    use crate::train::autodiff::ConstAdjoint;
    use crate::train::{LrSchedulerConfig, OptimizerConfig, SgdConfig};

    crate::rstest!(trainer_step_loss_trains_linear_without_manual_trainstep, [] {
        // 无缝反向 e2e：闭包只做「层前向登记 + trace.loss 损失登记」，图反传与根梯度
        // 由 Trainer 自动收敛；两步训练后损失下降、权重被更新（SGD 生效）。
        use crate::prof::operator::OpKind;
        use crate::train::trace::LossTarget;
        use crate::train::LossConfig;

        let w = Parameter::trainable("w", fixture_f32(&[2, 1], &[1.0, -1.0]));
        let b = Parameter::trainable("b", fixture_f32(&[1], &[0.1]));
        let mut params = ParameterSet::new(vec![w, b]);
        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();
        let cfg = SgdConfig {
            lr: 0.1,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
        };
        let mut trainer = Trainer::with_optimizer(Box::new(crate::train::Sgd::new(cfg)));
        let x = fixture_f32(&[1, 2], &[1.0, 2.0]);
        let target = [0.0];

        let mut losses = Vec::new();
        for _ in 0..2 {
            let loss = trainer
                .step_loss(&mut params, &ctx, &registry, |trace, p, ctx, reg| {
                    // 闭包只做前向登记 + 损失登记：无 graph / root_grads 手工交付。
                    let (w_t, b_t) = (
                        p.get("w").expect("w").tensor().clone(),
                        p.get("b").expect("b").tensor().clone(),
                    );
                    let x_edge = trace.constant();
                    let w_edge = trace.leaf(p.get("w").expect("w"));
                    let (z, z_edge) = trace
                        .forward_op(ctx, reg, OpKind::Matmul, &[x.clone(), w_t], &[x_edge, w_edge])
                        .expect("matmul");
                    let b_edge = trace.leaf(p.get("b").expect("b"));
                    let (y, y_edge) = trace
                        .forward_op(ctx, reg, OpKind::Add, &[z, b_t], &[z_edge, b_edge])
                        .expect("bias add");
                    let (scalar, _) = trace
                        .loss(
                            &LossConfig::default(),
                            &y,
                            y_edge,
                            LossTarget::Regression(target.to_vec()),
                        )
                        .expect("loss node");
                    Ok(scalar)
                })
                .expect("step_loss");
            losses.push(loss);
        }
        assert!(losses[1] < losses[0], "loss descends: {losses:?}");
        assert_eq!(trainer.step_count(), 2);
        // 权重已更新（非初始值）且梯度槽已回填。
        let w_now = params.get("w").expect("w");
        let w_val = read_f32(w_now.tensor());
        assert_ne!(w_val, &[1.0, -1.0], "weights updated by SGD");
        let grad = w_now.grad().expect("w grad after step_loss");
        assert!(read_f32(grad).iter().any(|g| g.abs() > 1e-4), "nonzero grad");
    });

    crate::rstest!(trainer_step_runs_backward_then_optimizer_update, [] {
        let w = Parameter::trainable("w", fixture_f32(&[1], &[2.0]));
        let mut params = ParameterSet::new(vec![w]);
        // 叶子 w 的反传梯度固定 0.5；SGD lr=0.1、无动量无衰减：w ← w − 0.1·0.5 = 1.95。
        let grad = fixture_f32(&[1], &[0.5]);
        let cfg = SgdConfig {
            lr: 0.1,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
        };
        let mut trainer = Trainer::with_optimizer(Box::new(crate::train::Sgd::new(cfg)));

        let loss = trainer
            .step(&mut params, &fixture_cpu_ctx(), &fixture_reference_registry(), |_p, _ctx, _reg| {
                let mut graph = GradGraph::default();
                let leaf = graph.record_leaf("w".into());
                let node = graph.record(
                    Box::new(ConstAdjoint { grad: grad.clone() }),
                    vec![crate::train::GradEdge { node: leaf, slot: 0 }],
                    vec![],
                );
                graph.set_root(crate::train::GradEdge { node, slot: 0 });
                Ok(TrainStep {
                    loss: 0.5,
                    graph,
                    root_grads: vec![fixture_f32(&[1], &[1.0])],
                })
            })
            .expect("trainer step");

        assert_eq!(loss, 0.5);
        let g = read_f32(params.get("w").expect("w").grad().expect("grad"));
        assert_eq!(g, &[0.5]);
        let w_after = read_f32(params.get("w").expect("w").tensor());
        assert!((w_after[0] - 1.95).abs() < 1e-5, "w after step: {w_after:?}");
    });

    crate::rstest!(trainer_step_module_updates_layer_parameters, [] {
        let mut net = ModuleTree::new("net");
        net.add_param(Parameter::trainable("w", fixture_f32(&[1], &[2.0])));
        // 叶子 w 反传梯度固定 0.5；SGD lr=0.1 无动量无衰减：w ← 2.0 − 0.1·0.5 = 1.95。
        let grad = fixture_f32(&[1], &[0.5]);
        let cfg = SgdConfig {
            lr: 0.1,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
        };
        let mut trainer = Trainer::with_optimizer(Box::new(crate::train::Sgd::new(cfg)));

        let loss = trainer
            .step_module(
                &mut net,
                &fixture_cpu_ctx(),
                &fixture_reference_registry(),
                |_p, _ctx, _reg| {
                    let mut graph = GradGraph::default();
                    let leaf = graph.record_leaf("w".into());
                    let node = graph.record(
                        Box::new(ConstAdjoint { grad: grad.clone() }),
                        vec![crate::train::GradEdge { node: leaf, slot: 0 }],
                        vec![],
                    );
                    graph.set_root(crate::train::GradEdge { node, slot: 0 });
                    Ok(TrainStep {
                        loss: 0.5,
                        graph,
                        root_grads: vec![fixture_f32(&[1], &[1.0])],
                    })
                },
            )
            .expect("step_module");

        assert_eq!(loss, 0.5);
        let params = net.parameters();
        let w = params.first().expect("layer param w");
        // 梯度与更新后权重都回填回层实例自身参数槽。
        let g = read_f32(w.grad().expect("grad"));
        assert_eq!(g, &[0.5]);
        let w_after = read_f32(w.tensor());
        assert!((w_after[0] - 1.95).abs() < 1e-5, "w after step: {w_after:?}");
    });

    crate::rstest!(trainer_zero_grad_clears_stale_gradient_before_backward, [] {
        let mut w = Parameter::trainable("w", fixture_f32(&[1], &[2.0]));
        w.set_grad(Some(fixture_f32(&[1], &[9.0])));
        let mut params = ParameterSet::new(vec![w]);
        let grad = fixture_f32(&[1], &[0.25]);
        let cfg = SgdConfig::default();
        let mut trainer = Trainer::with_optimizer(Box::new(crate::train::Sgd::new(cfg)));

        trainer
            .step(&mut params, &fixture_cpu_ctx(), &fixture_reference_registry(), |_p, _ctx, _reg| {
                let mut graph = GradGraph::default();
                let leaf = graph.record_leaf("w".into());
                let node = graph.record(
                    Box::new(ConstAdjoint { grad: grad.clone() }),
                    vec![crate::train::GradEdge { node: leaf, slot: 0 }],
                    vec![],
                );
                graph.set_root(crate::train::GradEdge { node, slot: 0 });
                Ok(TrainStep {
                    loss: 1.0,
                    graph,
                    root_grads: vec![fixture_f32(&[1], &[1.0])],
                })
            })
            .expect("step");

        // 旧梯度 9.0 被 zero_grad 清掉，再由本次反传写入 0.25，不与旧值叠加。
        let g = read_f32(params.get("w").expect("w").grad().expect("grad"));
        assert_eq!(g, &[0.25]);
    });

    crate::rstest!(trainer_from_config_builds_configured_optimizer, [] {
        let sgd = TrainConfig {
            loss: Default::default(),
            set: None,
            optimizer: OptimizerConfig::Sgd(SgdConfig {
                lr: 0.02,
                ..Default::default()
            }),
            scheduler: None,
            metrics: Default::default(),
            param_groups: vec![],
        };
        let trainer = Trainer::from_config(&sgd).expect("sgd trainer");
        assert_eq!(trainer.optimizer_name(), "SGD");

        let adamw = TrainConfig::default();
        let trainer = Trainer::from_config(&adamw).expect("adamw trainer");
        assert_eq!(trainer.optimizer_name(), "AdamW");
    });

    crate::rstest!(trainer_scheduler_scales_lr_across_steps, [] {
        let w = Parameter::trainable("w", fixture_f32(&[1], &[2.0]));
        let mut params = ParameterSet::new(vec![w]);
        let grad = fixture_f32(&[1], &[0.5]);
        let cfg = TrainConfig {
            loss: Default::default(),
            set: None,
            optimizer: OptimizerConfig::Sgd(SgdConfig {
                lr: 0.1,
                ..Default::default()
            }),
            // 每步乘 0.5：步 0 lr=0.1，步 1 lr=0.05，步 2 lr=0.025。
            scheduler: Some(LrSchedulerConfig::Step {
                gamma: 0.5,
                step_size: 1,
            }),
            metrics: Default::default(),
            param_groups: vec![],
        };
        let mut trainer = Trainer::from_config(&cfg).expect("trainer");
        assert_eq!(trainer.current_lr(), 0.1);

        let ctx = fixture_cpu_ctx();
        let registry = fixture_reference_registry();

        trainer
            .step(&mut params, &ctx, &registry, |_p, _ctx, _reg| {
                let mut graph = GradGraph::default();
                let leaf = graph.record_leaf("w".into());
                let node = graph.record(
                    Box::new(ConstAdjoint {
                        grad: grad.clone(),
                    }),
                    vec![crate::train::GradEdge { node: leaf, slot: 0 }],
                    vec![],
                );
                graph.set_root(crate::train::GradEdge { node, slot: 0 });
                Ok(TrainStep {
                    loss: 0.5,
                    graph,
                    root_grads: vec![fixture_f32(&[1], &[1.0])],
                })
            })
            .expect("step 0");
        // 步 0 用 factor(0)=1.0：w ← 2.0 − 0.1·0.5 = 1.95；当前 lr 仍为 0.1，步数 +1。
        assert!((trainer.current_lr() - 0.1).abs() < 1e-6);
        assert_eq!(trainer.step_count(), 1);

        trainer
            .step(&mut params, &ctx, &registry, |_p, _ctx, _reg| {
                let mut graph = GradGraph::default();
                let leaf = graph.record_leaf("w".into());
                let node = graph.record(
                    Box::new(ConstAdjoint {
                        grad: grad.clone(),
                    }),
                    vec![crate::train::GradEdge { node: leaf, slot: 0 }],
                    vec![],
                );
                graph.set_root(crate::train::GradEdge { node, slot: 0 });
                Ok(TrainStep {
                    loss: 0.5,
                    graph,
                    root_grads: vec![fixture_f32(&[1], &[1.0])],
                })
            })
            .expect("step 1");
        // 步 1 用 factor(1)=0.5：w ← 1.95 − 0.05·0.5 = 1.925；当前 lr 回填为 0.05，步数 +1。
        assert!((trainer.current_lr() - 0.05).abs() < 1e-6);
        assert_eq!(trainer.step_count(), 2);
        let w_after = read_f32(params.get("w").expect("w").tensor());
        assert!((w_after[0] - 1.925).abs() < 1e-5, "w after steps: {w_after:?}");
    });

    crate::rstest!(trainer_resume_restores_state_and_step, [] {
        // 用带动量 SGD 跑一步制造快照（动量轨迹见 optimizer 对拍），再经 Trainer::resume
        // 重建并把全局步数拨到 42：优化器状态回填、步数口径与调度器乘子均生效。
        let cfg = TrainConfig {
            loss: Default::default(),
            set: None,
            optimizer: OptimizerConfig::Sgd(SgdConfig {
                lr: 0.1,
                momentum: 0.9,
                ..Default::default()
            }),
            scheduler: None,
            metrics: Default::default(),
            param_groups: vec![],
        };
        let mut opt = cfg.optimizer.build().expect("build");
        let (mut params, ctx, registry) = {
            let param = crate::prof::parameter::Parameter::trainable("w", fixture_f32(&[1], &[1.0]));
            let mut set = crate::prof::parameter::ParameterSet::new(vec![param]);
            set.get_mut("w")
                .expect("param")
                .set_grad(Some(fixture_f32(&[1], &[0.5])));
            (set, fixture_cpu_ctx(), fixture_reference_registry())
        };
        opt.step(&mut params, &ctx, &registry).expect("step");
        let snap = opt.snapshot();
        let trainer = Trainer::resume(&cfg, &snap, 42).expect("resume");
        assert_eq!(trainer.step_count(), 42);
        assert_eq!(trainer.optimizer_name(), "SGD");
        assert_eq!(trainer.current_lr(), 0.1);
    });
}
