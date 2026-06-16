# PWR 燃料棒二维轴对称共轭传热与湍流流场数值求解

基于 **FiPy 4.0.2** 有限体积法,对压水堆(PWR)单根燃料棒及其冷却剂环形通道做
**二维轴对称 (r-z) 稳态共轭传热 + 湍流流场**数值求解。

固体域(燃料芯块 / 氦气隙 / 锆-4 包壳)与冷却剂流体域在同一套轴对称网格上联立求解,
固-流界面的温度与热流连续性由面调和平均的导热系数自然保证。冷却剂速度由**求解动量方程**
得到(充分发展段径向动量方程 + 入口发展段边界层方程),与传热共享同一湍流涡粘,物理自洽。

## 主要结果

| 指标 | 结果 |
|---|---|
| 燃料中心峰值温度 | $1568\ \text{°C}$(不熔,UO₂ 熔点 $2800\ \text{°C}$) |
| 冷却剂进/出口温度 | $290 \to 336\ \text{°C}$(能量平衡误差 $<1\%$) |
| 整体能量平衡 $Q_{\text{cool}}/Q_{\text{src}}$ | $1.000$ |
| 壁面 Nusselt 数 | Dittus-Boelter $\pm 15\%$ |
| 充分发展速度剖面 $u_{\max}/u_{\text{in}}$ | $1.18$ |
| 轴向压力梯度 $dp/dz$ | $-6104\ \text{Pa/m}$ |
| 水力入口长度 $L_h$ | $23.5\ \text{mm}$ |
| 壁面律 $u^+(y^+)$ 对数层误差 | $<1\%$ |

## 项目结构

```
├── params.py              # 几何/工况/物性/关联式/湍流常数
├── flow_solver.py         # 充分发展段径向动量方程求解 → u(r)、μ_t(r)
├── bl_solver.py           # 入口发展段边界层方程(沿z推进 + 壁面律)→ u(r,z)
├── solver2d_fipy.py       # 2D 共轭传热求解器核心(对流速度/涡粘取自 flow_solver)
├── main2d.py              # 主算例:跑 solve_2d + 边界层,出 11 张图 + 指标
├── tests/                 # 42 项测试(params 15 + flow 8 + bl 12 + solver2d 7)
├── figures/               # 输出图(11 张:5 热工 + 4 充分发展流场 + 2 边界层)
├── requirements.txt
├── CFD技术报告.md                  # 技术报告(最终交付)
└── 2D轴对称共轭传热_实现文档.md      # 详细实现文档(含排查记录)
```

## 运行

需要 conda 环境 `CFD-env`(含 FiPy 4.0.2):

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate CFD-env
cd CFD_project
PYTHONPATH=. python -m pytest tests/ -v        # 42 项测试
PYTHONPATH=. python main2d.py                  # 重新生成全部 11 张图 + 指标摘要
```

## 核心方法

- **共轭传热**:固-流统一方程,界面温度/热流连续由调和平均自然保证。
- **守恒对流系数**:用守恒质量流 $\rho_{\text{in}}u(r)$ × $c_p$(标量)保证严格能量守恒。
- **充分发展段动量方程**:$(1/r)\,d/dr(r\mu_{\text{eff}}\,du_z/dr)=dp/dz$;$dp/dz$ 由质量守恒线性缩放一步解出。
- **入口发展段边界层方程**:沿 $z$ 隐式推进求解抛物型边界层方程,近壁配通用壁面律(wall function)反解 $u_\tau$。
- **van Driest 混合长度**闭合:同一 $\mu_t$ 同时驱动动量($\mu_{\text{eff}}$)与传热($k_{\text{turb}}$)。

详见 [`CFD技术报告.md`](CFD技术报告.md)。
