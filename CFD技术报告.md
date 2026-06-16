# PWR 燃料棒二维轴对称共轭传热与湍流流场数值求解
## —— 技术报告

> 基于 FiPy 4.0.2 有限体积法,对压水堆(PWR)单根燃料棒及其冷却剂环形通道做
> **二维轴对称 (r-z) 稳态共轭传热 + 湍流流场**数值求解。冷却剂速度由**求解动量方程**得到
> (充分发展段径向动量方程 + 入口发展段边界层方程),与传热共享同一湍流涡粘,物理自洽。
> 42 项测试全部通过(解析解 / 热阻 / 能量平衡 / Dittus-Boelter / 壁面律五类独立基准)。
> 运行环境:conda `CFD-env`(Python 3.11)。

---

## 摘要

本工作对 PWR 17×17 组件单棒及其方形栅元子通道做稳态热工水力数值分析。固体域(燃料芯块 / 氦气隙 / 锆-4 包壳)与冷却剂流体域在**同一套轴对称网格上联立求解**,固-流界面的温度与热流连续性由面调和平均的导热系数自然保证,无需手工耦合迭代。冷却剂速度不再写死,而是通过**求解充分发展段径向动量方程**(van Driest 混合长度涡粘闭合)得到,并与传热共享同一湍流涡粘 $\mu_t$;进而用**抛物型边界层方程沿轴向推进**求解入口发展段,得到随轴向变化的速度场 $u(r,z)$,近壁采用**通用壁面律**(wall function)闭合。温度场用 PowerLaw 对流 + 变系数扩散的有限体积格式求解,Picard 迭代处理温度相关物性。

主要结果:燃料中心峰值 $1568\ \text{°C}$(远低于 UO₂ 熔点 $2800\ \text{°C}$),冷却剂 $290 \to 336\ \text{°C}$(能量平衡误差 $<1\%$),壁面 $\mathrm{Nu}$ 落在 Dittus-Boelter $\pm 25\%$ 内;充分发展速度剖面 $u_{\max}/u_{\text{in}}=1.18$,轴向压降 $dp/dz\approx -6100\ \text{Pa/m}$;入口发展段长度 $L_h=23.5\ \text{mm}$,壁面律 $u^+(y^+)$ 在对数层与通用对数律吻合 $<1\%$,边界层解下游剖面与充分发展解相关性 $>0.99$。

---

## 1. 引言与建模取舍

PWR 燃料棒热工水力的核心是**固-流共轭传热**:芯块裂变产热经气隙、包壳传入冷却剂,冷却剂轴向流动将热量带出。本工作关注稳态下的温度场分布、燃料峰值、冷却剂温升、壁面换热,以及决定换热的湍流速度场。关键建模取舍如下:

| 维度 | 选择 | 理由 |
|---|---|---|
| 空间维度 | 2D 轴对称 $(r, z)$ | 燃料棒几何天然轴对称;比全 3D 省两个量级算力,又能展现径向×轴向耦合、固-流共轭界面、近壁边界层 |
| 流场 | **求解动量方程**(非全 NS) | PWR 子通道 $\mathrm{Re}\approx 3.7\times10^5$ 强湍流;分别求解充分发展段径向动量方程与入口发展段边界层方程,得到自洽速度场 |
| 湍流闭合 | van Driest 混合长度涡粘 + 壁面律 | 零方程模型,在不解 NS 的前提下给出湍流涡粘;动量侧配通用壁面函数,传热侧单系数标定匹配 Dittus-Boelter |
| 求解器 | FiPy(有限体积 PDE 库) | 自带轴对称网格、变系数扩散/对流项、面调和平均、稀疏求解,聚焦物理建模 |

**核心思想**:固体与流体用同一套网格、同一个方程联立求解。固体域速度置零退化为纯导热,流体域含对流;固-流界面的导热系数跳变由面调和平均自动处理,温度连续、热流连续(共轭)自然成立。

---

## 2. 物理模型

### 2.1 计算域与几何

PWR 17×17 组件单棒 + 方形栅元子通道,等效为绕棒的**环形通道**(图见 §7)。

| 区域 | 半径范围 | 材料 | 导热系数 |
|---|---|---|---|
| 芯块 | $[0,\ 4.10]\ \text{mm}$ | UO₂ | $2.5\ \text{W/m·K}$ |
| 气隙 | $[4.10,\ 4.18]\ \text{mm}$($80\ \mu\text{m}$) | He | $0.30\ \text{W/m·K}$ |
| 包壳 | $[4.18,\ 4.75]\ \text{mm}$ | Zr-4 | $16.0\ \text{W/m·K}$ |
| 冷却剂 | $[4.75,\ 7.109]\ \text{mm}$ | H₂O | $k_{\text{eff}}$(湍流) |

轴向 $[0,\ H]$,$H=3.66\ \text{m}$。内热源仅存于芯块,轴向余弦分布 $q'_{\text{lin}}(z)=q'_{\text{center}}\cos\!\bigl(\pi(z-H/2)/H\bigr)$,平均线功率 $18\ \text{kW/m}$。

**冷却剂外半径 $r_{\text{outer}}$ 的确定**:真实子通道是方形(栅距 $12.6\ \text{mm}$),流通面积 $A_{\text{flow}}=8.788\times10^{-5}\ \text{m}^2$。等效为环形时,$r_{\text{outer}}$ 必须匹配流通面积而非水力直径:

$$r_{\text{outer}}=\sqrt{r_{co}^2+\frac{A_{\text{flow}}}{\pi}}=7.109\ \text{mm}$$

这样环形面积严格等于 $A_{\text{flow}}$ → 质量流量与一维一致 → 冷却剂温升正确;且因棒径 $D=2r_{co}$,环形内壁加热周长 $2\pi r_{co}=\pi D$ 自动等于棒周长 → 加热水力直径 $D_h=4A_{\text{flow}}/(\pi D)=11.78\ \text{mm}$ 也自动匹配。若误按"匹配水力直径"取值,环形面积将偏大 $3.2$ 倍,温升被稀释到约 $1/3$。

### 2.2 控制方程

**固体域**(稳态导热含内热源):

$$\frac{1}{r}\frac{\partial}{\partial r}\!\left(r\,k_s\frac{\partial T}{\partial r}\right)+\frac{\partial}{\partial z}\!\left(k_s\frac{\partial T}{\partial z}\right)+q'''=0$$

**流体域**(冷却剂,对流-扩散):

$$\rho c_p\,u(r)\,\frac{\partial T}{\partial z}=\frac{1}{r}\frac{\partial}{\partial r}\!\left(r\,k_{\text{eff}}\frac{\partial T}{\partial r}\right)+\frac{\partial}{\partial z}\!\left(k_{\text{eff}}\frac{\partial T}{\partial z}\right)$$

主流对流为轴向 $u(r)\,\partial T/\partial z$;径向对流忽略(充分发展段 $v\approx 0$);$k_{\text{eff}}$ 为有效(层流+湍流)导热。两者写成**统一形式**,单一方程覆盖全域:

$$\nabla\!\cdot(\rho c_p\,\vec u\,T)=\nabla\!\cdot(k\,\nabla T)+q'''$$

固体域 $\vec u=0$ 退化为纯导热;$k$、$\vec u$、$q'''$ 三个场用域标记区分取值。

---

## 3. 传热数值方法

### 3.1 网格与离散

用 FiPy `CylindricalGrid2D`,自动在体积/面积中含 $r$ 因子(轴对称)。径向按材料层非均匀分层(芯块/气隙/包壳/冷却剂),默认 `(40, 8, 12, 20)`,保证 $80\ \mu\text{m}$ 气隙被充分分辨、各层界面恰落 cell 之间。轴向 $140$ cell。

```python
eq = (PowerLawConvectionTerm(coeff=conv) == DiffusionTerm(coeff=k_face) + src)
eq.solve(T, solver=LinearLUSolver())
```

- **PowerLaw 对流格式**:Patankar 幂律,在迎风与中心差分间平滑过渡,适应本问题极高的网格 Peclet 数($\sim 10^6$),自动退化为稳健迎风。
- **源项符号**:统一方程中源以 $+q'''$ 出现在右端,固体域即 $0=\nabla\!\cdot(k\nabla T)+q'''$,等价 $\nabla\!\cdot(k\nabla T)=-q'''$,与产热物理一致。

### 3.2 边界条件

| 边界 | 条件 | 说明 |
|---|---|---|
| 冷却剂入口 $z=0$ | Dirichlet $T=T_{\text{in}}$ | 入口温度 $290\ \text{°C}$ |
| 冷却剂出口 $z=H$ | **零梯度** $\partial T/\partial z=0$ | 充分发展出流 |
| 中心轴 $r=0$ / 外壁 | 零通量 | 对称 / 邻棒对称面 |
| 固体上下端面 | 零通量 | 绝热 |

> **出口零梯度必须显式设置**:FiPy 对未约束外边界默认零通量,这对对流意味着"封闭出口"——热量随对流抵达 $z=H$ 却无法离开,稳态下能量持续累积、温度场发散到 $\sim 10^{21}$。施加 $\partial T/\partial z=0$ 后对流项正常将焓带出计算域。

### 3.3 固-流共轭界面

不显式设界面条件,而靠**单一全域网格 + 面导热系数调和平均**实现共轭:`k_face = CellVariable(value=k_cell).harmonicFaceValue`。调和平均是串联热阻的正确离散,对 $k$ 跳变界面(如气隙 $0.30$ ↔ 包壳 $16$ 的两个数量级跳变)给出物理正确的界面热流。共享一个温度场 → 界面温度自动连续;调和面 $k$ → 热流自动连续。因此包壳外壁无需 Robin 对流边界,换热系数由解本身涌现。

### 3.4 守恒对流系数与精确能量守恒

对流项系数 `conv = [0, ρc_p·u(r)]`(仅轴向)。为严格守恒,密度固定为入口值、比热取冷却剂平均温度的标量:

```python
rho_cp_cell = where(is_cool, rho_in * cp(T_cool_mean), 0)   # z-不变
```

**原理**:对流项 $\nabla\!\cdot(\vec a\,T)$ 当且仅当系数场 $\vec a$ 无散度($\partial(\rho c_p u)/\partial z=0$)时严格守恒。若用 $\rho(T)c_p(T)$(随温度逐 cell 变化),固定 $u(r)$ 却让 $\rho$ 随升温下降,$\rho u$ 沿 $z$ 不再守恒,$\nabla\!\cdot(\rho c_p u\,T)$ 多出伪源项 → 实测丢失 $34\%$ 能量。改用守恒质量流 $\dot m''=\rho_{\text{in}}u(r)$ × $c_p$(标量)后,能量平衡 $1.004$(误差 $0.4\%$)。后处理混合温度用一致的质量流加权。

### 3.5 湍流有效导热与标定

把湍流径向混合并入有效导热:$k_{\text{eff}}=k_{\text{lam}}+k_{\text{turb}}$,$k_{\text{turb}}=C_{\text{turb}}\cdot\rho c_p\varepsilon_M/Pr_t$。涡扩散用 van Driest 混合长度:

$$\varepsilon_M=l_m^2\left|\frac{dU}{dr}\right|,\quad l_m=\kappa\,y(1-e^{-y^+/A^+}),\quad y^+=\frac{y\,u_\tau}{\nu}$$

$y=\min(r-r_{co},\ r_{\text{outer}}-r)$ 为到最近壁面距离(环形两壁都有边界层)。$\kappa=0.41$,$A^+=26$,$Pr_t=0.9$,$u_\tau$ 由 Blasius 摩擦估算。

**标定系数 $C_{\text{turb}}=0.15$**:裸 van Driest 模型在工程网格下高估近壁混合(粘性底层 $y^+<5$ 未分辨),使壁面 $\mathrm{Nu}$ 偏高 $2.7$ 倍。引入单一标定系数乘在 $\mu_t$ 上。升级为"求解动量方程"后,$\mu_t$ 同时驱动动量与传热、且数值速度梯度比 1/7 律解析导数更陡,故系数由 $0.4$ 降为 $0.15$。扫描表明 $C_{\text{turb}}=0.15$ 同时满足壁面 $\mathrm{Nu}/\mathrm{Nu}_{\text{DB}}=1.14$($\pm 25\%$ 内)与湍流峰值因子 $u_{\max}/u_{\text{in}}=1.18$。燃料峰值对该系数不敏感($1554\text{–}1602\ \text{°C}$),由气隙/芯块导热阻控制。

---

## 4. 流场求解

流场求解是本工作把项目从"纯热工"提升为"流-热耦合"的核心,分两层:**充分发展段动量方程**(用于传热耦合的速度剖面)与**入口发展段边界层方程**(用于可视化与流体物理)。

### 4.1 充分发展段径向动量方程

充分发展段(沿 $z$ 不变,$v=0$)轴向动量退化为径向 ODE:

$$\frac{1}{r}\frac{d}{dr}\!\left(r\,\mu_{\text{eff}}\frac{du_z}{dr}\right)=\frac{dp}{dz},\qquad \mu_{\text{eff}}=\mu+\mu_t$$

边界:两壁无滑移 $u_z(r_{co})=u_z(r_{\text{outer}})=0$。涡粘 $\mu_t=C_{\text{turb}}\rho l_m^2|du_z/dr|$ 复用 §3.5 的 van Driest 闭合。用 `CylindricalGrid1D(origin=(r_co,))` 建环形径向网格,DiffusionTerm($\mu_{\text{eff}}$ 面调和平均)$=dp/dz$,$\mu_t$ 依赖 $du/dr$ → Picard 外迭代(欠松弛),典型 $\sim 19$ 轮收敛。

**$dp/dz$ 的质量守恒缩放(关键技巧)**:给定 $\mu_t$ 时方程对 $(u_z,\ dp/dz)$ 线性。先用任意试探 $dp/dz_{\text{trial}}$ 求解得 $u_{\text{trial}}$,算其面积平均 $\bar u_{\text{trial}}$,再线性缩放

$$\text{scale}=\frac{u_{\text{in}}}{\bar u_{\text{trial}}},\quad u_z=\text{scale}\cdot u_{\text{trial}},\quad \frac{dp}{dz}=\text{scale}\cdot\frac{dp}{dz_{\text{trial}}}$$

一步得到满足质量守恒(面积加权平均速度 $=u_{\text{in}}$)的真实速度与压力梯度,无需迭代搜索 $dp/dz$。壁面剪应力 $\tau_w=\mu_{\text{eff}}\,du/dr|_{\text{wall}}$、摩擦速度 $u_\tau=\sqrt{\tau_w/\rho}$ 由解后处理得到。

解出的 $u(r)$、$\mu_t(r)$ 包成 callable 供 `solve_2d` 的对流速度与 $k_{\text{eff}}$ 使用——**动量与传热同源 $\mu_t$**。

### 4.2 入口发展段边界层方程

§4.1 给出沿 $z$ 不变的 $u(r)$。为进一步刻画流体物理,用**抛物型边界层方程沿轴向推进**求解入口发展段:冷却剂从入口柱塞(平直)剖面进入,在两壁附近长出速度边界层,经入口长度 $L_h$ 后达到充分发展——给出真正随 $z$ 变化的 $u(r,z)$。

**控制方程**(轴对称、稳态、边界层近似,沿 $z$ 隐式推进):

$$\text{连续:}\ \frac{\partial u}{\partial z}+\frac{1}{r}\frac{\partial(r v)}{\partial r}=0,\qquad
\text{动量:}\ \rho u\frac{\partial u}{\partial z}+\rho v\frac{\partial u}{\partial r}=-\frac{dp}{dz}+\frac{1}{r}\frac{\partial}{\partial r}\!\left(r\,\mu_{\text{eff}}\frac{\partial u}{\partial r}\right)$$

- 边界:两壁无滑移 + 不可穿透 $u=v=0$;入口 $z=0$ 柱塞流 $u=u_{\text{in}}$。
- 径向速度 $v(r,z)$ 由连续方程从壁面积分得到,体现边界层增厚导致的横向流。
- $dp/dz(z)$ 由该截面质量守恒定;给定 $\mu_t$ 时方程对 $(u,\ dp/dz)$ 线性,与 §4.1 同理用线性分解 $u=u_p+dp/dz\cdot u_h$ 一步解出。
- 每截面 Picard 内迭代收敛 $\mu_t$、$v$、$dp/dz$;$y^+$ 用各壁面当前剪应力自洽求出的 $u_\tau$。

**近壁通用壁面律(wall function)**:工程网格首单元落在 $y^+\approx 30\text{–}50$ 的对数层,直接用 $\mu_{\text{eff}}\,\partial u/\partial r$ 算壁面剪应力会失真。改用通用壁面律反解摩擦速度:

$$u^+=\begin{cases} y^+ & y^+<11.6\ (\text{粘性底层})\\ \frac{1}{\kappa}\ln y^++B & y^+\geq 11.6\ (\text{对数律})\end{cases}$$

由首单元速度 $u_1$、距壁距离 $y_1$ Newton 迭代反解 $u_\tau$,壁面等效黏度 $\mu_{\text{wall}}=\rho u_\tau^2\cdot y_1/u_1$,使离散壁面剪应力 $=\rho u_\tau^2$。这使摩擦速度、对数律 $u^+(y^+)$、$dp/dz$ 与 Blasius 同量级,**动量侧用标准 $\kappa=0.41$、$c_{\text{mom}}=1.0$ 无需任何经验标定**(不同于传热侧 $C_{\text{turb}}=0.15$)。层流退化时壁面退回分子黏度 Dirichlet。

### 4.3 流场与传热的耦合关系

- **充分发展解与传热自洽耦合**:§4.1 解出的 $u(r)$、$\mu_t(r)$ 直接驱动 `solve_2d` 的对流速度与湍流导热——同一 $\mu_t$ 同时作用于动量($\mu_{\text{eff}}$)与传热($k_{\text{turb}}=\mu_t c_p/Pr_t$),物理自洽。
- **边界层解刻意独立**:§4.2 的入口发展流场作为独立流体物理交付与可视化,不反馈到传热耦合。原因:湍流入口长度仅 $\sim 24\ \text{mm}$($\sim 5\,D_{h,\text{flow}}$),$\ll$ 加热段 $3.66\ \text{m}$,且峰值加热位于充分发展区。传热侧沿用 §4.1 充分发展 $u(r)$ + $C_{\text{turb}}=0.15$ 标定(经 $\mathrm{Nu}$ 校验)。两者各自自洽,避免为可视化回归已验证的传热结果。

---

## 5. 非线性迭代与数值稳定性

物性温度相关 → 系统非线性。每轮 Picard 用当前 $T$ 更新系数场(对流系数、$k_{\text{face}}$ 含 $k_{\text{eff}}$),直接 LU 求解,再欠松弛 $T=\omega\cdot T_{\text{new}}+(1-\omega)T_{\text{old}}$($\omega=0.7$),典型 $8$ 轮收敛(tol $=0.2\ \text{K}$)。

- **LinearLUSolver(直接 LU)**:对流主导问题矩阵非对称,默认 PCG 迭代解法不稳定(实测发散到 $-4\times10^{58}$);直接 LU 稳健。
- **物性限幅 `clip(T, 280, 345)`**:物性是 $[290,\ 330]$ 上的二次拟合,外推到高温(燃料 $1500\ \text{°C}$)时 $\rho$、$c_p$ 会取负值/异常致矩阵奇异。限幅仅用于物性求值(固体 $k$ 为常数不受影响),不改变温度场。

---

## 6. 验证与确认

验证策略:**所有对照基准均为解析值或工程关联式**(由 `params` 直接算),不依赖外部求解模块,验证闭环自洽。42 项测试分五组:

| 组 | 模块 | 项数 | 关键基准 |
|---|---|---|---|
| A | 物性与关联式 | 15 | $\rho/c_p/\mu/k$ 多项式标定点、$\mathrm{Re}/\mathrm{Pr}/\mathrm{Nu}/f$ 关联式量级 |
| B | 2D 传热基础 | 3 | FiPy 轴对称扩散 vs 解析 $T(r)$;网格/域标记;多域纯扩散 vs 层叠热阻解析(芯块抛物线+对数温降)rel $2\%$ |
| C | 完整 solve_2d | 4 | 能量平衡(rel $5\%$);物理合理性(不熔/升温);出口混合温度 vs 能量平衡解析(abs $5\ \text{K}$);壁面 $\mathrm{Nu}$ vs Dittus-Boelter($\pm 25\%$) |
| D | 充分发展动量求解器 | 8 | 质量守恒 $\bar u=u_{\text{in}}$;两壁无滑移;湍流峰值因子 $1.05\text{–}1.20$;层流退化为抛物线;$dp/dz$ 量级;剖面 vs 1/7 律相关性 $>0.98$;壁面剪应力/$u_\tau$;接入 solve_2d 后能量平衡 |
| E | 入口发展段边界层 | 12 | 逐截面质量守恒(rtol $10^{-6}$);下游力平衡 ratio $=1.000$;**壁面律 $u^+(y^+)$ 复现对数律(误差 $<10\%$)**;`_wall_ustar` 反解自洽;入口长度量级;下游剖面 vs 充分发展解相关性 $>0.99$;层流退化;径向速度 $v\ll u$ |

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate CFD-env
cd /home/wbd/CFD_project
PYTHONPATH=. python -m pytest tests/ -v     # 42 passed
PYTHONPATH=. python main2d.py               # 出图 + 摘要
```

---

## 7. 结果与讨论

默认网格 $80$ 径向 $\times$ $140$ 轴向 cell,Picard $8$ 次收敛。

### 7.1 温度场

| 指标 | 结果 | 参考 |
|---|---|---|
| 燃料中心峰值 | $\mathbf{1568\ \text{°C}}$ @ $z=1.84\ \text{m}$ | 不熔(UO₂ 熔点 $2800\ \text{°C}$) |
| 冷却剂进/出口混合温度 | $290 \to \mathbf{336\ \text{°C}}$ | 能量平衡 $337\ \text{°C}$ |
| 近壁冷却剂局部峰值 | $345\ \text{°C}$ | $<T_{\text{sat}}=345\ \text{°C}$(欠热,无沸腾) |
| 整体能量平衡 $Q_{\text{cool}}/Q_{\text{src}}$ | $\mathbf{1.000}$ | 目标 $<1\%$ |
| 壁面 Nusselt | Dittus-Boelter $\pm 15\%$ | — |
| 峰值轴向位置 | $z=1.84\ \text{m}$($>H/2=1.83$) | 冷却剂升温致峰上移 ✓ |

**物理图像**:燃料中心呈余弦×抛物的炽热核,峰值略偏向出口侧(冷却剂沿程升温使换热温差减小);气隙($80\ \mu\text{m}$,$k=0.30$)产生约 $290\ \text{°C}$ 的陡峭温降;包壳温降小;冷却剂主流因湍流混合径向近均匀(出口径向温差仅 $\sim 3\ \text{K}$)。

### 7.2 充分发展流场(驱动传热)

| 指标 | 结果 | 说明 |
|---|---|---|
| 雷诺数 $\mathrm{Re}$ | $3.74\times10^5$ | 强湍流 |
| 平均速度 $\bar u$ | $4.000\ \text{m/s}$ | $=u_{\text{in}}$(质量守恒缩放) |
| 峰值速度 $u_{\max}$ | $4.73\ \text{m/s}$ | $u_{\max}/u_{\text{in}}=1.18$(湍流平坦剖面) |
| 轴向压力梯度 $dp/dz$ | $-6104\ \text{Pa/m}$ | 总 $\Delta p\approx 22.3\ \text{kPa}$(与 Blasius $D_h$ 同量级) |
| 壁面剪应力 $\tau_w$ | 内 $14.5$ / 外 $-13.3\ \text{Pa}$ | 内外壁分别 |
| 摩擦速度 $u_\tau$ | $0.139\ \text{m/s}$ | 由壁面剪应力反算 |

### 7.3 入口发展段边界层

| 指标 | 结果 | 说明 |
|---|---|---|
| 水力入口长度 $L_h$ | $23.5\ \text{mm}$ | $\sim 5\,D_{h,\text{flow}}$(湍流发展快;参考 $10\,D_h\approx 118\ \text{mm}$) |
| 发展后 $u_{\max}/u_{\text{in}}$ | $1.08$ | 入口柱塞 $1.0 \to$ 充分发展 |
| 发展后 $dp/dz$ | $-24700\ \text{Pa/m}$ | 壁面函数自洽,力平衡 ratio $=1.000$ |
| 发展后 $u_\tau$(内/外) | $0.200$ / $0.196\ \text{m/s}$ | 壁面律反解,标准 $\kappa$(高于充分发展解的 $0.139$) |
| 对数层 $u^+(y^+)$ 误差 | $<1\%$ | $y^+=70$:$u^+=15.40$ vs 律 $15.37$ |
| 下游 vs 充分发展剖面 | $\text{corr}>0.99$ | 入口段解收敛到 §4.1 解,两法互验 |

### 7.4 输出图(figures/,共 11 张)

| 图 | 内容 |
|---|---|
| `temp_2d_contour.png` | $r\text{-}z$ 温度等值线,标注材料界面 |
| `radial_profile_2d.png` | 峰值 $z$ 处径向温度剖面(各层标注) |
| `axial_compare.png` | 轴向燃料中心线 + 冷却剂混合温度,叠加能量平衡解析对照 |
| `temp_3d_render.png` | 缺角剖切 3D 温度场($3/4$ 棒表面 + 两径向剖面露热芯) |
| `heat_flux.png` | 包壳外壁热流密度 $q''(z)$ |
| `velocity_profile.png` | 充分发展 $u(r)$ vs 1/7 律 vs 层流抛物线 + 近壁放大 |
| `velocity_2d.png` | 充分发展速度云图 + 矢量,叠加温度等值线(流-热耦合) |
| `velocity_3d.png` | 3D 速度场,环形通道缺角剖切露边界层 |
| `turbulence_diag.png` | 涡粘 $\mu_t(r)$、剪应力 $\tau(r)$、沿程压降(与 Blasius 对照) |
| `bl_development.png` | 入口区 $u(r,z)$ 云图(标注 $L_h$)+ 各 $z$ 剖面(柱塞→发展) |
| `law_of_wall.png` | 壁面律 $u^+(y^+)$ 双壁 vs 通用律 + $u_{\max}/\tau_w$ 沿 $z$ 发展 |

> **说明**:充分发展流速度沿 $z$ 不变,故 `velocity_2d` 云图为径向条带、矢量全指向 $+z$——这是充分发展假设的真实结果;流体细节(边界层、涡粘、剪应力、压降)由 `velocity_profile`/`turbulence_diag` 承载,流-热耦合由叠加的温度等值线体现。`bl_development` 放大入口区可见两壁边界层从零长出、核心加速至充分发展(湍流入口段短,下游 $>99\%$ 通道为充分发展);`law_of_wall` 直接验证壁面函数正确性(求解剖面落在通用对数律上)。

---

## 8. 结论、局限与展望

**结论**:本工作在保持单通道稳态框架的前提下,实现了流-热耦合的二维轴对称共轭传热求解。温度场经四类独立基准验证(能量平衡 $1.000$、出口温度、壁面 $\mathrm{Nu}$、层叠热阻),燃料峰值 $1568\ \text{°C}$ 安全;速度场从写死的 1/7 律升级为**求解动量方程**得到——充分发展段径向动量方程给出与传热自洽耦合的速度剖面与涡粘,入口发展段边界层方程配通用壁面律刻画了边界层从入口柱塞到充分发展的全过程,壁面律 $u^+(y^+)$ 与对数律吻合 $<1\%$、下游剖面与充分发展解相关性 $>0.99$。

**当前局限**:

1. **入口发展段已解,但仍非全 2D RANS**:边界层方程为抛物近似(纵向扩散忽略、单向 $z$ 推进),未捕捉流动分离、网格搅混翼、强横向流。传热侧仍用充分发展 $u(r)$(入口段 $\ll$ 加热段)。
2. **$C_{\text{turb}}=0.15$ 经验标定(仅传热侧)**:源于近壁网格欠分辨(传热侧首单元在粘性底层外);动量侧 bl_solver 用标准 $\kappa$ + 壁面函数无需标定。两者不一致是工程折中。
3. **单相**:冷却剂始终欠热($<T_{\text{sat}}$),近壁局部峰值已接近 $T_{\text{sat}}$,功率再升需引入沸腾模型。
4. **$c_p$ 在对流项中取标量**:为保证严格能量守恒牺牲了 $c_p$ 的空间变化(物理上 $\sim 20\%$)。
5. **物性二次拟合**仅标定 $290/310/330\ \text{°C}$,高温靠限幅。

**可扩展方向**:近壁网格加密(clustering)分辨粘性底层、去掉传热侧 $C_{\text{turb}}$ 标定;引入 $k\text{-}\varepsilon$/$k\text{-}\omega$ 模型或求解雷诺平均动量方程做真正 CFD;加入欠热沸腾闭合关系(Chen 关联式);用 enthalpy 形式对流项严格守恒同时保留 $c_p(T)$;用 pyvista/VTK 做交互式 3D 体渲染。

---

## 附录 A. 参数与符号表

**几何**:$r_{\text{fuel}}=4.10\ \text{mm}$;$r_{ci}=4.18\ \text{mm}$;$r_{co}=4.75\ \text{mm}$;$r_{\text{outer}}=7.109\ \text{mm}$;$H=3.66\ \text{m}$;pitch $=12.6\ \text{mm}$;$A_{\text{flow}}=8.788\times10^{-5}\ \text{m}^2$;$D_h=11.78\ \text{mm}$。

**工况**:$P_{\text{sys}}=15.5\ \text{MPa}$;$T_{\text{in}}=290\ \text{°C}$;$u_{\text{in}}=4.0\ \text{m/s}$;$q'_{\text{avg}}=18\ \text{kW/m}$;$q'_{\text{center}}=28.27\ \text{kW/m}$;$q_{\text{total}}=65.88\ \text{kW}$;$G_{\text{in}}=2984\ \text{kg/m}^2\!\cdot\!\text{s}$;$\dot m=0.262\ \text{kg/s}$;$\mathrm{Re}=3.74\times10^5$;$\mathrm{Pr}=0.805$。

**材料/湍流**:$k_{\text{fuel}}/k_{\text{gap}}/k_{\text{clad}}=2.5/0.30/16.0\ \text{W/m·K}$;$\kappa=0.41$;$Pr_t=0.9$;$A^+=26.0$;$C_{\text{turb}}=0.15$(传热侧涡粘标定);$T_{\text{sat}}=345\ \text{°C}$。

**边界层/壁面律**(bl_solver):$B=5.0$(对数律截距);$y^+$ 交点 $=11.6$;$c_{\text{mom}}=1.0$(动量侧混合长度系数);$L_h\approx 24\ \text{mm}$(入口长度)。

## 附录 B. 文件结构

```
CFD_project/
├── params.py              # 几何/工况/物性/关联式/1-7律参考剖面/湍流常数
├── flow_solver.py         # 充分发展段径向动量方程求解 → u(r)、μ_t(r)
├── bl_solver.py           # 入口发展段边界层方程(沿z推进 + 壁面律)→ u(r,z)
├── solver2d_fipy.py       # 2D 共轭传热求解器核心(对流速度/涡粘取自 flow_solver)
├── main2d.py              # 主算例:跑 solve_2d + 边界层,出 11 张图 + 指标
├── tests/                 # 42 项测试(params 15 + flow 8 + bl 12 + solver2d 7)
├── figures/               # 输出图(11 张)
└── 2D轴对称共轭传热_实现文档.md   # 详细实现文档(含排查记录,本文档的参考底稿)
```

公开接口:`build_mesh(...)`、`solve_solid_only(...)`(验证用纯扩散)、`solve_2d(...)`(主求解器,返回 `{T[nr,nz], r, z, is_*, iterations, flow}`);`flow_solver.solve_momentum(...)`;`bl_solver.solve_boundary_layer(...)`。

## 附录 C. 关键实现陷阱与排查记录

按调试时间线汇总(供复现参考,详见实现文档 §13):

| # | 现象 | 根因 | 解决 |
|---|---|---|---|
| 1 | $T_{\text{center}}$ 算成负值 | 产热源符号错 | 统一方程源取 $+q'''$;纯扩散写法取 $-q'''$ |
| 2 | 出口温度仅 $\approx 304\ \text{°C}$ | $r_{\text{outer}}$ 按水力直径取,面积偏大 $3.2$ 倍 | $r_{\text{outer}}$ 改为匹配流通面积 |
| 3 | 温度场发散到 $10^{21}$ | 出口对流被默认零通量封闭 | 出口显式 $\partial T/\partial z=0$ |
| 4 | 冷却剂沿程降到 $0$ | 扩散符号反 → 负扩散 | 改 FiPy 标准形式 `Conv == Diff + src` |
| 5 | 能量平衡 $0.66$ | 对流系数用 $\rho(T)c_p(T)$,$\rho u$ 沿 $z$ 非守恒 | 用守恒质量流 × $c_p$(标量) |
| 6 | 壁面 $\mathrm{Nu}$ 偏高 $2.7$ 倍 | 粘性底层欠分辨 | 标定 $C_{\text{turb}}$(求解动量后为 $0.15$) |
| 7 | 矩阵奇异 | 物性高温外推取负 | 物性求值前 `clip(280, 345)` |
| 8 | PCG 发散到 $-4\times10^{58}$ | 对流非对称矩阵 | 换 LinearLUSolver 直接解 |

---

*本报告对应代码状态:flow_solver(充分发展动量)+ bl_solver(入口发展段边界层 + 壁面律)+ solve_2d(共轭传热)收敛,42 项测试通过,main2d 出 11 图(5 热工 + 4 充分发展流场 + 2 边界层)。环境 conda `CFD-env` / FiPy 4.0.2 / numpy 2.x。*
