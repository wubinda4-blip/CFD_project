"""2D 轴对称 (r-z) 共轭传热求解器(FiPy)。

稳态求解燃料棒(芯块/气隙/包壳)+ 冷却剂环形通道的共轭温度场:
    固体: ∇·(k_s ∇T) + q''' = 0
    流体: ρcp·u(r)·∂T/∂z = ∇·(k_eff ∇T)
FiPy 约定: DiffusionTerm(coeff)=∇·(k∇T)。
  - 完整 solve_2d 用统一对流-扩散形式 ∇·(ρcp·u⃗ T) == ∇·(k∇T) + q''',
    源在右端取 +q'''(固体 u⃗=0 即 ∇·(k∇T)=−q''')。
  - 工具基础 solve_solid_only 用纯扩散形式 ∇·(k∇T) == −q'''(源在右端为 −q''')。
"""
import numpy as np
import fipy
import params
import flow_solver


def _radial_cells(nr_fuel, nr_gap, nr_clad, nr_cool):
    """分层 cell 中心半径 [m]。nr_cool<=0 时不含冷却剂层。"""
    rf = (np.arange(nr_fuel) + 0.5) * params.r_fuel / nr_fuel
    rg = params.r_fuel + (np.arange(nr_gap) + 0.5) * (params.r_ci - params.r_fuel) / nr_gap
    rc = params.r_ci + (np.arange(nr_clad) + 0.5) * (params.r_co - params.r_ci) / nr_clad
    parts = [rf, rg, rc]
    if nr_cool and nr_cool > 0:
        rcl = params.r_co + (np.arange(nr_cool) + 0.5) * (params.r_outer - params.r_co) / nr_cool
        parts.append(rcl)
    return np.concatenate(parts)


def _dr_from_centers(r_centers, r_max):
    """由 cell 中心推 dr(cell 宽度):首界面=0,末界面=r_max,中间取中点。"""
    r_faces = np.concatenate([[0.0], 0.5 * (r_centers[:-1] + r_centers[1:]), [r_max]])
    return np.diff(r_faces)


def build_mesh(nr_fuel, nr_gap, nr_clad, nr_cool, nz):
    """构建 r-z 轴对称网格 + 域标记。返回 dict。"""
    r_centers = _radial_cells(nr_fuel, nr_gap, nr_clad, nr_cool)
    nr = r_centers.size
    dr = _dr_from_centers(r_centers, params.r_outer)
    dz = params.H / nz
    z_centers = (np.arange(nz) + 0.5) * dz
    grid = fipy.CylindricalGrid2D(dr=dr, dz=np.full(nz, dz), nr=nr, nz=nz)
    is_fuel = r_centers < params.r_fuel
    is_gap = (r_centers >= params.r_fuel) & (r_centers < params.r_ci)
    is_clad = (r_centers >= params.r_ci) & (r_centers < params.r_co)
    is_cool = r_centers >= params.r_co
    return {
        "grid": grid, "r": r_centers, "z": z_centers, "nr": nr, "nz": nz,
        "is_fuel": is_fuel, "is_gap": is_gap, "is_clad": is_clad, "is_cool": is_cool,
    }


def solve_solid_only(q_lin, T_cool, h_cool, nr_fuel, nr_gap, nr_clad, nz):
    """固体多域纯扩散(均匀体源、r_co 对流外边界、轴向绝热)。

    用于验证 2D 在无对流/无流体时退化到 1D 径向解。
    返回 (T_mat[nr,nz], r_centers, z_centers)。
    """
    r_centers = _radial_cells(nr_fuel, nr_gap, nr_clad, 0)
    nr = r_centers.size
    dr = _dr_from_centers(r_centers, params.r_co)
    dz = params.H / nz
    z_centers = (np.arange(nz) + 0.5) * dz
    grid = fipy.CylindricalGrid2D(dr=dr, dz=np.full(nz, dz), nr=nr, nz=nz)

    r_cc = np.asarray(grid.cellCenters[0])           # cell r 坐标(nr*nz)
    is_fuel = r_cc < params.r_fuel
    is_gap = (r_cc >= params.r_fuel) & (r_cc < params.r_ci)
    is_clad = r_cc >= params.r_ci

    # 导热系数:cell 分层 → face 调和平均(正确处理 k 跳变)
    k_val = np.empty(nr * nz)
    k_val[is_fuel] = params.k_fuel
    k_val[is_gap] = params.k_gap
    k_val[is_clad] = params.k_clad
    k_face = fipy.CellVariable(mesh=grid, value=k_val).harmonicFaceValue

    # 源:芯块 rhs = -q'''(产热)
    qppp = q_lin / (np.pi * params.r_fuel ** 2)
    src = np.where(is_fuel, -qppp, 0.0)

    # 外边界 r_co:Dirichlet 表面温度(能量守恒精确值 T_s = T_cool + q''/h)。
    # 完整 solve_2d 用固-流共轭界面(FiPy 自动),无需 Robin;此退化验证用 Dirichlet。
    T_surf = T_cool + q_lin / (2.0 * np.pi * params.r_co * h_cool)
    T = fipy.CellVariable(mesh=grid, name="T", value=T_cool)
    T.constrain(T_surf, where=grid.facesRight)
    eq = fipy.DiffusionTerm(coeff=k_face) == fipy.CellVariable(mesh=grid, value=src)
    eq.solve(T)

    T_mat = np.asarray(T.value, dtype=float).reshape(nz, nr).T   # (nr, nz)
    return T_mat, r_centers, z_centers


def _u_tau(T_bulk=None):
    """壁面摩擦速度 u_τ = u_in·√(f/8) [m/s]。

    f 取 Blasius(光滑管),Re 用入口质量流速与水力直径。
    """
    T_bulk = params.T_in if T_bulk is None else T_bulk
    Re = params.G_in * params.D_h / params.mu(T_bulk)
    f = params.darcy_friction(Re)
    return params.u_in * np.sqrt(f / 8.0)


def _k_eff_fluid(T_arr, r_arr, T_bulk=None, mut_arr=None):
    """冷却剂有效湍流导热 k_eff [W/m·K]。

    k_eff = k_lam + k_turb,k_turb = ρ·cp·ε_M/Pr_t。
    若给定数值涡粘 mut_arr(由 flow_solver 解出),直接用 k_turb=μ_t·cp/Pr_t
    (动量与传热共享同一 μ_t,物理自洽);否则回退到解析 van Driest 混合长度:
        ε_M = l_m²·|dU/dr|,l_m = κ·y·(1 − e^{−y⁺/A⁺}),y⁺ = y·u_τ/ν,
        y = 到最近壁面距离 min(r−r_co, r_outer−r)。
    """
    T_arr = np.asarray(T_arr, dtype=float)
    r_arr = np.asarray(r_arr, dtype=float)
    T_phys = np.clip(T_arr, 280.0, 345.0)
    cp = params.cp(T_phys)
    if mut_arr is not None:
        # 数值涡粘路径:k_turb = μ_t·cp/Pr_t
        k_turb = np.asarray(mut_arr, dtype=float) * cp / params.Pr_t
        return params.k_water(T_phys) + k_turb

    rho = params.rho(T_phys)
    mu = params.mu(T_phys)
    nu = mu / rho
    u_tau = _u_tau(T_bulk)

    y = np.minimum(r_arr - params.r_co, params.r_outer - r_arr)
    y = np.clip(y, 0.0, None)
    y_plus = y * u_tau / nu
    l_m = params.kappa_turb * y * (1.0 - np.exp(-y_plus / params.A_plus))

    # 速度梯度 |dU/dr|(解析差分 u_coolant)
    dr = 1e-7
    dUdr = np.abs((params.u_coolant(r_arr + dr) - params.u_coolant(r_arr - dr)) / (2 * dr))

    eps_m = l_m ** 2 * dUdr
    k_turb = params.C_turb * rho * cp * eps_m / params.Pr_t   # C_turb 标定壁面 Nu
    return params.k_water(T_phys) + k_turb


def solve_2d(nr_fuel=40, nr_gap=8, nr_clad=12, nr_cool=20, nz=120,
             use_k_eff=True, relax=0.7, tol=0.2, max_iter=25, flow=None):
    """2D 轴对称共轭传热(固体导热 + 冷却剂对流扩散)稳态求解。

    统一方程(FiPy 标准对流-扩散形式):
        ∇·(ρcp·u⃗ T) = ∇·(k∇T) + q'''      (固体 u⃗=0 → 纯扩散 ∇·(k∇T)=−q''')
    固/流界面由 FiPy 面调和平均自动共轭(温度/热流连续)。
    边界:入口 z=0 流体 Dirichlet=T_in;出口 z=H 流体零梯度(充分发展出流,
    必须显式 faceGrad.constrain 否则对流无法带热出域 → 发散);中心轴/外壁/
    固体端面默认 Neumann 0(对称/绝热)。Picard 外迭代处理温度相关物性。

    冷却剂速度 u(r) 与湍流涡粘 μ_t(r) 由 flow_solver 求解充分发展湍流动量方程
    得到(动量与传热共享同一 μ_t,物理自洽)。flow=None 时内部自动求解;也可
    传入已解的 flow dict(flow_solver.solve_momentum 的返回值)复用。
    use_k_eff=False 时退化为层流 k_water 且关闭涡粘(动量也无湍流)。
    返回 dict:T[nr,nz], r, z, 域 mask, 迭代次数, flow 子项。
    """
    m = build_mesh(nr_fuel, nr_gap, nr_clad, nr_cool, nz)
    grid = m["grid"]
    r_c, z_c, nr, nz_ = m["r"], m["z"], m["nr"], m["nz"]
    r_cc = np.asarray(grid.cellCenters[0])
    z_cc = np.asarray(grid.cellCenters[1])

    is_fuel = r_cc < params.r_fuel
    is_gap = (r_cc >= params.r_fuel) & (r_cc < params.r_ci)
    is_clad = (r_cc >= params.r_ci) & (r_cc < params.r_co)
    is_cool = r_cc >= params.r_co

    # 流场:求解充分发展湍流动量方程得 u(r)、μ_t(r)
    if flow is None:
        flow = flow_solver.solve_momentum(use_van_driest=use_k_eff)
    u_of_r = flow_solver.make_u_interp(flow)
    mut_of_r = flow_solver.make_mut_interp(flow)

    T = fipy.CellVariable(mesh=grid, name="T", value=params.T_in)
    face_r = grid.faceCenters[0]
    bottom_fluid = grid.facesBottom & (face_r > params.r_co)
    top_fluid = grid.facesTop & (face_r > params.r_co)
    T.constrain(params.T_in, where=bottom_fluid)          # 入口 Dirichlet
    T.faceGrad.constrain([[0.0], [0.0]], where=top_fluid)  # 出口零梯度(充分发展)

    # 源:芯块 q'''(z)(余弦)。方程右端 +q'''(固体域 ∇·(k∇T)=−q''')
    qppp_z = params.q_linear(z_cc) / (np.pi * params.r_fuel ** 2)
    src_cv = fipy.CellVariable(mesh=grid, value=np.where(is_fuel, qppp_z, 0.0))

    # 冷却剂轴向速度 face(流体域):用求解出的数值剖面 u(r)
    face_r_arr = np.asarray(face_r)
    u_face = np.where(face_r_arr > params.r_co, u_of_r(face_r_arr), 0.0)
    # 冷却剂 cell 涡粘(数值 μ_t,供 k_eff)
    mut_cool = mut_of_r(r_cc[is_cool]) if use_k_eff else None

    rho_in = params.rho(params.T_in)
    it = 0
    for it in range(max_iter):
        T_arr = np.asarray(T.value, dtype=float)
        T_phys = np.clip(T_arr, 280.0, 345.0)      # 物性拟合范围限幅,防外推致矩阵奇异
        # 对流 coeff = ṁ''·cp = (ρ_in·u)·cp(T̄);用守恒质量流 ρ_in·u(r)(沿 z 无散度
        # → 精确能量守恒),cp 取冷却剂平均温标量(z-不变,亦保守)。
        T_cool_mean = float(np.clip(T_arr[is_cool].mean(), 280.0, 345.0))
        rho_cp_cell = np.where(is_cool, rho_in * params.cp(T_cool_mean), 0.0)
        rho_cp_face = np.asarray(
            fipy.CellVariable(mesh=grid, value=rho_cp_cell).faceValue)
        v_z = rho_cp_face * u_face
        conv = fipy.FaceVariable(mesh=grid, value=np.array([np.zeros_like(v_z), v_z]))
        # 导热系数场:固体 k_s + 流体 k_eff(数值涡粘)或层流 k_water
        k_cell = np.empty_like(T_arr)
        k_cell[is_fuel] = params.k_fuel
        k_cell[is_gap] = params.k_gap
        k_cell[is_clad] = params.k_clad
        if use_k_eff:
            k_cell[is_cool] = _k_eff_fluid(T_phys[is_cool], r_cc[is_cool],
                                           mut_arr=mut_cool)
        else:
            k_cell[is_cool] = params.k_water(T_phys[is_cool])
        k_face = fipy.CellVariable(mesh=grid, value=k_cell).harmonicFaceValue

        eq = (fipy.PowerLawConvectionTerm(coeff=conv)
              == fipy.DiffusionTerm(coeff=k_face) + src_cv)
        T_old = T_arr.copy()
        eq.solve(T, solver=fipy.LinearLUSolver())
        T_new = np.asarray(T.value, dtype=float)
        T_relaxed = relax * T_new + (1.0 - relax) * T_old
        T.setValue(T_relaxed)
        if np.max(np.abs(T_relaxed - T_old)) < tol:
            break

    T_mat = np.asarray(T.value, dtype=float).reshape(nz_, nr).T   # (nr, nz)
    flow_out = dict(flow)
    flow_out["u_of_r"] = u_of_r
    flow_out["mut_of_r"] = mut_of_r
    return {
        "T": T_mat, "r": r_c, "z": z_c, "nr": nr, "nz": nz_,
        "is_fuel": m["is_fuel"], "is_gap": m["is_gap"],
        "is_clad": m["is_clad"], "is_cool": m["is_cool"],
        "iterations": it + 1, "flow": flow_out,
    }

