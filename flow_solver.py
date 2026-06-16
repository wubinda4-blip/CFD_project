"""充分发展湍流流场求解器(环形冷却剂通道)。

把冷却剂轴向速度从"写死的 1/7 幂律解析式"升级为**求解充分发展湍流
径向动量方程**:

    (1/r) d/dr( r·μ_eff·du_z/dr ) = dp/dz,   μ_eff = μ + μ_t

边界:两壁无滑移 u_z(r_co)=u_z(r_outer)=0。
湍流闭合:van Driest 混合长度涡粘 μ_t = C_turb·ρ·l_m²·|du_z/dr|
(复用 params 的 kappa_turb / A_plus / C_turb,与传热的 k_eff 同源,物理自洽)。
dp/dz 为待定常数,由质量守恒定:面积加权平均速度 = u_in。因给定 μ_t 时
方程对 (u, dp/dz) 线性,先用试探 dp/dz 求解,再线性缩放使 ū=u_in。
μ_t 依赖 du/dr → Picard 外迭代。

求解域沿 z 不变(充分发展假设),故为 1D-in-r 问题,用 CylindricalGrid1D
(origin 偏移到 r_co)的轴对称环形网格。
"""
import numpy as np
import fipy
import params


def _van_driest_mut(u_vals, r_c, T_bulk, rho, mu):
    """van Driest 混合长度涡粘 μ_t(r) [Pa·s]。

    l_m = κ·y·(1 − e^{−y⁺/A⁺}),y=到最近壁面距离,y⁺=y·u_τ/ν;
    μ_t = C_turb·ρ·l_m²·|du/dr|。u_τ 由 Blasius 摩擦因子估。
    """
    nu = mu / rho
    Re = params.G_in * params.D_h / mu
    f = params.darcy_friction(Re)
    u_tau = params.u_in * np.sqrt(f / 8.0)

    y = np.minimum(r_c - params.r_co, params.r_outer - r_c)
    y = np.clip(y, 0.0, None)
    y_plus = y * u_tau / nu
    l_m = params.kappa_turb * y * (1.0 - np.exp(-y_plus / params.A_plus))
    dUdr = np.gradient(u_vals, r_c)
    return params.C_turb * rho * l_m ** 2 * np.abs(dUdr)


def solve_momentum(T_bulk=None, nr_cool=40, use_van_driest=True,
                   relax=0.5, max_iter=60, tol=1e-5):
    """求解环形通道充分发展湍流轴向速度剖面 u_z(r)。

    返回 dict:
        r            cell 中心半径 [m]
        u            轴向速度 [m/s]
        mu_t         湍流涡粘 [Pa·s]
        mu_eff       有效黏度 μ+μ_t [Pa·s]
        dpdz         轴向压力梯度 [Pa/m](<0)
        tau_w_inner  内壁(r_co)剪应力 [Pa]
        tau_w_outer  外壁(r_outer)剪应力 [Pa]
        u_tau        摩擦速度(内壁)[m/s]
        u_max, u_bar 峰值 / 面积加权平均速度 [m/s]
        iterations   Picard 迭代次数
    """
    T_bulk = params.T_in if T_bulk is None else T_bulk
    rho = params.rho(T_bulk)
    mu = params.mu(T_bulk)

    width = params.r_outer - params.r_co
    dr = width / nr_cool
    grid = fipy.CylindricalGrid1D(dr=dr, nr=nr_cool, origin=(params.r_co,))
    r_c = np.asarray(grid.cellCenters[0])

    A_ring = np.pi * (params.r_outer ** 2 - params.r_co ** 2)
    dpdz_trial = -2000.0          # 试探压力梯度(线性问题,后缩放)

    U = fipy.CellVariable(mesh=grid, name="u_z", value=params.u_in)
    U.constrain(0.0, where=grid.facesLeft)    # r_co 壁面无滑移
    U.constrain(0.0, where=grid.facesRight)   # r_outer 壁面无滑移

    it = 0
    for it in range(max_iter):
        u_arr = np.asarray(U.value, dtype=float)
        if use_van_driest:
            mut = _van_driest_mut(u_arr, r_c, T_bulk, rho, mu)
        else:
            mut = np.zeros_like(u_arr)
        mu_eff = mu + mut
        mu_eff_face = fipy.CellVariable(mesh=grid, value=mu_eff).harmonicFaceValue
        eq = fipy.DiffusionTerm(coeff=mu_eff_face) == dpdz_trial
        U_old = u_arr.copy()
        eq.solve(U)
        u_new = np.asarray(U.value, dtype=float)
        u_relaxed = relax * u_new + (1.0 - relax) * U_old
        U.setValue(u_relaxed)
        if np.max(np.abs(u_relaxed - U_old)) < tol:
            break

    # 线性缩放使面积加权平均速度 = u_in
    u_arr = np.asarray(U.value, dtype=float)
    u_bar_trial = np.trapezoid(u_arr * 2.0 * np.pi * r_c, r_c) / A_ring
    scale = params.u_in / u_bar_trial
    u_arr = u_arr * scale
    dpdz = dpdz_trial * scale
    mut = (_van_driest_mut(u_arr, r_c, T_bulk, rho, mu)
           if use_van_driest else np.zeros_like(u_arr))
    mu_eff = mu + mut

    # 壁面剪应力 τ_w = μ_eff·du/dr|_wall(单侧差分到壁面 u=0)
    tau_w_inner = mu_eff[0] * (u_arr[0] - 0.0) / (r_c[0] - params.r_co)
    tau_w_outer = mu_eff[-1] * (0.0 - u_arr[-1]) / (params.r_outer - r_c[-1])
    u_tau = np.sqrt(abs(tau_w_inner) / rho)
    u_bar = np.trapezoid(u_arr * 2.0 * np.pi * r_c, r_c) / A_ring

    return {
        "r": r_c, "u": u_arr, "mu_t": mut, "mu_eff": mu_eff,
        "dpdz": dpdz, "tau_w_inner": tau_w_inner, "tau_w_outer": tau_w_outer,
        "u_tau": u_tau, "u_max": float(u_arr.max()), "u_bar": float(u_bar),
        "iterations": it + 1,
    }


def make_u_interp(sol):
    """由流场解构造 callable u(r):流体域线性插值,固体/壁外为 0。"""
    r_nodes = np.concatenate([[params.r_co], sol["r"], [params.r_outer]])
    u_nodes = np.concatenate([[0.0], sol["u"], [0.0]])

    def u_of_r(r):
        r = np.asarray(r, dtype=float)
        u = np.interp(r, r_nodes, u_nodes)
        return np.where((r >= params.r_co) & (r <= params.r_outer), u, 0.0)

    return u_of_r


def make_mut_interp(sol):
    """由流场解构造 callable μ_t(r):流体域线性插值,壁外为 0。"""
    r_nodes = np.concatenate([[params.r_co], sol["r"], [params.r_outer]])
    mut_nodes = np.concatenate([[0.0], sol["mu_t"], [0.0]])

    def mut_of_r(r):
        r = np.asarray(r, dtype=float)
        mut = np.interp(r, r_nodes, mut_nodes)
        return np.where((r >= params.r_co) & (r <= params.r_outer), mut, 0.0)

    return mut_of_r
