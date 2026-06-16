"""湍流入口发展段边界层方程求解器(环形冷却剂通道)。

在 flow_solver.py(充分发展、沿 z 不变)的基础上更进一步:用**边界层理论**
求解入口发展段——冷却剂从入口近似平直(柱塞)剖面进入,在两壁面附近长出
速度边界层,经过入口长度 L_h 后才"充分发展"。这给出**真正随 z 变化的
u(r,z)**,使 2D/3D 流场可视化具有实质的轴向发展。

控制方程(轴对称、稳态、抛物型边界层近似,沿 z 推进):

    连续:  ∂u/∂z + (1/r)∂(r v)/∂r = 0                       (ρ≈const)
    动量:  ρ u ∂u/∂z + ρ v ∂u/∂r
             = -dp/dz + (1/r) ∂/∂r( r·μ_eff·∂u/∂r ),  μ_eff = μ + μ_t

边界:两壁无滑移 u(r_co,z)=u(r_outer,z)=0,壁面不可穿透 v=0;
入口 z=0 柱塞流 u=u_in。dp/dz(z) 为各截面待定常数,由该截面质量守恒
(面积加权平均速度 = u_in)定;因方程对 (u, dp/dz) 线性,用两次线性解
分解 u = u_p + dp/dz·u_h,再由质量守恒解出 dp/dz。

湍流闭合(**边界层壁面律 / law of the wall — 即方向 B**):
van Driest 混合长度 μ_t = C_turb·ρ·l_m²·|∂u/∂r|,
l_m = κ·y·(1−e^{−y⁺/A⁺}),y 为到最近壁面距离,
**y⁺ = y·u_τ/ν 中的 u_τ 由各壁面当前剪应力自洽求出**
(τ_w=μ_eff·∂u/∂r|_wall,u_τ=√(τ_w/ρ)),取代 flow_solver 里固定的
Blasius u_τ —— 这使近壁 y⁺、对数律刻画随发展过程自洽更新。

数值:径向用有限体积(柱坐标),z 方向隐式推进(抛物、无条件稳定),
z 网格在入口加密。每截面 Picard 内迭代收敛 μ_t、v、dp/dz。
"""
import numpy as np
from scipy.linalg import solve_banded

import params


# ---------------------------------------------------------------------------
# 壁面律(boundary-layer theory)
# ---------------------------------------------------------------------------
WALL_B = 5.0          # 对数律截距(光滑壁)
_Y_PLUS_CROSS = 11.63  # 粘性底层 / 对数律交点 y⁺


def u_plus_loglaw(y_plus, B=WALL_B):
    """通用壁面律 u⁺(y⁺):粘性底层 u⁺=y⁺,对数律 u⁺=(1/κ)ln y⁺+B。

    在 y⁺≈11.6 处两式交点过渡(分段近似,用于与求解剖面对照)。
    """
    y_plus = np.asarray(y_plus, dtype=float)
    sub = y_plus
    log = np.log(np.clip(y_plus, 1e-12, None)) / params.kappa_turb + B
    return np.where(y_plus < _Y_PLUS_CROSS, sub, log)


def _wall_ustar(u1, y1, nu, kappa=None, B=WALL_B, n_iter=30):
    """壁面函数:由首单元速度 u1、距壁距离 y1 反解摩擦速度 u_τ(law of wall)。

    对数律 u1/u_τ = (1/κ)·ln(y1·u_τ/ν) + B,Newton 迭代;
    若所得 y1⁺ < 交点,落入粘性底层,用层流 τ_w=μ·u1/y1 → u_τ=√(ν·u1/y1)。
    """
    kappa = params.kappa_turb if kappa is None else kappa
    u1 = abs(u1)
    if u1 <= 0.0:
        return 0.0
    # 层流试探
    ustar_lam = np.sqrt(nu * u1 / y1)
    if ustar_lam * y1 / nu < _Y_PLUS_CROSS:
        return ustar_lam
    # Newton 解对数律:f(u*) = u*[(1/κ)ln(y1 u*/ν)+B] - u1 = 0
    ustar = ustar_lam
    for _ in range(n_iter):
        yp = y1 * ustar / nu
        if yp < 1e-6:
            break
        f = ustar * (np.log(yp) / kappa + B) - u1
        df = np.log(yp) / kappa + B + 1.0 / kappa
        step = f / df
        ustar -= step
        if ustar <= 0.0:
            ustar = 0.5 * (ustar + step)  # 退避
        if abs(step) < 1e-10:
            break
    return max(ustar, 0.0)


def _mixing_length_mut(u, r_c, rho, mu, u_tau_inner, u_tau_outer, c_mom):
    """van Driest 混合长度涡粘 μ_t(r),y⁺ 用各壁面自洽 u_τ。

    c_mom 为动量混合长度系数:标准 van Driest(c_mom=1)自标定到对数律,
    复现正确摩擦与 u⁺(y⁺)。注意这与传热侧的 params.C_turb(为粘性底层
    欠分辨而压制的近壁标定)是不同物理,故 BL 动量求解单独取 c_mom。
    """
    nu = mu / rho
    y_in = np.clip(r_c - params.r_co, 0.0, None)
    y_out = np.clip(params.r_outer - r_c, 0.0, None)
    use_inner = y_in <= y_out
    y = np.where(use_inner, y_in, y_out)
    u_tau = np.where(use_inner, u_tau_inner, u_tau_outer)
    y_plus = y * u_tau / nu
    l_m = params.kappa_turb * y * (1.0 - np.exp(-y_plus / params.A_plus))
    dUdr = np.gradient(u, r_c)
    return c_mom * rho * l_m ** 2 * np.abs(dUdr)


# ---------------------------------------------------------------------------
# 径向有限体积算子(柱坐标环形网格)
# ---------------------------------------------------------------------------
def _radial_geometry(nr):
    """返回 cell 中心 r_c、face 半径 R_face(nr+1)、dr。"""
    dr = (params.r_outer - params.r_co) / nr
    R_face = params.r_co + dr * np.arange(nr + 1)
    r_c = 0.5 * (R_face[:-1] + R_face[1:])
    return r_c, R_face, dr


def _build_system(u_old, mu_eff, v, rho, dz, r_c, R_face, dr,
                  mu_wall_in, mu_wall_out):
    """组装隐式三对角系统 A,以及两个右端项(分解 dp/dz 用)。

    方程(单元 i,移项到 LHS):
        (ρu_old/dz)·u + [-径向扩散] + [径向对流(迎风)] = (ρu_old/dz)·u_old - dp/dz
    返回 (ab, rhs_p, rhs_h):A·u_p=rhs_p(无压),A·u_h=rhs_h(单位压源 -1)。

    壁面采用 **壁面函数通量边界**:壁面面有效黏度 μ_wall 由 law-of-the-wall
    的 u_τ 给出(mu_wall = τ_w·(dr/2)/u1 = ρu_τ²·(dr/2)/u1),使离散壁面剪应力
    = ρu_τ²,而非用首单元 μ_eff·梯度(在 y⁺≈30 网格上后者失真)。
    """
    nr = len(r_c)
    diag = np.zeros(nr)
    lower = np.zeros(nr)   # 系数 of u_{i-1}
    upper = np.zeros(nr)   # 系数 of u_{i+1}

    # 面有效黏度(算术平均;两壁面用壁面函数等效黏度)
    mu_face = np.empty(nr + 1)
    mu_face[1:-1] = 0.5 * (mu_eff[:-1] + mu_eff[1:])
    mu_face[0] = mu_wall_in
    mu_face[-1] = mu_wall_out

    # 扩散导率:west/east 面 conductance(已含 1/(r_i dr))
    # 内部面间距 dr,壁面到首单元中心间距 dr/2
    for i in range(nr):
        # west 面 R_face[i]
        d_w = dr if i > 0 else 0.5 * dr
        W = R_face[i] * mu_face[i] / (r_c[i] * dr * d_w)
        # east 面 R_face[i+1]
        d_e = dr if i < nr - 1 else 0.5 * dr
        E = R_face[i + 1] * mu_face[i + 1] / (r_c[i] * dr * d_e)

        # -扩散:diag += W+E,lower += -W,upper += -E
        diag[i] += W + E
        if i > 0:
            lower[i] += -W
        if i < nr - 1:
            upper[i] += -E
        # 壁面 u=0,Dirichlet → 邻点为 0,不进右端(贡献为 0)

    # 径向对流 ρv ∂u/∂r,迎风隐式
    for i in range(nr):
        c = rho * v[i] / dr
        if c >= 0.0:               # v>0(向外),迎风取 u_i-u_{i-1}
            diag[i] += c
            if i > 0:
                lower[i] += -c
        else:                      # v<0(向内),迎风取 u_{i+1}-u_i
            diag[i] += -c
            if i < nr - 1:
                upper[i] += c

    # 轴向推进(瞬态项,系数 ρu_old/dz)
    a = rho * u_old / dz
    diag += a

    # banded 存储(l=u=1)
    ab = np.zeros((3, nr))
    ab[0, 1:] = upper[:-1]
    ab[1, :] = diag
    ab[2, :-1] = lower[1:]

    rhs_p = a * u_old           # 无压力源
    rhs_h = -np.ones(nr)        # 单位压力源(-dp/dz 的系数)
    return ab, rhs_p, rhs_h


def _radial_velocity(u_new, u_old, dz, r_c, R_face):
    """由连续方程得径向速度 v(单元中心)。

    (1/r)d(r v)/dr = -du/dz ≈ -(u_new-u_old)/dz。
    从内壁 v=0 累积:r·v|_face(k) = -Σ_{j<k}(u_new_j-u_old_j)/dz · r_j·dr。
    """
    nr = len(r_c)
    dudz = (u_new - u_old) / dz
    dr = r_c[1] - r_c[0]
    rv_face = np.zeros(nr + 1)
    for k in range(1, nr + 1):
        rv_face[k] = rv_face[k - 1] - dudz[k - 1] * r_c[k - 1] * dr
    v_face = np.zeros(nr + 1)
    v_face[1:] = rv_face[1:] / R_face[1:]
    v_cell = 0.5 * (v_face[:-1] + v_face[1:])
    return v_cell


# ---------------------------------------------------------------------------
# 主求解:沿 z 推进
# ---------------------------------------------------------------------------
def solve_boundary_layer(T_bulk=None, nr=60, nz=400, use_van_driest=True,
                         c_mom=1.0, z_stretch=2.0, max_inner=40, tol=1e-6):
    """沿 z 推进求解入口发展段边界层方程,返回发展中的 u(r,z) 场。

    参数:
        nr, nz     径向 / 轴向网格数
        z_stretch  z 网格入口加密指数(z = H·s^stretch,>1 时入口更密)
        max_inner  每截面 Picard 内迭代上限

    返回 dict:
        z            (nz,) 轴向站点 [m]
        r            (nr,) 径向 cell 中心 [m]
        U            (nz, nr) 轴向速度 u(z,r) [m/s]
        V            (nz, nr) 径向速度 v(z,r) [m/s]
        dpdz         (nz,) 各站点压力梯度 [Pa/m]
        tau_w_inner/outer  (nz,) 壁面剪应力 [Pa]
        u_tau_inner/outer  (nz,) 摩擦速度 [m/s]
        u_max        (nz,) 各站点峰值速度 [m/s]
        u_center     (nz,) 环心(中线)速度 [m/s]
        entry_length 入口长度(剖面 L2 收敛到充分发展解 1% 内)[m]
        L_h_ref      参考入口长度 ~ 10·D_h [m]
        c_mom        动量混合长度系数
        rho, mu      所用物性(标量,T_bulk 处)
    """
    T_bulk = params.T_in if T_bulk is None else T_bulk
    rho = params.rho(T_bulk)
    mu = params.mu(T_bulk)

    r_c, R_face, dr = _radial_geometry(nr)
    A_ring = np.pi * (params.r_outer ** 2 - params.r_co ** 2)
    target_int = params.u_in * A_ring          # ∫u·2πr dr 目标值
    weight = 2.0 * np.pi * r_c * dr            # 面积权重

    # z 网格(入口加密)
    s = np.linspace(0.0, 1.0, nz)
    z = params.H * s ** z_stretch

    # 初始 u_τ(Blasius 估,作 Picard 起点)
    Re = params.G_in * params.D_h / mu
    f = params.darcy_friction(Re)
    u_tau0 = params.u_in * np.sqrt(f / 8.0)

    # 储存
    U = np.zeros((nz, nr))
    V = np.zeros((nz, nr))
    dpdz_arr = np.zeros(nz)
    tau_in = np.zeros(nz)
    tau_out = np.zeros(nz)
    utau_in = np.zeros(nz)
    utau_out = np.zeros(nz)

    # 入口:柱塞流(壁面无滑移由扩散在第一步建立)
    u_old = np.full(nr, params.u_in)
    U[0] = u_old
    dpdz_arr[0] = 0.0
    utau_in[0] = u_tau0
    utau_out[0] = u_tau0

    v_prev = np.zeros(nr)
    for k in range(1, nz):
        dz = z[k] - z[k - 1]
        u_new = u_old.copy()
        v = v_prev.copy()
        uti, uto = utau_in[k - 1], utau_out[k - 1]
        nu = mu / rho
        y1 = 0.5 * dr
        for _ in range(max_inner):
            if use_van_driest:
                mut = _mixing_length_mut(u_new, r_c, rho, mu, uti, uto, c_mom)
            else:
                mut = np.zeros(nr)
            mu_eff = mu + mut

            if use_van_driest:
                # 湍流壁面函数:由首/末单元速度反解 u_τ,得壁面等效黏度
                uti = _wall_ustar(u_new[0], y1, nu)
                uto = _wall_ustar(u_new[-1], y1, nu)
                tw_in = rho * uti ** 2
                tw_out = rho * uto ** 2
                mu_wall_in = (tw_in * y1 / u_new[0]) if u_new[0] > 1e-9 else mu
                mu_wall_out = (tw_out * y1 / u_new[-1]) if u_new[-1] > 1e-9 else mu
            else:
                # 层流:壁面用分子黏度,无滑移 Dirichlet
                mu_wall_in = mu_wall_out = mu
                tw_in = mu * u_new[0] / y1
                tw_out = mu * u_new[-1] / y1
                uti = np.sqrt(tw_in / rho)
                uto = np.sqrt(tw_out / rho)

            ab, rhs_p, rhs_h = _build_system(u_old, mu_eff, v, rho, dz,
                                             r_c, R_face, dr,
                                             mu_wall_in, mu_wall_out)
            u_p = solve_banded((1, 1), ab, rhs_p)
            u_h = solve_banded((1, 1), ab, rhs_h)
            # 质量守恒定 dp/dz: Σ(u_p+dpdz·u_h)·w = target
            dpdz = (target_int - np.dot(u_p, weight)) / np.dot(u_h, weight)
            u_sol = u_p + dpdz * u_h

            # 径向速度 v(连续方程)
            v = _radial_velocity(u_sol, u_old, dz, r_c, R_face)

            if np.max(np.abs(u_sol - u_new)) < tol * params.u_in:
                u_new = u_sol
                break
            u_new = u_sol

        U[k] = u_new
        V[k] = v
        dpdz_arr[k] = dpdz
        tau_in[k] = tw_in
        tau_out[k] = tw_out
        utau_in[k] = uti
        utau_out[k] = uto
        u_old = u_new
        v_prev = v

    # 入口长度:剖面收敛到充分发展(下游)剖面 ——
    # ‖u(z)-u_fd‖₂ / ‖u_fd‖₂ < 1%
    u_max = U.max(axis=1)
    u_center = np.array([np.interp(0.5 * (params.r_co + params.r_outer), r_c, U[k])
                         for k in range(nz)])
    u_fd = U[-1]
    norm_fd = np.linalg.norm(u_fd)
    dev = np.array([np.linalg.norm(U[k] - u_fd) / norm_fd for k in range(nz)])
    reached = np.where(dev < 0.01)[0]
    entry_length = float(z[reached[0]]) if len(reached) else float(params.H)
    L_h_ref = 10.0 * params.D_h

    # 首站点剪应力用第二站近似(z=0 柱塞无定义)
    tau_in[0] = tau_in[1]
    tau_out[0] = tau_out[1]

    return {
        "z": z, "r": r_c, "U": U, "V": V, "dpdz": dpdz_arr,
        "tau_w_inner": tau_in, "tau_w_outer": tau_out,
        "u_tau_inner": utau_in, "u_tau_outer": utau_out,
        "u_max": u_max, "u_center": u_center,
        "entry_length": entry_length, "L_h_ref": L_h_ref,
        "c_mom": c_mom, "rho": rho, "mu": mu,
    }


def fully_developed_profile(sol):
    """取下游(最后站点)剖面,作为充分发展解返回 {r, u}。"""
    return {"r": sol["r"], "u": sol["U"][-1]}


def make_u_interp_rz(sol):
    """构造 callable u(r, z):流体域 (z,r) 双线性插值,壁外/固体域为 0。"""
    from scipy.interpolate import RegularGridInterpolator

    z_nodes = sol["z"]
    r_nodes = np.concatenate([[params.r_co], sol["r"], [params.r_outer]])
    U_pad = np.concatenate(
        [np.zeros((len(z_nodes), 1)), sol["U"], np.zeros((len(z_nodes), 1))],
        axis=1)
    interp = RegularGridInterpolator(
        (z_nodes, r_nodes), U_pad, bounds_error=False, fill_value=None)

    def u_of_rz(r, z):
        r = np.asarray(r, dtype=float)
        z = np.asarray(z, dtype=float)
        rb = np.clip(r, params.r_co, params.r_outer)
        zb = np.clip(z, z_nodes[0], z_nodes[-1])
        u = interp((zb, rb))
        return np.where((r >= params.r_co) & (r <= params.r_outer), u, 0.0)

    return u_of_rz
