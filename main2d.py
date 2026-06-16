"""主算例(2D):跑 2D 轴对称共轭传热,输出温度场 + 流场图与关键指标。

输出(figures/):
  温度场:
  - temp_2d_contour.png : r-z 温度等值线(标注材料界面/固-流域)
  - radial_profile_2d.png: 峰值 z 处径向温度剖面(标注各层)
  - axial_compare.png    : 轴向燃料中心线/冷却剂混合温度,叠加能量平衡解析对照
  - temp_3d_render.png   : 3D 温度场(轴对称解绕轴旋转)
  - heat_flux.png        : 包壳外壁热流密度沿轴向
  流场(求解充分发展湍流动量方程):
  - velocity_profile.png : 求解 u(r) vs 1/7 律 vs 层流抛物线(含近壁放大)
  - velocity_2d.png      : r-z 速度云图 + 速度矢量,叠加温度等值线(流-热耦合)
  - velocity_3d.png      : 3D 速度场(绕轴旋转,缺角剖切)
  - turbulence_diag.png  : 涡粘 μ_t(r)、壁面剪应力、沿程压降
  入口发展段边界层(求解抛物型边界层方程 + 壁面律):
  - bl_development.png   : 入口段 u(r,z) 发展(放大云图 + 各 z 剖面:柱塞→发展)
  - law_of_wall.png      : 壁面律 u⁺(y⁺) vs 通用律 + u_max/τ_w 沿 z 发展
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")           # 无显示环境
import matplotlib.pyplot as plt

import params
import solver2d_fipy as s2d
import bl_solver as bl

FIG_DIR = "figures"

# 网格分辨率(径向分层 + 轴向)
NR_FUEL, NR_GAP, NR_CLAD, NR_COOL, NZ = 40, 8, 12, 20, 140


def _mix_temp(res, j):
    """第 j 轴向列冷却剂质量加权(守恒质量流)混合温度。

    权重用求解出的数值速度剖面 u(r)(与求解器对流权重一致)。
    """
    T = res["T"]
    cr = np.where(res["is_cool"])[0]
    rc = res["r"][cr]
    dr = np.gradient(rc)
    u_r = res["flow"]["u_of_r"](rc)
    w = params.rho(params.T_in) * u_r * rc * dr
    return float(np.sum(w * T[cr, j]) / np.sum(w))


def _coolant_analytic(z):
    """能量平衡冷却剂混合温度 T(z)=T_in+∫₀^z q'dz'/(ṁ·cp)(作 2D 对照基准)。

    余弦线功率累积积分:∫₀^z q'_center·cos(π(z'−H/2)/H)dz'
                      = q'_center·H/π·(sin(π(z−H/2)/H)+1)。
    """
    cum = params.q_lin_center * params.H / np.pi * (
        np.sin(np.pi * (z - params.H / 2.0) / params.H) + 1.0)
    cp_ref = params.cp(310.0)
    return params.T_in + cum / (params.m_dot * cp_ref)


def plot_contour(res, path):
    r = res["r"] * 1e3            # mm
    z = res["z"]
    T = res["T"]                  # (nr, nz)
    R, Z = np.meshgrid(r, z, indexing="ij")
    fig, ax = plt.subplots(figsize=(7, 6))
    cf = ax.contourf(Z, R, T, levels=40, cmap="inferno")
    cb = fig.colorbar(cf, ax=ax)
    cb.set_label("Temperature [°C]")
    for rb, lab in [(params.r_fuel, "fuel/gap"), (params.r_ci, "gap/clad"),
                    (params.r_co, "clad/coolant")]:
        ax.axhline(rb * 1e3, color="cyan", ls="--", lw=0.8, alpha=0.7)
    ax.set_xlabel("Axial position z [m]")
    ax.set_ylabel("Radius r [mm]")
    ax.set_title("2D axisymmetric temperature field T(r, z)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_radial_profile(res, path):
    T = res["T"]
    r = res["r"]
    z = res["z"]
    jp = T[0].argmax()
    zc = z[jp]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(r * 1e3, T[:, jp], "r-", lw=2, label="2D conjugate")
    for rb in (params.r_fuel, params.r_ci, params.r_co):
        ax.axvline(rb * 1e3, color="gray", ls=":", alpha=0.6)
    ax.text(0.5 * params.r_fuel * 1e3, T[:, jp].min() + 20, "UO$_2$", ha="center", fontsize=9)
    ax.text(0.5 * (params.r_ci + params.r_co) * 1e3, T[:, jp].min() + 20, "Zr-4", ha="center", fontsize=9)
    ax.text(0.5 * (params.r_co + params.r_outer) * 1e3, T[:, jp].min() + 20, "coolant", ha="center", fontsize=9)
    ax.set_xlabel("Radius r [mm]")
    ax.set_ylabel("Temperature [°C]")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(f"Radial profile @ z={zc:.2f} m  (2D peak {T[0].max():.0f}°C)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_axial_compare(res, path):
    T = res["T"]
    z = res["z"]
    T_center = T[0]                                  # 燃料中心线
    T_coolmix = np.array([_mix_temp(res, j) for j in range(res["nz"])])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(z, T_center, "r-", lw=2, label="2D fuel centerline")
    ax.plot(z, T_coolmix, "b-", lw=2, label="2D coolant (mixed)")
    ax.plot(z, _coolant_analytic(z), "k--", lw=1, alpha=0.7,
            label="coolant (energy balance)")
    ax.axhline(params.T_sat, color="gray", ls=":", alpha=0.5, label=f"$T_{{sat}}$={params.T_sat:.0f}°C")
    ax.set_xlabel("Axial position z [m]")
    ax.set_ylabel("Temperature [°C]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    ax.set_title("Axial temperature (2D vs energy-balance reference)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_3d_render(res, path):
    """轴对称解绕轴旋转 → 缺角剖切 3D 温度场:3/4 棒外表面 + 两个径向剖切面
    (露出炽热芯块)。"""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    T = res["T"]
    rr = res["r"] * 1e3                            # mm
    z = res["z"]
    norm = plt.Normalize(T.min(), T.max())
    cmap = plt.cm.inferno

    fig = plt.figure(figsize=(8, 6.5))
    ax = fig.add_subplot(111, projection="3d")

    # 3/4 外表面(r=r_co),缺口 [0, 90°] 露出内部;表面温度沿 z
    i_co = np.where(res["is_clad"])[0][-1]
    theta = np.linspace(0.5 * np.pi, 2.0 * np.pi, 80)
    Zg, Th = np.meshgrid(z, theta, indexing="ij")
    Xs = params.r_co * 1e3 * np.cos(Th)
    Ys = params.r_co * 1e3 * np.sin(Th)
    Cs = np.tile(T[i_co][:, None], (1, theta.size))
    ax.plot_surface(Xs, Ys, Zg, facecolors=cmap(norm(Cs)),
                    rstride=2, cstride=2, alpha=0.9, linewidth=0, antialiased=False, shade=False)

    # 两个径向剖切面(θ=90° 与 θ=0/360°),平面上色 = T(r,z),露出热芯
    Rr, Zr = np.meshgrid(rr, z, indexing="ij")
    for th in (0.5 * np.pi, 0.0):
        Xp = Rr * np.cos(th)
        Yp = Rr * np.sin(th)
        ax.plot_surface(Xp, Yp, Zr, facecolors=cmap(norm(T)),
                        rstride=2, cstride=1, alpha=1.0, linewidth=0,
                        antialiased=False, shade=False)

    m = plt.cm.ScalarMappable(cmap=cmap, norm=norm); m.set_array([])
    cb = fig.colorbar(m, ax=ax, shrink=0.6, pad=0.1); cb.set_label("Temperature [°C]")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [m]")
    ax.set_title("3D fuel rod temperature (cutaway, axisymmetric revolve)")
    ax.view_init(elev=22, azim=35)                # 视角朝缺口看进去
    ax.set_box_aspect((1, 1, 2.2))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_velocity_profile(res, path):
    """求解 u(r) vs 1/7 幂律 vs 层流抛物线;含近壁边界层放大子图。"""
    import flow_solver
    fl = res["flow"]
    r = fl["r"] * 1e3                              # mm
    u = fl["u"]
    # 1/7 律(原写死剖面)与层流(关闭 van Driest)对照
    u_pl = params.u_coolant(fl["r"])
    fl_lam = flow_solver.solve_momentum(use_van_driest=False)
    u_lam = fl_lam["u"]

    fig, (ax, axz) = plt.subplots(1, 2, figsize=(12, 5))
    ax.plot(r, u, "b-", lw=2.2, label="solved (turbulent RANS)")
    ax.plot(r, u_pl, "r--", lw=1.6, label="1/7 power law (old prescribed)")
    ax.plot(fl_lam["r"] * 1e3, u_lam, "g:", lw=1.6, label="laminar (Poiseuille)")
    ax.axhline(params.u_in, color="gray", ls="-.", lw=0.8, alpha=0.6,
               label=f"$u_{{in}}$={params.u_in:.1f} m/s")
    for rb in (params.r_co, params.r_outer):
        ax.axvline(rb * 1e3, color="k", ls=":", alpha=0.4)
    ax.set_xlabel("Radius r [mm]"); ax.set_ylabel("Axial velocity $u_z$ [m/s]")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title(f"Fully-developed velocity profile  "
                 f"($u_{{max}}/u_{{in}}$={fl['u_max']/params.u_in:.3f})")

    # 近壁(r_co)边界层放大
    mask = r < (params.r_co + 0.25 * (params.r_outer - params.r_co)) * 1e3
    axz.plot(r[mask], u[mask], "b-o", lw=2, ms=3, label="solved")
    axz.plot(r[mask], u_pl[mask], "r--", lw=1.4, label="1/7 law")
    axz.axvline(params.r_co * 1e3, color="k", ls=":", alpha=0.5)
    axz.set_xlabel("Radius r [mm]"); axz.set_ylabel("$u_z$ [m/s]")
    axz.grid(alpha=0.3); axz.legend(fontsize=8)
    axz.set_title("Near heated-wall ($r_{co}$) boundary layer")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_velocity_2d(res, path):
    """r-z 速度云图 + 速度矢量,叠加温度等值线(展示流-热耦合)。

    注:充分发展流速度沿 z 不变,故云图为径向条带、矢量全指向 +z;
    叠加温度等值线凸显"速度场决定对流换热"的耦合。
    """
    fl = res["flow"]
    r = res["r"] * 1e3                             # mm
    z = res["z"]
    cr = np.where(res["is_cool"])[0]
    rc = r[cr]
    u_r = fl["u_of_r"](res["r"][cr])              # 数值速度(各冷却剂半径)
    # 速度场沿 z 平铺(充分发展)
    U2d = np.tile(u_r[:, None], (1, z.size))
    Rc, Zc = np.meshgrid(rc, z, indexing="ij")

    fig, ax = plt.subplots(figsize=(8, 6))
    cf = ax.contourf(Zc, Rc, U2d, levels=30, cmap="viridis")
    cb = fig.colorbar(cf, ax=ax); cb.set_label("Axial velocity $u_z$ [m/s]")
    # 速度矢量(全 +z,长度 ∝ u):稀疏取样
    zi = np.linspace(0.1, params.H - 0.1, 9)
    ri = np.linspace(rc.min(), rc.max(), 8)
    Zq, Rq = np.meshgrid(zi, ri)
    Uq = fl["u_of_r"]((Rq / 1e3))
    ax.quiver(Zq, Rq, Uq, np.zeros_like(Uq), color="white", alpha=0.7,
              scale=60, width=0.003, headwidth=4)
    # 叠加温度等值线(冷却剂域)
    T = res["T"][cr]
    cs = ax.contour(Zc, Rc, T, levels=8, colors="orangered", linewidths=0.8, alpha=0.85)
    ax.clabel(cs, inline=True, fontsize=6, fmt="%.0f°C")
    ax.axhline(params.r_co * 1e3, color="cyan", ls="--", lw=1.0, alpha=0.8)
    ax.set_xlabel("Axial position z [m]"); ax.set_ylabel("Radius r [mm]")
    ax.set_title("Coolant velocity field $u_z(r)$ (fully developed) + T contours")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_velocity_3d(res, path):
    """3D 速度场:u(r) 绕轴 revolve 的环形速度管,缺角剖切露出剖面。"""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    fl = res["flow"]
    z = res["z"]
    cr = np.where(res["is_cool"])[0]
    rc = res["r"][cr] * 1e3                        # mm
    u_r = fl["u_of_r"](res["r"][cr])
    U2d = np.tile(u_r[:, None], (1, z.size))       # (nr_cool, nz)
    norm = plt.Normalize(0.0, u_r.max())
    cmap = plt.cm.viridis

    fig = plt.figure(figsize=(8, 6.5))
    ax = fig.add_subplot(111, projection="3d")

    # 3/4 环形外表面(r=r_outer)缺口露内部;颜色=该半径速度(≈0)
    theta = np.linspace(0.5 * np.pi, 2.0 * np.pi, 80)
    Zg, Th = np.meshgrid(z, theta, indexing="ij")
    for r_surf, u_surf in [(rc[-1], u_r[-1])]:
        Xs = r_surf * np.cos(Th); Ys = r_surf * np.sin(Th)
        Cs = np.full_like(Zg, u_surf)
        ax.plot_surface(Xs, Ys, Zg, facecolors=cmap(norm(Cs)),
                        rstride=3, cstride=3, alpha=0.25, linewidth=0,
                        antialiased=False, shade=False)

    # 两个径向剖切面(θ=90°、0°):平面上色 = u(r),露出速度边界层
    Rr, Zr = np.meshgrid(rc, z, indexing="ij")
    for th in (0.5 * np.pi, 0.0):
        Xp = Rr * np.cos(th); Yp = Rr * np.sin(th)
        ax.plot_surface(Xp, Yp, Zr, facecolors=cmap(norm(U2d)),
                        rstride=2, cstride=2, alpha=1.0, linewidth=0,
                        antialiased=False, shade=False)

    m = plt.cm.ScalarMappable(cmap=cmap, norm=norm); m.set_array([])
    cb = fig.colorbar(m, ax=ax, shrink=0.6, pad=0.1)
    cb.set_label("Axial velocity $u_z$ [m/s]")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [m]")
    ax.set_title("3D coolant velocity field (cutaway, axisymmetric revolve)")
    ax.view_init(elev=22, azim=35)
    ax.set_box_aspect((1, 1, 2.2))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_turbulence_diag(res, path):
    """流体诊断:涡粘 μ_t(r)、壁面剪应力、沿程压降。"""
    fl = res["flow"]
    r = fl["r"] * 1e3
    mut = fl["mu_t"]
    mu_lam = params.mu(params.T_in)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    # (1) μ_t(r) 与层流黏度对比
    ax = axes[0]
    ax.plot(r, mut * 1e3, "m-", lw=2, label="$\\mu_t$ (turbulent)")
    ax.axhline(mu_lam * 1e3, color="gray", ls="--", lw=1,
               label=f"$\\mu$ (laminar)={mu_lam*1e3:.3f}")
    ax.set_xlabel("Radius r [mm]"); ax.set_ylabel("Viscosity [mPa·s]")
    ax.set_title(f"Eddy viscosity $\\mu_t(r)$  (peak/$\\mu$={mut.max()/mu_lam:.0f}×)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)

    # (2) 速度梯度 / 剪应力分布 τ(r)=μ_eff·du/dr
    ax = axes[1]
    dudr = np.gradient(fl["u"], fl["r"])
    tau = fl["mu_eff"] * dudr
    ax.plot(r, tau, "c-", lw=2)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("Radius r [mm]"); ax.set_ylabel("Shear stress $\\tau$ [Pa]")
    ax.set_title(f"Shear stress  ($\\tau_w$: in={fl['tau_w_inner']:.1f}, "
                 f"out={fl['tau_w_outer']:.1f} Pa)")
    ax.grid(alpha=0.3)

    # (3) 沿程压降(充分发展 dp/dz 常数)与 Blasius 对照
    ax = axes[2]
    z = res["z"]
    dp = -fl["dpdz"] * z / 1e3                      # kPa(累积压降)
    rho = params.rho(params.T_in)
    Re = params.G_in * params.D_h / params.mu(params.T_in)
    f = params.darcy_friction(Re)
    dpdz_blasius = f * (rho * params.u_in ** 2 / 2.0) / params.D_h
    ax.plot(z, dp, "b-", lw=2, label=f"solved ($dp/dz$={-fl['dpdz']:.0f} Pa/m)")
    ax.plot(z, dpdz_blasius * z / 1e3, "r--", lw=1.4,
            label=f"Blasius ($D_h$, {dpdz_blasius:.0f} Pa/m)")
    ax.set_xlabel("Axial position z [m]"); ax.set_ylabel("Cumulative $\\Delta p$ [kPa]")
    ax.set_title("Pressure drop along channel")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bl_development(bl_sol, path):
    """入口发展段边界层:放大的 u(r,z) 云图 + 各 z 站点剖面(柱塞→发展)。

    湍流入口长度短(~几·D_h),故云图放大到入口区才看得见边界层发展;
    全通道下游为充分发展(沿 z 不变)。
    """
    z = bl_sol["z"]; r = bl_sol["r"] * 1e3            # mm
    U = bl_sol["U"]
    Le = bl_sol["entry_length"]
    z_zoom = max(0.12, 6.0 * Le)                       # 放大窗口
    kz = np.searchsorted(z, z_zoom)
    kz = min(max(kz, 5), len(z))

    fig, (ax, axp) = plt.subplots(1, 2, figsize=(13, 5.2))
    # (1) 入口区 u(r,z) 云图
    Rg, Zg = np.meshgrid(r, z[:kz], indexing="ij")
    cf = ax.contourf(Zg * 1e3, Rg, U[:kz].T, levels=30, cmap="viridis")
    cb = fig.colorbar(cf, ax=ax); cb.set_label("Axial velocity $u_z$ [m/s]")
    ax.axvline(Le * 1e3, color="white", ls="--", lw=1.4,
               label=f"entry length $L_h$={Le*1e3:.1f} mm")
    for rb in (params.r_co, params.r_outer):
        ax.axhline(rb * 1e3, color="cyan", ls=":", lw=0.8, alpha=0.7)
    ax.set_xlabel("Axial position z [mm]"); ax.set_ylabel("Radius r [mm]")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Entry-region boundary-layer development $u_z(r,z)$")

    # (2) 各 z 站点剖面:入口柱塞 → 充分发展
    z_show = [0.0, 0.2 * Le, 0.5 * Le, Le, 2.0 * Le, z[-1]]
    labels = ["z=0 (plug)", "0.2$L_h$", "0.5$L_h$", "$L_h$", "2$L_h$", "developed"]
    cmap = plt.cm.plasma(np.linspace(0.0, 0.85, len(z_show)))
    for zs, lab, col in zip(z_show, labels, cmap):
        k = int(np.argmin(np.abs(z - zs)))
        axp.plot(r, U[k], color=col, lw=1.8, label=lab)
    for rb in (params.r_co, params.r_outer):
        axp.axvline(rb * 1e3, color="k", ls=":", alpha=0.4)
    axp.axhline(params.u_in, color="gray", ls="-.", lw=0.8, alpha=0.6)
    axp.set_xlabel("Radius r [mm]"); axp.set_ylabel("Axial velocity $u_z$ [m/s]")
    axp.grid(alpha=0.3); axp.legend(fontsize=8)
    axp.set_title("Velocity profiles along development")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_law_of_wall(bl_sol, path):
    """壁面律 u⁺(y⁺):求解剖面 vs 通用律(粘性底层 + 对数律);沿 z 发展曲线。"""
    r = bl_sol["r"]; U = bl_sol["U"][-1]               # 下游充分发展剖面
    nu = bl_sol["mu"] / bl_sol["rho"]
    utau_in = bl_sol["u_tau_inner"][-1]
    utau_out = bl_sol["u_tau_outer"][-1]
    z = bl_sol["z"]; Le = bl_sol["entry_length"]

    fig, (ax, axd) = plt.subplots(1, 2, figsize=(13, 5.2))
    # (1) u+(y+) 双壁 vs 通用律
    y_in = r - params.r_co
    yp_in = y_in * utau_in / nu
    up_in = U / utau_in
    y_out = params.r_outer - r
    yp_out = y_out * utau_out / nu
    up_out = U / utau_out
    half = 0.5 * (params.r_co + params.r_outer)
    m_in = r <= half
    m_out = r >= half
    ax.semilogx(yp_in[m_in], up_in[m_in], "bo", ms=4, label="solved (inner wall)")
    ax.semilogx(yp_out[m_out], up_out[m_out], "g^", ms=4, label="solved (outer wall)")
    yp = np.logspace(0, 3, 200)
    ax.semilogx(yp, np.where(yp < bl._Y_PLUS_CROSS, yp, np.nan), "k-", lw=1.4,
                label="$u^+=y^+$ (viscous sublayer)")
    log_law = np.log(yp) / params.kappa_turb + bl.WALL_B
    ax.semilogx(yp[yp >= bl._Y_PLUS_CROSS], log_law[yp >= bl._Y_PLUS_CROSS],
                "r--", lw=1.6,
                label=f"$u^+=\\frac{{1}}{{\\kappa}}\\ln y^++{bl.WALL_B:.0f}$ (log law)")
    ax.set_xlabel("$y^+$"); ax.set_ylabel("$u^+$")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    ax.set_title("Law of the wall  $u^+(y^+)$")

    # (2) 沿 z 发展:u_max/u_in 与壁面剪应力(归一化)
    axd.plot(z * 1e3, bl_sol["u_max"] / params.u_in, "b-", lw=2,
             label="$u_{max}/u_{in}$")
    tau = bl_sol["tau_w_inner"]
    axd.plot(z * 1e3, tau / tau[-1], "m-", lw=2,
             label=r"$\tau_{w,in}/\tau_{w,dev}$")
    axd.axvline(Le * 1e3, color="k", ls="--", lw=1.2,
                label=f"$L_h$={Le*1e3:.1f} mm")
    axd.set_xlim(0, max(0.12, 8 * Le) * 1e3)
    axd.set_xlabel("Axial position z [mm]"); axd.set_ylabel("Normalized")
    axd.grid(alpha=0.3); axd.legend(fontsize=8)
    axd.set_title("Hydrodynamic development along entry")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_heat_flux(res, path):
    """包壳外壁热流密度 q''(z) = q_lin(z)/(2π r_co)。"""
    z = res["z"]
    q_wall = params.q_linear(z) / (2.0 * np.pi * params.r_co) / 1e6   # MW/m²
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(z, q_wall, "g-", lw=2)
    ax.set_xlabel("Axial position z [m]")
    ax.set_ylabel("Wall heat flux q'' [MW/m²]")
    ax.grid(alpha=0.3)
    ax.set_title("Clad outer-wall heat flux along channel")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    print("Running 2D axisymmetric conjugate heat-transfer analysis (FiPy) ...")
    res = s2d.solve_2d(NR_FUEL, NR_GAP, NR_CLAD, NR_COOL, NZ,
                       use_k_eff=True, relax=0.7, max_iter=30)
    T = res["T"]
    z = res["z"]
    jp = T[0].argmax()

    plot_contour(res, f"{FIG_DIR}/temp_2d_contour.png")
    plot_radial_profile(res, f"{FIG_DIR}/radial_profile_2d.png")
    plot_axial_compare(res, f"{FIG_DIR}/axial_compare.png")
    plot_3d_render(res, f"{FIG_DIR}/temp_3d_render.png")
    plot_heat_flux(res, f"{FIG_DIR}/heat_flux.png")
    # 流场图
    plot_velocity_profile(res, f"{FIG_DIR}/velocity_profile.png")
    plot_velocity_2d(res, f"{FIG_DIR}/velocity_2d.png")
    plot_velocity_3d(res, f"{FIG_DIR}/velocity_3d.png")
    plot_turbulence_diag(res, f"{FIG_DIR}/turbulence_diag.png")
    # 入口发展段边界层(独立求解抛物型边界层方程 + 壁面律)
    print("Solving entry-region boundary-layer equations (marching in z) ...")
    bl_sol = bl.solve_boundary_layer(nr=80, nz=400)
    plot_bl_development(bl_sol, f"{FIG_DIR}/bl_development.png")
    plot_law_of_wall(bl_sol, f"{FIG_DIR}/law_of_wall.png")

    # 能量平衡(权重用求解出的数值速度剖面)
    fl = res["flow"]
    rho_in = params.rho(params.T_in)
    cr = np.where(res["is_cool"])[0]
    rc = res["r"][cr]; dr = np.gradient(rc)
    u_num = fl["u_of_r"](rc)
    T_out_mix = _mix_temp(res, res["nz"] - 1)
    cp_ref = params.cp(np.clip(0.5 * (params.T_in + T_out_mix), 280.0, 345.0))
    Q_cool = 2 * np.pi * np.sum(
        rho_in * cp_ref * u_num * (T[cr, -1] - params.T_in) * rc * dr)
    Q_src = params.q_lin_avg * params.H  # ∫q_lin(z)dz = q_lin_center·2H/π = q_lin_avg·H
    T_out_ref = params.T_in + Q_src / (params.m_dot * params.cp(310.0))  # 能量平衡解析
    Re_in = params.G_in * params.D_h / params.mu(params.T_in)

    print("\n===== 2D steady-state results (PWR single rod, r-z conjugate) =====")
    print(f"Mesh                : {res['nr']} radial x {res['nz']} axial cells "
          f"(Picard {res['iterations']} iters)")
    print(f"Fuel centerline max : {T[0].max():.1f} °C @ z={z[jp]:.2f} m")
    print(f"Coolant T_in/out    : {params.T_in:.0f} -> {T_out_mix:.1f} °C"
          f"   [energy-balance ref: {T_out_ref:.1f} °C]")
    print(f"Peak coolant local  : {T[cr].max():.1f} °C (near-wall)")
    print(f"Energy balance      : Q_cool/Q_src = {Q_cool / Q_src:.3f}")
    status = "SAFE (no melt)" if T.max() < 2800 else "MELT VIOLATION"
    print(f"Safety status       : {status}  (UO2 melt 2800°C)")
    print("\n----- Flow field (fully-developed turbulent momentum solve) -----")
    print(f"Reynolds number     : {Re_in:.3e}")
    print(f"Mean velocity ū     : {fl['u_bar']:.3f} m/s  (target u_in={params.u_in:.1f})")
    print(f"Peak velocity       : {fl['u_max']:.3f} m/s  (u_max/u_in={fl['u_max']/params.u_in:.3f})")
    print(f"Pressure gradient   : {-fl['dpdz']:.0f} Pa/m  "
          f"(total Δp={-fl['dpdz']*params.H/1e3:.1f} kPa over H={params.H} m)")
    print(f"Wall shear stress   : inner={fl['tau_w_inner']:.2f} Pa, "
          f"outer={fl['tau_w_outer']:.2f} Pa")
    print(f"Friction velocity   : u_τ={fl['u_tau']:.4f} m/s   "
          f"(momentum Picard {fl['iterations']} iters)")
    print("\n----- Entry-region boundary layer (parabolic marching + wall function) -----")
    Dh2 = 2.0 * (params.r_outer - params.r_co)
    print(f"Hydrodynamic entry  : L_h={bl_sol['entry_length']*1e3:.1f} mm "
          f"(~{bl_sol['entry_length']/Dh2:.1f}·D_h,flow ; ref 10·D_h={bl_sol['L_h_ref']*1e3:.1f} mm)")
    print(f"Developed u_max/u_in: {bl_sol['u_max'][-1]/params.u_in:.3f}  "
          f"(inlet plug → fully developed)")
    print(f"Developed dp/dz     : {-bl_sol['dpdz'][-1]:.0f} Pa/m  "
          f"(wall-function, force-balanced)")
    print(f"Friction velocity   : u_τ,in={bl_sol['u_tau_inner'][-1]:.4f}, "
          f"u_τ,out={bl_sol['u_tau_outer'][-1]:.4f} m/s  (law-of-the-wall)")
    print(f"\nFigures saved to {FIG_DIR}/")


if __name__ == "__main__":
    main()
