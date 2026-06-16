"""充分发展湍流流场求解器(flow_solver)的验证测试。

验证:质量守恒(ū=u_in)、壁面无滑移、湍流/层流剖面形状、压降量级、
与 1/7 律的形状一致性,以及数值流场接入 solve_2d 后仍满足能量守恒。
"""
import numpy as np
import pytest

import params
import flow_solver as fs


def test_mass_conservation():
    """面积加权平均速度 = u_in(dp/dz 缩放保证质量守恒)。"""
    s = fs.solve_momentum()
    assert s["u_bar"] == pytest.approx(params.u_in, rel=0.01)


def test_no_slip_walls():
    """两壁无滑移:u(r_co)=u(r_outer)=0;插值在壁面为 0。"""
    s = fs.solve_momentum()
    u = fs.make_u_interp(s)
    assert float(u(params.r_co)) == pytest.approx(0.0, abs=1e-9)
    assert float(u(params.r_outer)) == pytest.approx(0.0, abs=1e-9)
    # 最近壁 cell 速度应明显小于中心(边界层)
    assert s["u"][0] < 0.6 * s["u_max"]
    assert s["u"][-1] < 0.6 * s["u_max"]


def test_turbulent_peak_factor():
    """湍流剖面较平坦:u_max/u_in 落在 1.05–1.20。"""
    s = fs.solve_momentum(use_van_driest=True)
    ratio = s["u_max"] / params.u_in
    assert 1.05 < ratio < 1.20


def test_laminar_degenerate_parabolic():
    """关闭 van Driest → 层流环形 Poiseuille,峰值因子≈1.5–2.0。"""
    s = fs.solve_momentum(use_van_driest=False)
    ratio = s["u_max"] / params.u_in
    assert 1.4 < ratio < 2.0
    # 层流涡粘为 0
    assert np.allclose(s["mu_t"], 0.0)


def test_pressure_gradient_magnitude():
    """解出 dp/dz 与环形摩擦压降量级一致(±50%)。

    环形摩擦压降参考:Δp/L = f·(ρ u²/2)/D_h,f 取 Blasius。
    解出的 dp/dz 因含内外两壁阻力,与单一 D_h 估计同量级即可。
    """
    s = fs.solve_momentum()
    rho = params.rho(params.T_in)
    Re = params.G_in * params.D_h / params.mu(params.T_in)
    f = params.darcy_friction(Re)
    dpdz_ref = -f * (rho * params.u_in ** 2 / 2.0) / params.D_h
    assert s["dpdz"] == pytest.approx(dpdz_ref, rel=0.5)
    assert s["dpdz"] < 0.0


def test_profile_shape_matches_power_law():
    """解出湍流剖面与 1/7 幂律形状高度相关(corr>0.98)。"""
    s = fs.solve_momentum()
    u_pl = params.u_coolant(s["r"])
    corr = np.corrcoef(s["u"], u_pl)[0, 1]
    assert corr > 0.98


def test_wall_shear_and_u_tau():
    """壁面剪应力 >0、摩擦速度量级合理(~0.1–0.3 m/s)。"""
    s = fs.solve_momentum()
    assert s["tau_w_inner"] > 0.0
    assert abs(s["tau_w_outer"]) > 0.0
    assert 0.1 < s["u_tau"] < 0.3


def test_flow_into_solve_2d_energy_balance():
    """数值流场接入 solve_2d 后仍满足整体能量守恒(rel 5%)。"""
    import solver2d_fipy as s2d

    res = s2d.solve_2d(nr_fuel=30, nr_gap=6, nr_clad=10, nr_cool=15, nz=80)
    assert "flow" in res
    m = s2d.build_mesh(30, 6, 10, 15, 80)
    grid = m["grid"]
    r_cc = np.asarray(grid.cellCenters[0])
    z_cc = np.asarray(grid.cellCenters[1])
    vol = np.asarray(grid.cellVolumes)
    is_fuel = r_cc < params.r_fuel
    qppp = params.q_linear(z_cc) / (np.pi * params.r_fuel ** 2)
    Q_src = float((qppp * vol)[is_fuel].sum()) * 2.0 * np.pi

    T = res["T"]
    cr = np.where(m["is_cool"])[0]
    rc = m["r"][cr]
    dr = np.gradient(rc)
    rho_in = params.rho(params.T_in)
    u_num = res["flow"]["u_of_r"](rc)
    T_out_mix = float(np.sum(rho_in * u_num * rc * dr * T[cr, -1])
                      / np.sum(rho_in * u_num * rc * dr))
    cp_ref = params.cp(np.clip(0.5 * (params.T_in + T_out_mix), 280.0, 345.0))
    Q_cool = 2.0 * np.pi * np.sum(
        rho_in * cp_ref * u_num * (T[cr, -1] - params.T_in) * rc * dr)
    assert Q_cool == pytest.approx(Q_src, rel=0.05)
