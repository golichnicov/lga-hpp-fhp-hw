import click
import numpy as np
import matplotlib.pyplot as plt
from models import HPPModel, FHPModel

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 10,
})


def compute_angular_profile(
    density_mean: np.ndarray,
    x_p: np.ndarray,
    y_p: np.ndarray,
    cx: float,
    cy: float,
    r_min: float,
    r_max: float,
):
    dx = x_p - cx
    dy = y_p - cy
    dist = np.sqrt(dx ** 2 + dy ** 2)
    angles = np.mod(np.degrees(np.arctan2(dy, dx)), 360.0)
    ring_mask = (dist >= r_min) & (dist <= r_max)

    bins = np.linspace(0, 360, 37)
    centers = 0.5 * (bins[:-1] + bins[1:])
    profile = np.zeros(len(centers))
    for i in range(len(centers)):
        sec = ring_mask & (angles >= bins[i]) & (angles < bins[i + 1])
        profile[i] = np.mean(density_mean[sec]) if np.any(sec) else 0.0
    eta = float(np.std(profile) / np.mean(profile)) if np.mean(profile) > 0 else 0.0
    return centers, profile, eta


@click.group()
def cli():
    pass


@cli.command()
@click.option("--steps", default=48)
@click.option("--ensembles", default=12)
def isotropy(steps: int, ensembles: int):
    hpp_acc = np.zeros((120, 120))
    fhp_acc = np.zeros((138, 120))

    for s in range(ensembles):
        hpp = HPPModel(120, 120, seed=s)
        hpp.init_disk_pulse(60.0, 60.0, 10.0, p_bg=0.22, p_disk=0.85)
        for _ in range(steps):
            hpp.step()
        hpp_acc += hpp.density / 4.0

        fhp = FHPModel(138, 120, seed=s)
        fhp.init_disk_pulse(
            138 * fhp.SQRT3_2 / 2.0, 60.0, 10.0, p_bg=0.22, p_disk=0.85
        )
        for _ in range(steps):
            fhp.step()
        fhp_acc += fhp.density / 6.0

    hpp_mean = hpp_acc / ensembles
    fhp_mean = fhp_acc / ensembles

    xh, yh = HPPModel(120, 120).physical_coords()
    xf, yf = FHPModel(138, 120).physical_coords()

    ang_h, prof_h, eta_h = compute_angular_profile(
        hpp_mean, xh, yh, 60.0, 60.0, 26.0, 36.0
    )
    ang_f, prof_f, eta_f = compute_angular_profile(
        fhp_mean,
        xf,
        yf,
        60.0,
        138 * FHPModel.SQRT3_2 / 2.0,
        26.0,
        36.0,
    )

    click.echo(
        f"Анизотропия кольца фронта: HPP eta = {eta_h:.4f}, FHP eta = {eta_f:.4f}"
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    im1 = axes[0].imshow(
        hpp_mean,
        origin="lower",
        cmap="inferno",
        extent=[0, 120, 0, 120],
        vmin=0.2,
        vmax=0.45,
    )
    axes[0].set_title(f"HPP (D2Q4), t = {steps}")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")

    im2 = axes[1].imshow(
        fhp_mean,
        origin="lower",
        cmap="inferno",
        extent=[0, 120, 0, 138 * FHPModel.SQRT3_2],
        vmin=0.2,
        vmax=0.45,
    )
    axes[1].set_title(f"FHP (D2Q6), t = {steps}")
    axes[1].set_xlabel("x")

    axes[2].plot(
        ang_h, prof_h, "o-", color="#e74c3c", lw=1.8,
        label=f"HPP (eta = {eta_h:.3f})"
    )
    axes[2].plot(
        ang_f, prof_f, "s-", color="#2980b9", lw=1.8,
        label=f"FHP (eta = {eta_f:.3f})"
    )
    axes[2].set_title("Угловой профиль плотности фронта")
    axes[2].set_xlabel("Угол, град")
    axes[2].set_ylabel("Средняя заполненность")
    axes[2].grid(True, linestyle="--", alpha=0.5)
    axes[2].legend()

    fig.colorbar(im2, ax=axes[:2], shrink=0.82, label="Заполненность на канал")
    plt.tight_layout()
    plt.savefig("fig1_isotropy_comparison.png", dpi=300)
    plt.close()


@cli.command()
@click.option("--steps", default=150)
def three_body(steps: int):
    fhp_on = FHPModel(60, 60, enable_three_body=True, seed=10)
    fhp_off = FHPModel(60, 60, enable_three_body=False, seed=10)

    probs = (0.7, 0.1, 0.7, 0.1, 0.7, 0.1)
    fhp_on.init_random(probs)
    fhp_off.init_random(probs)

    imb_on, imb_off = [], []
    for _ in range(steps):
        imb_on.append(abs(fhp_on.even_odd_imbalance()))
        imb_off.append(abs(fhp_off.even_odd_imbalance()))
        fhp_on.step()
        fhp_off.step()

    plt.figure(figsize=(9.5, 5))
    plt.plot(
        imb_off,
        color="#e74c3c",
        lw=2,
        label="FHP без 3-частичных столкновений (ложный инвариант)",
    )
    plt.plot(
        imb_on,
        color="#27ae60",
        lw=2,
        label="FHP-I с 3-частичными столкновениями",
    )
    plt.xlabel("Шаг времени t")
    plt.ylabel("|N_even - N_odd|")
    plt.title("Роль 3-частичных столкновений в разрушении ложного инварианта FHP")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("fig3_three_body_invariant.png", dpi=300)
    plt.close()
    click.echo(
        f"Финальный дисбаланс: без 3-частичных = {imb_off[-1]}, "
        f"с 3-частичными = {imb_on[-1]}"
    )


@cli.command()
@click.option("--steps", default=200)
def obstacle(steps: int):
    hpp = HPPModel(80, 160, seed=42)
    hpp.set_channel_walls()
    hpp.add_cylinder(40.0, 50.0, 9.0)
    hpp.init_random((0.65, 0.25, 0.10, 0.25))

    fhp = FHPModel(92, 160, seed=42)
    fhp.set_channel_walls()
    fhp.add_cylinder(92 * fhp.SQRT3_2 / 2.0, 50.0, 9.0)
    fhp.init_random((0.65, 0.45, 0.15, 0.10, 0.15, 0.45))

    ux_h_acc, uy_h_acc = None, None
    ux_f_acc, uy_f_acc = None, None
    avg_count = 0

    for t in range(steps):
        hpp.step()
        fhp.step()
        if t >= steps // 2:
            xh, yh, uxh, uyh = hpp.coarse_velocity(block=8)
            xf, yf, uxf, uyf = fhp.coarse_velocity(block=8)
            ux_h_acc = uxh if ux_h_acc is None else ux_h_acc + uxh
            uy_h_acc = uyh if uy_h_acc is None else uy_h_acc + uyh
            ux_f_acc = uxf if ux_f_acc is None else ux_f_acc + uxf
            uy_f_acc = uyf if uy_f_acc is None else uy_f_acc + uyf
            avg_count += 1

    ux_h, uy_h = ux_h_acc / avg_count, uy_h_acc / avg_count
    ux_f, uy_f = ux_f_acc / avg_count, uy_f_acc / avg_count

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5))
    ax1.imshow(
        hpp.walls,
        origin="lower",
        cmap="gray_r",
        alpha=0.35,
        extent=[0, 160, 0, 80],
    )
    ax1.quiver(xh, yh, ux_h, uy_h, np.hypot(ux_h, uy_h), cmap="plasma", scale=3.5)
    ax1.set_title("Усреднённое поле скоростей обтекания цилиндра: HPP (D2Q4)")
    ax1.set_ylabel("y")

    ax2.imshow(
        fhp.walls,
        origin="lower",
        cmap="gray_r",
        alpha=0.35,
        extent=[0, 160, 0, 92 * FHPModel.SQRT3_2],
    )
    ax2.quiver(xf, yf, ux_f, uy_f, np.hypot(ux_f, uy_f), cmap="plasma", scale=3.5)
    ax2.set_title("Усреднённое поле скоростей обтекания цилиндра: FHP (D2Q6)")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")

    plt.tight_layout()
    plt.savefig("fig4_cylinder_flow.png", dpi=300)
    plt.close()
    click.echo("График обтекания сохранён: fig4_cylinder_flow.png")


if __name__ == "__main__":
    cli()
