
def plot_exterior(
    intensity_image,
    edge_atoms,
    pore_contour,
    inward_points,
    pore_mask,
    atom_radii=None,
    figsize=(10, 10)
):
    import numpy as np
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)

    # Original STEM image
    ax.imshow(intensity_image, cmap="gray")

    # Initial intensity-based pore boundary
    ax.contour(
        pore_mask,
        levels=[0.5],
        colors="yellow",
        linewidths=1.2,
        linestyles="dashed"
    )

    # Surrounding atom centers
    ax.scatter(
        edge_atoms[:, 0],
        edge_atoms[:, 1],
        s=20,
        facecolors="none",
        edgecolors="cyan",
        linewidths=1.2,
        label="Surrounding atoms"
    )

    # Optional: display atomic radii
    if atom_radii is not None:
        for (x, y), r in zip(edge_atoms, atom_radii):
            circle = plt.Circle(
                (x, y),
                r,
                fill=False,
                color="cyan",
                alpha=0.5,
                linewidth=0.8
            )
            ax.add_patch(circle)

    # Inward-facing atomic edge points
    ax.scatter(
        inward_points[:, 0],
        inward_points[:, 1],
        s=25,
        color="red",
        label="Inward-facing atomic edges",
        zorder=4
    )

    # Reconstructed pore contour
    ax.plot(
        pore_contour[:, 0],
        pore_contour[:, 1],
        color="lime",
        linewidth=2,
        label="Reconstructed pore boundary",
        zorder=5
    )

    ax.set_title("Atom-informed nanopore boundary")
    ax.set_aspect("equal")
    ax.legend(loc="upper right")

    plt.tight_layout()
    return fig, ax
