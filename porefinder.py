
import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import distance_transform_edt
from skimage.measure import label, regionprops
from skimage.morphology import binary_closing, disk as morph_disk
from matplotlib.path import Path


def pore_first(atoms, intensity_image, prc, atom_radii):
    """
    Reconstruct a nanopore boundary using atomic positions and radii.

    Parameters
    ----------
    atoms : ndarray (N, 2)
        Atomic coordinates, columns x and y.
    intensity_image : ndarray
        STEM image.
    prc : float
        Initial dark-region percentile threshold.
    atom_radii : float or ndarray (N,)
        Radius of each atom in pixels.

    Returns
    -------
    edge_atoms : ndarray
        Centers of atoms surrounding the pore.
    pore_contour : ndarray
        Atom-informed pore contour (x, y).
    inward_points : ndarray
        Inward-facing edges of surrounding atoms.
    pore_mask : ndarray
        Initial intensity-based pore mask.
    """

    atoms = np.asarray(atoms)
    image = np.asarray(intensity_image)

    # --------------------------------------------------
    # 1. INITIAL DARK-REGION DETECTION
    # --------------------------------------------------

    thresh = np.percentile(image, prc)
    pore_mask = image < thresh

    pore_mask = binary_closing(pore_mask, morph_disk(2))

    labeled = label(pore_mask)
    regions = regionprops(labeled)

    if not regions:
        raise RuntimeError("No dark pore region detected.")

    # Initial pore estimate: largest dark connected region
    largest = max(regions, key=lambda r: r.area)
    pore_mask = labeled == largest.label

    print("Initial pore area:", largest.area)

    # --------------------------------------------------
    # 2. ATOM RADII
    # --------------------------------------------------

    if np.isscalar(atom_radii):
        radii = np.full(len(atoms), float(atom_radii))
    else:
        radii = np.asarray(atom_radii, dtype=float)

    if len(radii) != len(atoms):
        raise ValueError("One radius is required per atom.")

    if np.any(radii <= 0):
        raise ValueError("Atom radii must be positive.")

    # --------------------------------------------------
    # 3. FIND DISTANCE FROM EACH ATOM TO DARK REGION
    # --------------------------------------------------

    # Distance transform also identifies the nearest dark pixel
    distance_map, nearest_indices = distance_transform_edt(
        ~pore_mask,
        return_indices=True
    )

    x = np.clip(
        np.round(atoms[:, 0]).astype(int),
        0, image.shape[1] - 1
    )

    y = np.clip(
        np.round(atoms[:, 1]).astype(int),
        0, image.shape[0] - 1
    )

    atom_distances = distance_map[y, x]

    # Find nearest dark-region pixel for every atom
    nearest_y = nearest_indices[0, y, x]
    nearest_x = nearest_indices[1, y, x]

    # --------------------------------------------------
    # 4. IDENTIFY ATOMS WHOSE PHYSICAL EDGES REACH THE PORE
    # --------------------------------------------------

    # An atom qualifies when its circular footprint
    # intersects the initial dark region.
    outside_pore = ~pore_mask[y, x]

    is_edge_atom = (
        (atom_distances <= radii) &
        outside_pore
    )

    edge_atoms = atoms[is_edge_atom]
    edge_radii = radii[is_edge_atom]

    if len(edge_atoms) < 3:
        raise RuntimeError(
            "Not enough atoms found around the pore."
        )

    # --------------------------------------------------
    # 5. FIND THE INWARD-FACING EDGE OF EACH ATOM
    # --------------------------------------------------

    selected_x = x[is_edge_atom]
    selected_y = y[is_edge_atom]

    nearest_x_selected = nearest_x[is_edge_atom]
    nearest_y_selected = nearest_y[is_edge_atom]

    # Direction from each atom center toward the dark region
    vectors = np.column_stack((
        nearest_x_selected - selected_x,
        nearest_y_selected - selected_y
    )).astype(float)

    norms = np.linalg.norm(vectors, axis=1)

    valid = norms > 0

    edge_atoms = edge_atoms[valid]
    edge_radii = edge_radii[valid]
    vectors = vectors[valid]
    norms = norms[valid]

    directions = vectors / norms[:, None]

    # Move from atom center toward the pore by one atom radius
    inward_points = (
        edge_atoms + directions * edge_radii[:, None]
    )

    # --------------------------------------------------
    # 6. CONNECT INWARD-FACING ATOMIC EDGES
    # --------------------------------------------------

    # Order points around the pore center
    pore_center = np.mean(inward_points, axis=0)

    angles = np.arctan2(
        inward_points[:, 1] - pore_center[1],
        inward_points[:, 0] - pore_center[0]
    )

    order = np.argsort(angles)

    inward_points = inward_points[order]
    edge_atoms = edge_atoms[order]

    # Close the contour
    pore_contour = np.vstack((
        inward_points,
        inward_points[0]
    ))

    return edge_atoms, pore_contour, inward_points, pore_mask
