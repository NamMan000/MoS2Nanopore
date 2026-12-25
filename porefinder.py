import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.measure import label, regionprops
from skimage.morphology import binary_closing, disk as morph_disk


def pore_first(atoms, intensity_image, prc, atom_radii,
               edge_tolerance=2.0):

    atoms = np.asarray(atoms, dtype=float)
    image = np.asarray(intensity_image)

    # 1. Detect initial dark pore region
    thresh = np.percentile(image, prc)
    pore_mask = image < thresh

    pore_mask = binary_closing(pore_mask, morph_disk(2))

    labeled = label(pore_mask)
    regions = regionprops(labeled)

    if not regions:
        raise RuntimeError("No dark pore region detected.")

    largest = max(regions, key=lambda r: r.area)
    pore_mask = labeled == largest.label

    # 2. Assign atomic radii
    if np.isscalar(atom_radii):
        radii = np.full(len(atoms), float(atom_radii))
    else:
        radii = np.asarray(atom_radii, dtype=float)

    if len(radii) != len(atoms):
        raise ValueError("One radius is required per atom.")

    if np.any(radii <= 0):
        raise ValueError("Atom radii must be positive.")

    # 3. Calculate distance to dark pore
    distance_map, nearest_indices = distance_transform_edt(
        ~pore_mask,
        return_indices=True
    )

    x = np.clip(np.round(atoms[:, 0]).astype(int),
                0, image.shape[1] - 1)

    y = np.clip(np.round(atoms[:, 1]).astype(int),
                0, image.shape[0] - 1)

    atom_distances = distance_map[y, x]

    nearest_y = nearest_indices[0, y, x]
    nearest_x = nearest_indices[1, y, x]

    # 4. Identify surrounding atoms with adjustable tolerance
    outside_pore = ~pore_mask[y, x]

    is_edge_atom = (
        (atom_distances <= radii + edge_tolerance) &
        outside_pore
    )

    edge_atoms = atoms[is_edge_atom]
    edge_radii = radii[is_edge_atom]

    if len(edge_atoms) < 3:
        raise RuntimeError("Not enough surrounding atoms detected.")

    # 5. Determine inward-facing atomic edges
    vectors = np.column_stack((
        nearest_x[is_edge_atom] - x[is_edge_atom],
        nearest_y[is_edge_atom] - y[is_edge_atom]
    )).astype(float)

    norms = np.linalg.norm(vectors, axis=1)
    valid = norms > 0

    edge_atoms = edge_atoms[valid]
    edge_radii = edge_radii[valid]
    vectors = vectors[valid]
    norms = norms[valid]

    directions = vectors / norms[:, None]

    inward_points = (
        edge_atoms + directions * edge_radii[:, None]
    )

    # 6. Order points around pore center
    pore_center = np.mean(inward_points, axis=0)

    angles = np.arctan2(
        inward_points[:, 1] - pore_center[1],
        inward_points[:, 0] - pore_center[0]
    )

    order = np.argsort(angles)

    edge_atoms = edge_atoms[order]
    inward_points = inward_points[order]

    pore_contour = np.vstack((
        inward_points,
        inward_points[0]
    ))

    return edge_atoms, pore_contour, inward_points, pore_mask
