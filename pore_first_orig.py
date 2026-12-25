import matplotlib.pyplot as plt
import numpy as np
from skimage.measure import label, regionprops
from skimage.morphology import binary_closing, binary_dilation, disk as morph_disk
from skimage.segmentation import find_boundaries
import streamlit as st


def pore_first_finder(atoms, intensity_image, search_radius, prc, scaling):
    # Ensure intensity_image is 2D grayscale
    if intensity_image.ndim == 3:
        intensity_image = intensity_image[:, :, 0]

    thresh = np.percentile(intensity_image, prc)
    pore_mask = intensity_image < thresh
    pore_mask = binary_closing(pore_mask, morph_disk(3))

    # Clear out tiny stray noise pixels
    labeled = label(pore_mask)
    regions = regionprops(labeled)

    if len(regions) == 0:
        st.error(
            "No enclosed pore found. Try increasing the percentile threshold (`prc`)."
        )
        st.stop()

    # Create a mask containing only the largest pore
    single_pore_mask = np.zeros_like(pore_mask, dtype=bool)
    largest = max(regions, key=lambda r: r.area)
    single_pore_mask[labeled == largest.label] = True

    pore_area_px = largest.area
    pore_area_scaled = largest.area * scaling

    # 3. Extract the clean 1-pixel-wide boundary line
    boundary = find_boundaries(single_pore_mask, mode="thick", background=0)

    # Find hugging atoms
    boundary_dilation_mask = binary_dilation(
        boundary, morph_disk(search_radius)
    )

    # Map atom positions to image grid coords safely
    y_indices = np.clip(
        np.round(atoms[:, 1]).astype(int), 0, intensity_image.shape[0] - 1
    )
    x_indices = np.clip(
        np.round(atoms[:, 0]).astype(int), 0, intensity_image.shape[1] - 1
    )

    # Detect atoms resting inside the dilated boundary, excluding the pore interior
    is_edge_atom = (
        boundary_dilation_mask[y_indices, x_indices]
        & ~single_pore_mask[y_indices, x_indices]
    )
    edge_atoms = atoms[is_edge_atom]

    # Build Matplotlib figure for Streamlit
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(intensity_image, cmap="gray")
    ax.contour(
        single_pore_mask,  # Uses single_pore_mask (or swap with hole_mask if defined elsewhere)
        levels=[0.5],
        colors="yellow",
        linewidths=0.8,
    )
    ax.scatter(
        edge_atoms[:, 0],
        edge_atoms[:, 1],
        c="red",
        s=15,
        label="Edge Atoms",
    )
    ax.axis("off")

    return edge_atoms, boundary_dilation_mask, pore_area_px, pore_area_scaled, fig
