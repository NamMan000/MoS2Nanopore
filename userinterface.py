
import streamlit as st
import hyperspy.api as hs
import matplotlib.pyplot as plt
import io
import tempfile
import os
import numpy as np

from doping import extract_atoms_manual
from plotting_doping import plot_atoms
from bayesian import extract_atoms_bayesian

# Import your pore functions
from porefinder import pore_first
from plottingcontour import plot_exterior

from pore_first_orig import pore_first_finder


st.title("🔬 DM4 Image Processor")
st.write("Upload a DM4 file to process and display the image.")

# --------------------------------------------------
# 1. File uploader
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Choose a DM4 file",
    type=["dm4", "dm3", "tif", "tiff"]
)

demo_but = st.button("Or choose a demo image to analyze")
from PIL import Image

img = Image.open("sample.png").convert("L")
img.save("sample.png")

file_demo = "sample.png"

# --------------------------------------------------
# 2. Load image
# --------------------------------------------------

if uploaded_file is not None:

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".dm4"
    ) as tmp_file:

        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name

    try:
        signal = hs.load(tmp_file_path)
        st.session_state.image_data = signal.data

    finally:
        if os.path.exists(tmp_file_path):
            os.remove(tmp_file_path)

elif demo_but:
    signal = hs.load(file_demo)
    
    st.session_state.image_data = signal.data


# --------------------------------------------------
# 3. Process selected image
# --------------------------------------------------

if "image_data" in st.session_state:

    image_data = st.session_state.image_data

    st.subheader("Original Image")

    fig_original, ax = plt.subplots()
    ax.imshow(image_data, cmap="gray")
    ax.axis("off")

    st.pyplot(fig_original)
    plt.close(fig_original)

    # --------------------------------------------------
    # 4. Download original image
    # --------------------------------------------------

    buf = io.BytesIO()

    fig_original, ax = plt.subplots()
    ax.imshow(image_data, cmap="gray")
    ax.axis("off")

    fig_original.savefig(
        buf,
        format="png",
        bbox_inches="tight"
    )

    buf.seek(0)

    st.download_button(
        label="💾 Download Original Image",
        data=buf,
        file_name="processed_micrograph.png",
        mime="image/png"
    )

    plt.close(fig_original)

    # --------------------------------------------------
    # 5. Atom extraction
    # --------------------------------------------------

    atoms_but = st.button("Find all atoms")
    doping_but = st.button("Find doped atoms")

    if atoms_but:

        with st.spinner("Extracting atoms..."):

            moly_blobs, r, string = extract_atoms_bayesian(
                image_data, 10
            )

            st.session_state.moly_blobs = moly_blobs

            st.write("Number of atoms:", len(moly_blobs))
            st.write("Parameters:", string)

            fig_bayesian, ax = plot_atoms(
                moly_blobs,
                None,
                image_data
            )

            st.pyplot(fig_bayesian)
            plt.close(fig_bayesian)

    if doping_but:

        with st.spinner("Extracting dopants..."):

            moly_blobs, tungs_blobs = extract_atoms_manual(
                image_data, 20
            )

            fig_doping, ax = plot_atoms(
                moly_blobs,
                tungs_blobs,
                image_data
            )

            st.write("Number of dopant atoms:", len(tungs_blobs))
            st.write("Number of atoms:", len(moly_blobs))

            ratio = (
                len(tungs_blobs) / len(moly_blobs)
                if len(moly_blobs) > 0 else 0
            )

            st.write("Dopant ratio:", ratio)

            st.pyplot(fig_doping)
            plt.close(fig_doping)

    # --------------------------------------------------
    # 6. Pore reconstruction
    # --------------------------------------------------

    if "moly_blobs" in st.session_state:

        pore_but = st.button("Contour pore")
        pore_but_orig = st.button("Dilate Pore")

        if pore_but:

            moly_blobs = st.session_state.moly_blobs

            atoms = moly_blobs[:, :2]
            atom_radii = moly_blobs[:, 2]

            prc = st.number_input(
                "Pore intensity percentile",
                min_value=1,
                max_value=50,
                value=10
            )

            edge_atoms, contour, inward_points, pore_mask = (
                pore_first(
                    atoms,
                    image_data,
                    prc,
                    atom_radii
                )
            )

            fig, ax = plot_exterior(
                image_data,
                edge_atoms,
                contour,
                inward_points,
                pore_mask
            )

            st.pyplot(fig)
            plt.close(fig)
        elif pore_but_orig:
            moly_blobs = st.session_state.moly_blobs

            atoms = moly_blobs[:, :2]
            atom_radii = moly_blobs[:, 2]

            # Example sidebar or main-page controls
            prc = st.slider("Intensity Percentile Threshold", 1, 50, 10)
            search_radius = st.slider("Atom Search Radius (px)", 1, 20, 5)
            scaling = st.number_input("Scaling Factor (e.g., nm²/px)", value=0.01)

            # Run analysis
            edge_atoms, boundary_mask, area_px, area_scaled, fig = pore_first_finder(
                atoms=atoms,
                intensity_image=st.session_state.image_data,
                search_radius=search_radius,
                prc=prc,
                scaling=scaling,
            )

            # Display metrics and plot cleanly
            col1, col2, col3 = st.columns(3)
            col1.metric("Pore Area (px)", f"{area_px:,}")
            col2.metric("Scaled Area", f"{area_scaled:.4f}")
            col3.metric("Edge Atoms Found", len(edge_atoms))

            st.pyplot(fig)

