import streamlit as st
import hyperspy.api as hs
import matplotlib.pyplot as plt
import io
import tempfile
import os
import numpy as np
from PIL import Image
from doping import extract_atoms_manual
from plotting_doping import plot_atoms
from bayesian import extract_atoms_bayesian
from porefinder import pore_first
from plottingcontour import plot_exterior
from pore_first_orig import pore_first_finder

st.title("🔬 Microscopy Image Processor")
st.write("Upload a DM4 file to process and display the image.")

# --------------------------------------------------
# 1. File uploader
# --------------------------------------------------
uploaded_file = st.file_uploader(
    "Choose a DM4 file", type=["dm4", "dm3", "tif", "tiff"]
)
demo_but = st.button("Or choose a demo image to analyze")

# Ensure demo image is grayscale
if os.path.exists("sample.png"):
    img = Image.open("sample.png").convert("L")
    img.save("sample.png")
file_demo = "sample.png"

# --------------------------------------------------
# 2. Load image
# --------------------------------------------------
if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".dm4") as tmp_file:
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
    fig_original.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    st.download_button(
        label="💾 Download Original Image",
        data=buf,
        file_name="processed_micrograph.png",
        mime="image/png",
    )
    plt.close(fig_original)

    # --------------------------------------------------
    # 5. Atom extraction
    # --------------------------------------------------
    atoms_but = st.button("Find all atoms")
    doping_but = st.button("Find doped atoms")

    if atoms_but:
        with st.spinner("Extracting atoms..."):
            moly_blobs, r, string = extract_atoms_bayesian(image_data, 10)
            st.session_state.moly_blobs = moly_blobs
            st.write("Number of atoms:", len(moly_blobs))
            st.write("Parameters:", string)
            fig_bayesian, ax = plot_atoms(moly_blobs, None, image_data)
            st.pyplot(fig_bayesian)
            plt.close(fig_bayesian)

    if doping_but:
        with st.spinner("Extracting dopants..."):
            moly_blobs, tungs_blobs = extract_atoms_manual(image_data, 20)
            fig_doping, ax = plot_atoms(moly_blobs, tungs_blobs, image_data)
            st.write("Number of dopant atoms:", len(tungs_blobs))
            st.write("Number of atoms:", len(moly_blobs))
            ratio = len(tungs_blobs) / len(moly_blobs) if len(moly_blobs) > 0 else 0
            st.write("Dopant ratio:", ratio)
            st.pyplot(fig_doping)
            plt.close(fig_doping)

    # --------------------------------------------------
    # 6. Pore reconstruction (Updated with st.form)
    # --------------------------------------------------
    if "moly_blobs" in st.session_state:
        st.divider()
        st.subheader("Pore Reconstruction")

        # Track which pore mode the user selects
        col_btn1, col_btn2 = st.columns(2)
        if col_btn1.button("Contour pore"):
            st.session_state.pore_mode = "contour"
        if col_btn2.button("Dilate Pore"):
            st.session_state.pore_mode = "dilate"

        moly_blobs = st.session_state.moly_blobs
        atoms = moly_blobs[:, :2]
        atom_radii = moly_blobs[:, 2]

        # Mode 1: Contour Pore Form
        if st.session_state.get("pore_mode") == "contour":
            with st.form(key="contour_pore_form"):
                st.write("**Contour Pore Parameters**")
                prc = st.number_input(
                    "Pore intensity percentile", min_value=1, max_value=50, value=10
                )
                submit_contour = st.form_submit_button("Run Contour Analysis")

            if submit_contour:
                with st.spinner("Finding pore contour..."):
                    edge_atoms, contour, inward_points, pore_mask = pore_first(
                        atoms, image_data, prc, atom_radii
                    )
                    fig, ax = plot_exterior(
                        image_data, edge_atoms, contour, inward_points, pore_mask
                    )
                    st.pyplot(fig)
                    plt.close(fig)

        # Mode 2: Dilate Pore Form
        elif st.session_state.get("pore_mode") == "dilate":
            with st.form(key="dilate_pore_form"):
                st.write("**Dilate Pore Parameters**")
                prc = st.slider("Intensity Percentile Threshold", 1, 50, 10)
                search_radius = st.slider("Atom Search Radius (px)", 1, 20, 5)
                scaling = st.number_input("Scaling Factor (e.g., nm²/px)", value=0.01)
                submit_dilate = st.form_submit_button("Run Dilate Analysis")

            if submit_dilate:
                with st.spinner("Running pore finder..."):
                    edge_atoms, boundary_mask, area_px, area_scaled, fig = pore_first_finder(
                        atoms=atoms,
                        intensity_image=st.session_state.image_data,
                        search_radius=search_radius,
                        prc=prc,
                        scaling=scaling,
                    )
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Pore Area (px)", f"{area_px:,}")
                    col2.metric("Scaled Area", f"{area_scaled:.4f}")
                    col3.metric("Edge Atoms Found", len(edge_atoms))
                    st.pyplot(fig)
                    plt.close(fig)
