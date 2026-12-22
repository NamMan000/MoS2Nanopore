import streamlit as st
import hyperspy.api as hs
import matplotlib.pyplot as plt
import io
import tempfile
import os

from doping import extract_atoms_manual
from plotting_doping import plot_atoms


st.title("🔬 DM4 Image Processor")
st.write("Upload a .dm4 file to process and display the image.")


# --------------------------------------------------
# 1. File uploader
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Choose a DM4 file",
    type=["dm4", "dm3", "tif", "tiff"]
)


demo_but = st.button("Or choose a demo image to analyze")
file_demo = "NamMan000/MoS2Nanopore/sample"

# --------------------------------------------------
# 2. Load and display image
# --------------------------------------------------

if uploaded_file is not None:

    with st.spinner("Processing file..."):

        # Create temporary DM4 file
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".dm4"
        ) as tmp_file:

            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name

        try:
            # Load DM4 with HyperSpy
            signal = hs.load(tmp_file_path)
            image_data = signal.data

        finally:
            # Remove temporary file
            if os.path.exists(tmp_file_path):
                os.remove(tmp_file_path)

elif:
    signal = hs.load(file_demo)
    image_data = signal.data


    # --------------------------------------------------
    # 3. Display original image
    # --------------------------------------------------

    st.subheader("Original Image")

    fig_original, ax = plt.subplots()

    ax.imshow(image_data, cmap="gray")
    ax.axis("off")

    st.pyplot(fig_original)


    # --------------------------------------------------
    # 4. Download original image
    # --------------------------------------------------

    buf = io.BytesIO()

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


    # --------------------------------------------------
    # 5. Tungsten Doping button
    # --------------------------------------------------
    atoms_but = st.button("Find all atoms")

    doping_but = st.button("Find doped atoms")

    if doping_but:

        with st.spinner("Extracting dopants..."):

            # Run atom extraction
            moly_blobs, tungs_blobs = extract_atoms_manual(image_data, 20)
            
            # Generate doping plot
            fig_doping, ax = plot_atoms(
                moly_blobs,
                tungs_blobs,
                image_data
            )

            st.write("Number of  dopant atoms:", len(tungs_blobs))
            st.write("Number of  atoms:", len(moly_blobs))
            st.write("Dopant Ratio:", len(tung_blobs)/len(moly_blobs).floor, ":1 ")




        # --------------------------------------------------
        # 6. Display doping output
        # --------------------------------------------------

        st.pyplot(fig_doping)

    

    from bayesian import extract_atoms_bayesian, auto_tune_image_parameters, evaluate_parameters, atom_fitness
    if atoms_but:

        with st.spinner("Extracting atoms..."):

            # Run atom extraction
            moly_blobs, r, string = extract_atoms_bayesian(image_data, 10)

            st.write("Number of  atoms:", len(moly_blobs))
            st.write("Parameters:", string)

            
            # Generate doping plot
            fig_bayesian, ax = plot_atoms(
                moly_blobs,
                None,
                image_data
            )


        # --------------------------------------------------
        # 6. Display doping output
        # --------------------------------------------------

        st.pyplot(fig_bayesian)

