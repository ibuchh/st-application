import io
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import DBSCAN
import scanpy as sc
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from streamlit_plotly_events import plotly_events

# Added by Irshad A Buchh
st.set_page_config(page_title="Spatial Liver Viewer", layout="wide")

@st.cache_resource
def load_datasets():
    try:
        adata_healthy = sc.read_h5ad("adata_healthy_preprocessed.h5ad")
        adata_cancer = sc.read_h5ad("adata_cancer_preprocessed.h5ad")

        adata_healthy.uns["sample_name"] = "Non-diseased"
        adata_cancer.uns["sample_name"] = "Liver cancer"

        datasets = {
            "Non-diseased": adata_healthy,
            "Liver cancer": adata_cancer,
        }

        shared_genes = sorted(
            set(adata_healthy.var_names).intersection(set(adata_cancer.var_names))
        )
        return datasets, shared_genes
    except Exception as e:
        return {}, []

DATASETS, GENE_CHOICES = load_datasets()


def _get_gene_expr(adata, gene_symbol: str):
    """Helper to fetch gene expression vector safely."""
    gene = gene_symbol.strip()
    if not gene:
        raise ValueError("Empty gene symbol")

    exact = [g for g in adata.var_names if g.upper() == gene.upper()]
    if exact:
        g = exact[0]
    else:
        partial = [g for g in adata.var_names if gene.upper() in g.upper()]
        if partial:
            g = partial[0]
        else:
            all_genes = sorted(list(adata.var_names))
            suggestions = ", ".join(all_genes[:15])
            raise ValueError(f"Gene '{gene_symbol}' not found. Try: {suggestions}")

    vec = adata[:, g].X
    if sp.issparse(vec):
        vec = vec.toarray().ravel()
    else:
        vec = np.asarray(vec).ravel()

    return g, vec

SIGNATURES = {
    "Proliferation": ["MKI67", "TOP2A", "PCNA"],
    "Immune infiltration": ["CD3D", "CD3E", "PTPRC", "CD8A"],
    "Stromal / ECM": ["COL1A1", "COL1A2", "COL3A1", "COL6A1"],
}

def compute_signature_scores(adata, signature_name: str):
    genes = SIGNATURES.get(signature_name, [])
    if not genes:
        raise ValueError(f"No genes defined for signature '{signature_name}'")

    present = []
    for g in genes:
        for v in adata.var_names:
            if v.upper() == g.upper():
                present.append(v)
                break

    if not present:
        return np.zeros(adata.n_obs), []

    Xsub = adata[:, present].X
    if sp.issparse(Xsub):
        scores = np.asarray(Xsub.sum(axis=1)).ravel()
    else:
        scores = Xsub.sum(axis=1)

    return scores, present


def compute_zones(sample_name, signature_name, hot_quantile, eps, min_samples):
    adata = DATASETS[sample_name]
    scores, used_genes = compute_signature_scores(adata, signature_name)

    x = adata.obs["x_centroid"].values
    y = adata.obs["y_centroid"].values

    coords = np.column_stack([x, y])
    thresh = np.quantile(scores, hot_quantile)
    hot_mask = scores >= thresh
    n_hot = int(hot_mask.sum())

    zone_labels = np.full(adata.n_obs, -1, dtype=int)
    driver_dict = {}

    if n_hot >= min_samples:
        hot_coords = coords[hot_mask]
        clustering = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit(hot_coords)
        labels_hot = clustering.labels_
        zone_labels[hot_mask] = labels_hot

        unique_zones = sorted(z for z in np.unique(labels_hot) if z != -1)
        if unique_zones:
            X = adata.X
            for z in unique_zones:
                in_zone = zone_labels == z
                n_in = int(in_zone.sum())
                if n_in < 10:
                    continue

                out_zone = ~in_zone
                if sp.issparse(X):
                    mean_in = np.asarray(X[in_zone].mean(axis=0)).ravel()
                    mean_out = np.asarray(X[out_zone].mean(axis=0)).ravel()
                else:
                    mean_in = X[in_zone].mean(axis=0)
                    mean_out = X[out_zone].mean(axis=0)

                mean_out = mean_out + 1e-6
                fc = mean_in / mean_out
                min_expr_threshold = 0.1
                valid_idx = mean_in > min_expr_threshold

                if valid_idx.sum() > 0:
                    fc_filtered = np.where(valid_idx, fc, 0)
                    top_idx = np.argsort(fc_filtered)[::-1][:10]
                    top_genes = adata.var_names[top_idx]
                    top_fc = fc[top_idx]
                    zone_key = f"Zone {z}"
                    driver_dict[zone_key] = [
                        {"gene": g, "fc": float(fv)} for g, fv in zip(top_genes, top_fc) if fv > 1.0
                    ]

    df_cells = pd.DataFrame({
        "x": x, "y": y, "score": scores, "zone": zone_labels, "is_hot": hot_mask
    })
    df_cells["zone_str"] = df_cells["zone"].apply(lambda z: "Background" if z == -1 else f"Zone {z}")
    return df_cells, driver_dict, n_hot


@st.cache_data
def get_umap_coords(sample_name: str):
    adata = DATASETS[sample_name]
    return adata.obsm["X_umap"] if "X_umap" in adata.obsm else None


def get_plotly_config(height, width, filename="plot"):
    return {
        'toImageButtonOptions': {
            'format': 'png', 'filename': filename,
            'height': int(height), 'width': int(width), 'scale': 2
        },
        'displayModeBar': True,
    }

def generate_hexagons(df_obs, radius=15):
    """
    Generates hexagonal coordinates around centroids for users who don't have shape data.
    radius: Adjust based on your coordinate system (e.g., 10-20 for Visium).
    """
    x_all = []
    y_all = []
    
    angles = np.linspace(0, 2*np.pi, 7)
    
    for _, row in df_obs.iterrows():
        cx, cy = row['x_centroid'], row['y_centroid']
        
        hex_x = cx + radius * np.cos(angles)
        hex_y = cy + radius * np.sin(angles)
        
        x_all.extend(hex_x)
        x_all.append(None) 
        y_all.extend(hex_y)
        y_all.append(None) 
        
    return x_all, y_all

def render_download_buttons(fig, filename_prefix):
    """Adds PDF and PNG download buttons for any Plotly figure."""
    fig.update_layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(color='black'),
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(showgrid=False, zeroline=False),
    )
    
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        if st.button("Download PDF", key=f"pdf_{filename_prefix}"):
            try:
                buffer_pdf = io.BytesIO()
                fig.write_image(buffer_pdf, format="pdf", engine="kaleido")
                st.download_button(
                    label="Click to Save PDF",
                    data=buffer_pdf,
                    file_name=f"{filename_prefix}.pdf",
                    mime="application/pdf"
                )
            except Exception as e:
                st.error(f"PDF Export Failed: {e}. Is 'kaleido' installed?")
    with col_d2:
        if st.button("Download PNG", key=f"png_{filename_prefix}"):
            try:
                buffer_png = io.BytesIO()
                fig.write_image(buffer_png, format="png", engine="kaleido", scale=3)
                st.download_button(
                    label="Click to Save PNG",
                    data=buffer_png,
                    file_name=f"{filename_prefix}.png",
                    mime="image/png"
                )
            except Exception as e:
                st.error(f"PNG Export Failed: {e}")

def main():
    # st.set_page_config(page_title="Spatial Liver Viewer", layout="wide")

    st.markdown("""
        <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; }
        iframe[title="streamlit_plotly_events.plotly_events"] { border: 1px solid #f0f0f0; display: block; }
        </style>
    """, unsafe_allow_html=True)

    if not DATASETS:
        st.error("Datasets not loaded. Please ensure .h5ad files are in the directory.")
        return

    st.title("Spatial Liver Viewer – Xenium Healthy vs Cancer")
    
        
    mode = st.sidebar.radio(
        "Analysis Mode",
        ["Home", "Gene / Cluster view", "Spatial compare", "Hot zones & driver genes", "UMAP visualization", "Violin plots"],
        index=0,
    )

    if mode == "Home":
        run_home_page()
    elif mode == "Gene / Cluster view":
        run_gene_cluster_mode()
    elif mode == "Spatial compare":
        run_compare_mode()
    elif mode == "Hot zones & driver genes":
        run_hotzones_mode()
    elif mode == "UMAP visualization":
        run_umap_mode()
    else:
        run_violin_mode()


def run_home_page():
    st.markdown("""
    ## Overview
    Welcome to the **Spatial Transcriptomics Liver Atlas**. This interactive platform visualizes gene expression 
    across mouse liver tissue, enabling direct comparison between **Healthy (Non-diseased)** and **Cancerous** samples.
    
    Think of this as a "Google Maps" for biology: it allows you to zoom into the molecular level of tissue to understand 
    how disease alters gene activity and spatial organization.
    
    ### Key Features
    * **Spatial Compare:** A "curtain view" slider to visually compare healthy vs. cancer tissue side-by-side.
    * **Hot Zones:** Automatically detect and highlight regions where specific disease signatures are active.
    * **Interactive Viewer:** Zoom, pan, and search for any gene to see its spatial distribution.
    * **Data Driven:** Built using high-resolution 10x Genomics Visium/Xenium data.

    ### Getting Started
    Select an **Analysis Mode** from the sidebar to begin exploring.
    """)
    
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.info(f"**Total genes available**: {len(GENE_CHOICES):,}")
    with col2:
        n_cells = sum(DATASETS[s].n_obs for s in DATASETS)
        st.info(f"**Total cells**: {n_cells:,}")


def run_gene_cluster_mode():
    col_controls, col_plot = st.columns([1, 3])

    with col_controls:
        sample_name = st.selectbox("Sample", list(DATASETS.keys()))
        view_mode = st.radio("View mode", ["Gene view", "Cluster view"])
        
        show_boundaries = st.checkbox("Show Cell Boundaries", value=False)
        if show_boundaries:
            boundary_radius = st.slider("Boundary Radius", 5, 50, 15, help="Adjust size of generated hexagons")
            st.caption(" Computing boundaries... this may lag slightly.")

        point_size = st.slider("Point size", 1, 10, 3)
        gene_symbol = st.selectbox("Gene symbol", options=GENE_CHOICES, index=0) if view_mode == "Gene view" else None

        st.markdown("---")
        use_roi = st.checkbox("Enable ROI selection", value=False)
        fig_width = st.number_input("Figure width", 400, 3000, 1000, 100, key="gene_w")
        fig_height = st.number_input("Figure height", 400, 3000, 700, 100, key="gene_h")

    with col_plot:
        adata = DATASETS[sample_name]
        x, y = adata.obs["x_centroid"].values, adata.obs["y_centroid"].values
        
        if view_mode == "Gene view":
            g, expr = _get_gene_expr(adata, gene_symbol)
            df = pd.DataFrame({"x": x, "y": y, "expr": np.log1p(expr)})
            fig = px.scatter(
                df, x="x", y="y", color="expr", color_continuous_scale="Viridis",
                title=f"{sample_name}: {g} expression"
            )
        else:
            clusters = adata.obs["cluster"].astype("category")
            df = pd.DataFrame({"x": x, "y": y, "cluster": clusters})
            fig = px.scatter(
                df, x="x", y="y", color="cluster",
                title=f"{sample_name}: Leiden clusters"
            )
        fig.update_layout(
            autosize=False, width=int(fig_width), height=int(fig_height),
            xaxis_title="x (µm)", yaxis_title="y (µm)",
            dragmode="select" if use_roi else "zoom", plot_bgcolor='white'
        )
        fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1)
        fig.update_traces(marker={"size": point_size, "line": {"width": 0}})

        if show_boundaries:
            with st.spinner("Generating spatial boundaries..."):
                bx, by = generate_hexagons(adata.obs, radius=boundary_radius)
                
                fig.add_trace(go.Scatter(
                    x=bx, y=by, 
                    mode='lines',
                    line=dict(color='black', width=0.5),
                    hoverinfo='skip',
                    showlegend=False
                ))

        if use_roi:
            plotly_events(fig, select_event=True, key=f"roi-{sample_name}", override_height=int(fig_height), override_width=int(fig_width))
        else:
            st.plotly_chart(fig, config=get_plotly_config(fig_height, fig_width))
            st.markdown("#### Export Plot")
            render_download_buttons(fig, f"{sample_name}_{view_mode}")


def run_compare_mode():
    col_controls, col_plot = st.columns([1, 3])

    with col_controls:
        gene_symbol = st.selectbox("Gene symbol", GENE_CHOICES, index=0)
        with st.form("slider_form"):
            st.markdown("### Comparison Settings")
            slider_val = st.slider("Slide curtain", 0.1, 0.9, 0.5, 0.05)
            point_size = st.slider("Point size", 1, 10, 3)
            submitted = st.form_submit_button("Update View")
        st.info("Adjust slider and click 'Update View' before downloading.")

    with col_plot:
        ah, ac = DATASETS["Non-diseased"], DATASETS["Liver cancer"]
        g_h, expr_h = _get_gene_expr(ah, gene_symbol)
        g_c, expr_c = _get_gene_expr(ac, gene_symbol)

        xh, xc = ah.obs["x_centroid"].values, ac.obs["x_centroid"].values
        x_min, x_max = min(xh.min(), xc.min()), max(xh.max(), xc.max())
        
        def norm01(arr): return (arr - x_min) / (x_max - x_min) if x_max != x_min else arr
        xh_n, xc_n = norm01(xh), norm01(xc)
        
        mask_h, mask_c = xh_n < slider_val, xc_n >= slider_val

        df = pd.concat([
            pd.DataFrame({"x": xh_n[mask_h], "y": ah.obs["y_centroid"].values[mask_h], "expr": np.log1p(expr_h)[mask_h]}),
            pd.DataFrame({"x": xc_n[mask_c], "y": ac.obs["y_centroid"].values[mask_c], "expr": np.log1p(expr_c)[mask_c]})
        ], ignore_index=True)

        fig = px.scatter(
            df, x="x", y="y", color="expr", color_continuous_scale="Viridis",
            title=f"Spatial Compare: {gene_symbol}"
        )
        
        y_min, y_max = df['y'].min(), df['y'].max()
        fig.add_shape(type="line", x0=slider_val, y0=y_min, x1=slider_val, y1=y_max, line=dict(color="red", width=5, dash="dash"))
        
        fig.add_annotation(x=slider_val/2, y=y_min, text="NON-DISEASED", 
                           showarrow=False, font=dict(size=20, color="black"), 
                           bgcolor="rgba(255,255,255,0.7)", yanchor="top")
        fig.add_annotation(x=(1+slider_val)/2, y=y_min, text="LIVER CANCER", 
                           showarrow=False, font=dict(size=20, color="black"), 
                           bgcolor="rgba(255,255,255,0.7)", yanchor="top")
        
        fig.update_layout(
            autosize=False, width=1000, height=700,
            xaxis=dict(showgrid=False, showticklabels=False), yaxis=dict(showgrid=False, showticklabels=False),
        )
        fig.update_yaxes(autorange="reversed")
        fig.update_traces(marker={"size": point_size, "opacity":0.9, "line": {"width": 0}})
        
        st.plotly_chart(fig, use_container_width=True)
        render_download_buttons(fig, f"compare_{gene_symbol}")


def run_hotzones_mode():
    col_controls, col_plot = st.columns([1, 3])

    with col_controls:
        sample_name = st.selectbox("Sample", list(DATASETS.keys()))
        signature_name = st.selectbox("Signature", list(SIGNATURES.keys()))
        point_size = st.slider("Point size", 2, 10, 3)
        hot_q = st.slider("Hot-cell quantile", 0.7, 0.99, 0.80)
        eps = st.slider("DBSCAN eps", 50, 500, 150)
        min_samples = st.slider("DBSCAN min_samples", 10, 200, 50)
        run_button = st.button("Compute hot zones", type="primary")
        
        st.markdown("---")
        fig_width = st.number_input("Width", 400, 3000, 1000, 100, key="hz_w")
        fig_height = st.number_input("Height", 400, 3000, 600, 100, key="hz_h")

    with col_plot:
        if "hz_data" not in st.session_state:
            st.session_state.hz_data = None
        
        if run_button:
            with st.spinner("Computing hot zones..."):
                df_cells, driver_dict, n_hot = compute_zones(sample_name, signature_name, hot_q, eps, min_samples)
                st.session_state.hz_data = (df_cells, driver_dict, n_hot, sample_name, signature_name)
        
        if st.session_state.hz_data is None:
            st.info("Choose parameters and press 'Compute hot zones' to start.")
            return

        df_cells, driver_dict, n_hot, s_name, sig_name = st.session_state.hz_data
        
        if s_name != sample_name or sig_name != signature_name:
            st.warning("Parameters changed. Please click 'Compute hot zones' again to update the view.")

        zone_colors = {"Background": "#d9d9d9"}
        zones = sorted([z for z in df_cells["zone"].unique() if z != -1])
        colors = px.colors.qualitative.Set1 + px.colors.qualitative.Set2
        for i, z in enumerate(zones):
            zone_colors[f"Zone {z}"] = colors[i % len(colors)]

        fig = px.scatter(
            df_cells, x="x", y="y", color="zone_str",
            color_discrete_map=zone_colors,
            title=f"{s_name}: {sig_name} hot zones",
        )
        
        fig.update_layout(
            autosize=False, width=int(fig_width), height=int(fig_height),
            xaxis_title="x (µm)", yaxis_title="y (µm)",
            hovermode="closest", dragmode="zoom"
        )
        fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1)
        fig.update_traces(marker={"size": point_size, "opacity": 0.8, "line": {"width": 0}})
        
        st.plotly_chart(fig, config=get_plotly_config(fig_height, fig_width))
        
        st.markdown("#### Export Plot")
        render_download_buttons(fig, f"hotzones_{s_name}")

        st.divider()
        st.subheader("Zone driver genes")
        cols = st.columns(len(zones) if zones else 1)
        for i, z in enumerate(zones):
            key = f"Zone {z}"
            if key in driver_dict:
                cols[i%3].write(f"**{key}**")
                cols[i%3].dataframe(pd.DataFrame(driver_dict[key]).round(2), hide_index=True)


def run_umap_mode():
    col_controls, col_plot = st.columns([1, 3])
    with col_controls:
        view_mode = st.radio("View mode", ["Single sample", "Combined samples"])
        sample_name = st.selectbox("Sample", list(DATASETS.keys())) if view_mode == "Single sample" else None
        color_by = st.radio("Color by", ["Cluster", "Gene expression"] + (["Sample"] if view_mode == "Combined samples" else []))
        gene_symbol = st.selectbox("Gene symbol", GENE_CHOICES) if color_by == "Gene expression" else None
        point_size = st.slider("Point size", 1, 8, 3)
        fig_width = st.number_input("Width", 400, 3000, 1000, 100, key="umap_w")
        fig_height = st.number_input("Height", 400, 3000, 700, 100, key="umap_h")

    with col_plot:
        dfs = []
        target_samples = [sample_name] if sample_name else list(DATASETS.keys())
        for sname in target_samples:
            adata = DATASETS[sname]
            coords = get_umap_coords(sname)
            if coords is not None:
                d = pd.DataFrame({"UMAP1": coords[:, 0], "UMAP2": coords[:, 1], "sample": sname})
                if color_by == "Cluster": d["val"] = adata.obs["cluster"].astype(str).values
                elif color_by == "Gene expression":
                     _, expr = _get_gene_expr(adata, gene_symbol)
                     d["val"] = np.log1p(expr)
                else: d["val"] = sname
                dfs.append(d)
        
        if dfs:
            df = pd.concat(dfs, ignore_index=True)
            fig = px.scatter(
                df, x="UMAP1", y="UMAP2", color="val", symbol="sample" if len(dfs) > 1 else None,
                color_continuous_scale="Viridis" if color_by == "Gene expression" else None,
                title=f"UMAP colored by {color_by}"
            )
            fig.update_layout(autosize=False, width=int(fig_width), height=int(fig_height))
            fig.update_traces(marker={"size": point_size, "line": {"width": 0}})
            
            st.plotly_chart(fig, config=get_plotly_config(fig_height, fig_width))
            
            st.markdown("#### Export Plot")
            render_download_buttons(fig, "umap_plot")


def run_violin_mode():
    col_controls, col_plot = st.columns([1, 3])
    with col_controls:
        sample_name = st.selectbox("Sample", list(DATASETS.keys()))
        gene_symbol = st.selectbox("Gene symbol", GENE_CHOICES)
        plot_type = st.radio("Plot type", ["Violin", "Box", "Both"])
        show_points = st.checkbox("Show individual cells", value=False)
        fig_width = st.number_input("Width", 400, 3000, 1000, 100, key="vio_w")
        fig_height = st.number_input("Height", 400, 3000, 600, 100, key="vio_h")

    with col_plot:
        adata = DATASETS[sample_name]
        g, expr = _get_gene_expr(adata, gene_symbol)
        df = pd.DataFrame({"cluster": adata.obs["cluster"].astype(str), "expression": np.log1p(expr)})
        points_arg = "all" if show_points else False
        
        if plot_type == "Box":
            fig = px.box(df, x="cluster", y="expression", color="cluster", points=points_arg)
        else:
            fig = px.violin(df, x="cluster", y="expression", color="cluster", box=True, points=points_arg)

        fig.update_layout(autosize=False, width=int(fig_width), height=int(fig_height), title=f"{sample_name}: {g} expression", showlegend=False)
        
        if show_points:
            fig.update_traces(marker=dict(line=dict(width=0)))

        st.plotly_chart(fig, config=get_plotly_config(fig_height, fig_width))
        
        st.markdown("#### Export Plot")
        render_download_buttons(fig, f"violin_{g}")

        st.subheader("Stats")
        stats = df.groupby("cluster")["expression"].describe().round(2)
        st.dataframe(stats, use_container_width=True) 

if __name__ == "__main__":
    main()