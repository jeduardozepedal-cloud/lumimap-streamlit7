import io, csv
import numpy as np
from PIL import Image
import streamlit as st

from streamlit_drawable_canvas import st_canvas
from lumimap import process_array

st.set_page_config(page_title="Lumimap — Big Legend", layout="wide")
st.title("Lumimap — Heatmap overlay with BIG scale bar & labels")

with st.sidebar:
    st.header("Options")
    mode = st.selectbox("Calibration Mode", ["Relative", "Absolute (scale)", "Absolute (ref patch)"])
    cmap = st.selectbox("Colormap", ["turbo","viridis","plasma","inferno","magma","cividis"])
    vmin = st.number_input("vmin (0 for auto)", value=0.0, step=1.0)
    vmax = st.number_input("vmax (0 for auto)", value=0.0, step=1.0)
    overlay_alpha = st.slider("Heatmap opacity", 0.0, 1.0, 0.6, 0.05)
    keep_original_in_ref = st.checkbox("Keep ORIGINAL visible inside reference rectangle", value=True)

    scale_val = None
    absolute = None
    ref_box = None
    if mode == "Absolute (scale)":
        scale_val = st.number_input("Scale (cd/m² per 1.0 Y)", value=200.0, step=10.0)
    elif mode == "Absolute (ref patch)":
        absolute = st.number_input("Reference luminance (cd/m²)", value=180.0, step=10.0)
        st.caption("Draw a rectangle directly on the ORIGINAL image (1:1 pixels).")

uploaded = st.file_uploader("Drop an image (PNG/JPG/TIFF/BMP)", type=["png","jpg","jpeg","tif","tiff","bmp"])

if uploaded:
    im = Image.open(uploaded).convert("RGB")
    rgb = np.asarray(im).astype(np.float32) / 255.0
    H, W = rgb.shape[0], rgb.shape[1]

    col1, col2 = st.columns([3,2])
    with col1:
        st.subheader("Reference Patch (draw rectangle)")
        canvas = st_canvas(
            fill_color="rgba(255, 165, 0, 0.2)",
            stroke_width=2,
            stroke_color="#FF6600",
            background_image=im,  # ORIGINAL image
            update_streamlit=True,
            height=H,
            width=W,
            drawing_mode="rect" if mode == "Absolute (ref patch)" else "transform",
            key="canvas_ref_box_biglegend",
        )

        ref_sel = None
        if canvas.json_data and "objects" in canvas.json_data:
            rects = [o for o in canvas.json_data["objects"] if o.get("type") == "rect"]
            if rects:
                r = rects[-1]
                left = r.get("left", 0)
                top = r.get("top", 0)
                width = (r.get("width", 0) or 0) * float(r.get("scaleX", 1))
                height = (r.get("height", 0) or 0) * float(r.get("scaleY", 1))
                x0 = max(0, int(round(left)))
                y0 = max(0, int(round(top)))
                x1 = min(W, int(round(left + width)))
                y1 = min(H, int(round(top + height)))
                if x1 > x0 and y1 > y0:
                    ref_sel = (x0, y0, x1, y1)

        if ref_sel and mode == "Absolute (ref patch)":
            ref_box = ref_sel
            st.caption(f"Selected patch: ({ref_box[0]}, {ref_box[1]}) → ({ref_box[2]}, {ref_box[3]}) [original pixels]")

    with col2:
        st.subheader("Heatmap, Overlay & Stats")
        _vmin = None if vmin == 0 else float(vmin)
        _vmax = None if vmax == 0 else float(vmax)

        absolute_arg = float(absolute) if (mode == "Absolute (ref patch)" and absolute is not None and ref_box is not None) else None
        scale_arg = float(scale_val) if (mode == "Absolute (scale)" and scale_val is not None) else None

        out_img, Y, units, used_vmin, used_vmax, ref_mean_rel = process_array(
            rgb,
            absolute=absolute_arg,
            ref_box=ref_box if mode == "Absolute (ref patch)" else None,
            scale=scale_arg,
            vmin=_vmin,
            vmax=_vmax,
            cmap=cmap,
            overlay_original=True,
            overlay_alpha=overlay_alpha,
            ref_cutout=keep_original_in_ref
        )

        st.image(out_img, caption=f"Range: [{used_vmin:.3f}, {used_vmax:.3f}] {units}")
        if (mode == "Absolute (ref patch)") and (ref_box is not None):
            st.caption(f"Ref patch relative Y mean (pre-scale): {ref_mean_rel:.6f}")

        st.write({
            "units": units,
            "min": float(Y.min()),
            "mean": float(Y.mean()),
            "median": float(np.median(Y)),
            "max": float(Y.max()),
            "p95": float(np.percentile(Y, 95)),
            "width": int(Y.shape[1]),
            "height": int(Y.shape[0])
        })

        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        st.download_button("Download heatmap PNG", data=buf.getvalue(), file_name="heatmap.png", mime="image/png")

        def csv_bytes(Y, downsample=4):
            Ys = Y[::downsample, ::downsample]
            out = io.StringIO()
            writer = csv.writer(out)
            for row in Ys:
                writer.writerow([f"{v:.6f}" for v in row])
            return out.getvalue().encode("utf-8")
        ds = st.number_input("CSV downsample", min_value=1, value=4, step=1)
        st.download_button("Download luminance CSV", data=csv_bytes(Y, ds), file_name="luminance.csv", mime="text/csv")
else:
    st.info("Upload an image to begin.")