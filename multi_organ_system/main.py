import streamlit as st
import os

# Fix for Anaconda OpenMP library conflict (OMP Error #15)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import tempfile
import torch
import warnings
from datetime import datetime

# Import pipelines
from organ_pipelines.brain_pipeline import GCN, execute_pipeline as execute_brain
from organ_pipelines.liver_pipeline import LiverTumorGNN, execute_pipeline as execute_liver
from organ_pipelines.kidney_pipeline import KidneyPathologyGNN, execute_pipeline as execute_kidney

# Import utilities
from shared_utils.vlm_integration import call_ollama, convert_np_to_base64
from shared_utils.report_generator import generate_pdf_report

warnings.filterwarnings('ignore')

st.set_page_config(layout="wide", page_title="Multi-Organ AI Diagnostic System")

# ==========================================
# CONSTANTS & CONFIGURATIONS
# ==========================================
ORGAN_CONFIGS = {
    "Brain": {
        "icon": "🧠",
        "image_path": "d:/HP/downloadS/gnnmodelcode/icons8-brain-98.png",
        "description": "Upload a FLAIR MRI (.nii/.nii.gz) for Brain Tumor analysis.",
        "needs_mask": False,
        "model_file": "brain_gnn_model.pth",
        "class_map": {0: 'Background/Healthy', 1: 'Necrotic Core', 2: 'Edema', 3: 'UNUSED', 4: 'Enhancing Tumor'},
        "tumor_labels": {1: 'Necrotic Core', 2: 'Edema', 4: 'Enhancing Tumor'},
        "severity_map": {1: 'High', 2: 'Moderate', 4: 'High'},
        "color_map": {1: '#DC3232', 2: '#FFDC00', 4: '#FF8C00'} # Hex strings
    },
    "Liver": {
        "icon": "🫀",
        "image_path": "d:/HP/downloadS/gnnmodelcode/icons8-liver-64.png",
        "description": "Upload a CT Scan and a MONAI Multi-Organ Mask for Liver Tumor analysis.",
        "needs_mask": True,
        "model_file": "liver_gnn_model.pth",
        "class_map": {0: 'Background', 1: 'Healthy Liver', 2: 'Liver Tumor', 3: 'Unused'},
        "tumor_labels": {2: 'Liver Tumor'},
        "severity_map": {2: 'High'},
        "color_map": {2: '#D32F2F'}
    },
    "Kidney": {
        "icon": "🫘",
        "image_path": "d:/HP/downloadS/gnnmodelcode/icons8-kidney-64.png",
        "description": "Upload a CT Scan and a MONAI Multi-Organ Mask for Dual-Kidney Pathology analysis.",
        "needs_mask": True,
        "model_file": "kidney_gnn_model.pth",
        "class_map": {0: 'Background', 1: 'Healthy Kidney', 2: 'Kidney Tumor', 3: 'Kidney Cyst'},
        "tumor_labels": {2: 'Kidney Tumor', 3: 'Kidney Cyst'},
        "severity_map": {2: 'High', 3: 'Low'},
        "color_map": {2: '#D32F2F', 3: '#2196F3'}
    }
}

# ==========================================
# HELPERS
# ==========================================
@st.cache_resource
def load_model_cached(organ, model_path):
    """Cached model loading for Streamlit"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if not os.path.exists(model_path):
        st.error(f"Model file not found! Please ensure '{model_path}' exists in the 'models/' directory.")
        return None, None

    if organ == "Brain":
        model = GCN(num_node_features=5, num_classes=5).to(device)
    elif organ == "Liver":
        model = LiverTumorGNN(num_node_features=4, num_classes=4).to(device)
    elif organ == "Kidney":
        model = KidneyPathologyGNN(num_node_features=4, num_classes=4).to(device)
    else:
        return None, None
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
    except Exception as e:
        st.error(f"Error loading model weights: {e}")
        return None, None
        
    model.eval()
    return model, device

def save_uploaded_file(uploaded_file):
    if uploaded_file is None:
        return None
    file_extension = ".nii.gz" if uploaded_file.name.endswith(".nii.gz") else ".nii"
    if uploaded_file.name.endswith(".nrrd"):
        file_extension = ".nrrd"
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp:
        tmp.write(uploaded_file.getvalue())
        return tmp.name

# ==========================================
# UI LAYOUT
# ==========================================
st.title("Multi-Organ AI Diagnostic System")
st.markdown("Automated segmentation, explainability, and VLM-based reporting using PyTorch Geometric and Ollama LLaVA.")

# Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = []
if "gnn_results" not in st.session_state:
    st.session_state.gnn_results = None
if "current_organ" not in st.session_state:
    st.session_state.current_organ = None

import base64
def get_image_as_base64(path):
    with open(path, "rb") as f:
        data = f.read()
    return f"data:image/png;base64,{base64.b64encode(data).decode()}"

# Organ Selection Screen
if st.session_state.current_organ is None:
    st.markdown("### Select an Organ to Analyze")
    st.write("Click on an organ card below to open its diagnostic interface.")
    
    try:
        from st_clickable_images import clickable_images
        
        images = [
            get_image_as_base64(ORGAN_CONFIGS["Brain"]["image_path"]),
            get_image_as_base64(ORGAN_CONFIGS["Liver"]["image_path"]),
            get_image_as_base64(ORGAN_CONFIGS["Kidney"]["image_path"])
        ]
        
        # We wrap the clickable images in a custom styled div
        clicked = clickable_images(
            images,
            titles=["Brain", "Liver", "Kidney"],
            div_style={"display": "flex", "justify-content": "center", "gap": "40px", "flex-wrap": "wrap", "margin-top": "20px", "margin-bottom": "20px"},
            img_style={
                "cursor": "pointer", 
                "width": "180px", 
                "height": "180px", 
                "object-fit": "contain", 
                "padding": "25px",
                "border-radius": "15px", 
                "box-shadow": "0 4px 6px rgba(0,0,0,0.1)",
                "transition": "all 0.3s ease-in-out",
                "border": "2px solid #e0e0e0"
            },
        )
        
        # Inject custom CSS for the hover effect
        st.markdown('''
        <style>
        div[style*="display: flex;"] img:hover {
            transform: translateY(-8px) !important;
            box-shadow: 0 12px 20px rgba(0,0,0,0.15) !important;
            border-color: #4CAF50 !important;
            background-color: #f8fcf8 !important;
        }
        </style>
        ''', unsafe_allow_html=True)
        
        if clicked > -1:
            organ_names = ["Brain", "Liver", "Kidney"]
            st.session_state.current_organ = organ_names[clicked]
            st.session_state.gnn_results = None
            st.session_state.messages = []
            st.rerun()
            
    except ImportError:
        st.warning("⏳ Installing UI components... Please approve the pip install command, and this will turn into interactive cards!")
        cols = st.columns(3)
        for idx, organ_name in enumerate(["Brain", "Liver", "Kidney"]):
            with cols[idx]:
                st.image(ORGAN_CONFIGS[organ_name]["image_path"], width=100)
                if st.button(f"Select {organ_name}", use_container_width=True):
                    st.session_state.current_organ = organ_name
                    st.session_state.gnn_results = None
                    st.session_state.messages = []
                    st.rerun()

    st.stop() # Halt execution here until an organ is selected

selected_organ = st.session_state.current_organ

# Back Button
if st.button("🔙 Back to Organ Selection"):
    st.session_state.current_organ = None
    st.session_state.gnn_results = None
    st.session_state.messages = []
    st.rerun()

config = ORGAN_CONFIGS[selected_organ]
st.info(f"{config['icon']} {config['description']}")

model_path = os.path.join("models", config["model_file"])

# Load Model Early
model, device = load_model_cached(selected_organ, model_path)

col1, col2 = st.columns([1, 1])

with col1:
    st.header("1. Data Upload & GNN Analysis")
    
    scan_file = st.file_uploader(f"Upload {selected_organ} Scan (.nii / .nii.gz)", type=["nii", "nii.gz"], key=f"{selected_organ}_scan")
    mask_file = None
    if config["needs_mask"]:
        mask_file = st.file_uploader("Upload MONAI Multi-Organ Mask (.nrrd)", type=["nrrd"], key=f"{selected_organ}_mask")

    can_analyze = scan_file is not None and (not config["needs_mask"] or mask_file is not None)
    
    if can_analyze and st.button("Run Pipeline"):
        if model is None:
            st.error(f"Cannot run pipeline: {selected_organ} model not loaded.")
        else:
            scan_path = save_uploaded_file(scan_file)
            mask_path = save_uploaded_file(mask_file) if mask_file else None
            
            try:
                with st.spinner(f"Running {selected_organ} Pipeline..."):
                    if selected_organ == "Brain":
                        text_summary, overlay, explanations, has_pathology = execute_brain(scan_path, model, device)
                    elif selected_organ == "Liver":
                        text_summary, overlay, explanations, has_pathology = execute_liver(scan_path, mask_path, model, device)
                    elif selected_organ == "Kidney":
                        text_summary, overlay, explanations, has_pathology = execute_kidney(scan_path, mask_path, model, device)
                
                st.success("Pipeline Analysis Complete!")
                image_b64 = convert_np_to_base64(overlay)
                
                st.session_state.gnn_results = {
                    "summary": text_summary,
                    "image_np": overlay,
                    "image_b64": image_b64,
                    "explanations": explanations,
                    "has_pathology": has_pathology,
                    "scan_filename": scan_file.name
                }
                st.session_state.messages = [] # Reset chat for new scan
                
            except Exception as e:
                st.error(f"Error during execution: {e}")
                
            finally:
                if scan_path and os.path.exists(scan_path):
                    os.unlink(scan_path)
                if mask_path and os.path.exists(mask_path):
                    os.unlink(mask_path)

    # Display Results
    if st.session_state.gnn_results:
        results = st.session_state.gnn_results
        st.subheader("Analysis Results")
        
        st.image(results["image_np"], caption=f"VOTE-MI Selected 2D Slice — GNN Overlay", use_column_width=True)
        
        with st.expander("Show GNN Summary"):
            st.markdown(results["summary"])
            
        with st.expander("Show GNN Explainer Results"):
            if results["explanations"]:
                for exp in results["explanations"]:
                    st.write(f"**Node {exp['node_idx']} (Predicted Class: {exp['prediction']})**")
                    st.write(f"Important edges (>0.3 for Brain, >0.1 for Liver/Kidney): {(exp['edge_mask'] > 0.1).sum().item()}")
                    if 'graph_fig' in exp and exp['graph_fig'] is not None:
                        st.pyplot(exp['graph_fig'])
                    st.write("---")
            else:
                st.write("No explanations generated (no pathological nodes found).")

        # --- PDF Report ---
        if results.get("has_pathology", False):
            st.subheader("📄 Medical Report")
            st.info("Pathology detected. You can generate a PDF diagnostic report below.")
            if st.button("Generate PDF Report"):
                with st.spinner("Building report..."):
                    from reportlab.lib import colors as rl_colors
                    # Helper to parse hex string to reportlab color
                    parsed_color_map = {}
                    for k, v in config["color_map"].items():
                        parsed_color_map[k] = rl_colors.HexColor(v)
                        
                    pdf_bytes = generate_pdf_report(
                        organ_name=selected_organ,
                        summary=results["summary"],
                        explanations=results["explanations"],
                        image_np=results["image_np"],
                        scan_filename=results.get("scan_filename", "Unknown"),
                        class_map=config["class_map"],
                        tumor_labels=config["tumor_labels"],
                        severity_map=config["severity_map"],
                        color_map=parsed_color_map
                    )
                report_filename = f"{selected_organ}_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=pdf_bytes,
                    file_name=report_filename,
                    mime="application/pdf"
                )

with col2:
    st.header("2. LLaVA Chat Assistant")
    
    if not st.session_state.gnn_results:
        st.info("Please upload and analyze a scan in Step 1 to activate chat.")
    else:
        st.info("Ollama (LLaVA) must be running locally.")
        
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if prompt := st.chat_input(f"Ask about this {selected_organ} scan..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("LLaVA is thinking..."):
                    results = st.session_state.gnn_results
                    response = call_ollama(
                        prompt,
                        results["image_b64"],
                        results["summary"],
                        organ_context=selected_organ
                    )
                    st.markdown(response)
            
            st.session_state.messages.append({"role": "assistant", "content": response})
