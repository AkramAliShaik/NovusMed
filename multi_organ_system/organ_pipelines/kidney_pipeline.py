import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.explain import Explainer, GNNExplainer, ModelConfig
import nibabel as nib
import nrrd
import numpy as np
from skimage.segmentation import slic
import time

from shared_utils.graph_utils import build_rag_graph, generate_explanation_graph
from shared_utils.slice_selection import apply_vote_mi

class KidneyPathologyGNN(torch.nn.Module):
    def __init__(self, num_node_features=4, num_classes=4):
        super(KidneyPathologyGNN, self).__init__()
        self.conv1 = GCNConv(num_node_features, 32)
        self.conv2 = GCNConv(32, 64)
        self.conv3 = GCNConv(64, num_classes)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv3(x, edge_index)
        return F.log_softmax(x, dim=1)

def process_scan_to_graph(ct_path, mask_path):
    print("🫘 [Kidney] Isolating Dual Kidneys and Building Graph...")
    ct_data = nib.load(ct_path).get_fdata().astype(np.float32)
    monai_data, _ = nrrd.read(mask_path)
    
    RIGHT_KIDNEY_ID = 2
    LEFT_KIDNEY_ID = 3

    kidney_mask = ((monai_data == RIGHT_KIDNEY_ID) | (monai_data == LEFT_KIDNEY_ID)).astype(int)

    # Find bounding box
    z_idx, y_idx, x_idx = np.where(kidney_mask)
    if len(z_idx) == 0:
        raise ValueError("No kidneys (Labels 2 and 3) found in the provided mask.")
        
    z_min, z_max = z_idx.min(), z_idx.max()
    y_min, y_max = y_idx.min(), y_idx.max()
    x_min, x_max = x_idx.min(), x_idx.max()

    ct_cropped = ct_data[z_min:z_max+1, y_min:y_max+1, x_min:x_max+1]
    kidney_mask_cropped = kidney_mask[z_min:z_max+1, y_min:y_max+1, x_min:x_max+1]

    # Apply Kidney Windowing (-50 to 300 HU)
    ct_cropped = np.clip(ct_cropped, -50, 300)
    isolated_ct = ct_cropped * kidney_mask_cropped

    # 3D SLIC
    segments_3d = slic(isolated_ct, n_segments=2000, compactness=0.1,
                       spacing=(5.0, 0.888, 0.888), channel_axis=None, mask=kidney_mask_cropped)

    graph_data, node_mapping = build_rag_graph(
        segments_3d=segments_3d, 
        isolated_ct=isolated_ct, 
        gt_cropped=None, 
        is_healthy=False,
        include_size=False # Kidney uses 4 features
    )
    
    bbox = (z_min, z_max, y_min, y_max, x_min, x_max)
    
    return graph_data, isolated_ct, segments_3d, node_mapping, bbox

def execute_pipeline(ct_path, mask_path, model, device):
    """
    Executes the full pipeline for Kidney.
    """
    graph_data, isolated_ct, segments_3d, node_mapping, bbox = process_scan_to_graph(ct_path, mask_path)
    
    print("🫘 [Kidney] Running GNN model for segmentation...")
    with torch.no_grad():
        model.eval()
        graph_data = graph_data.to(device)
        out = model(graph_data.x, graph_data.edge_index)
        predictions = out.argmax(dim=1)
        
    # --- VOTE-MI Slice Selection ---
    tumor_pred_vol = np.zeros_like(segments_3d)
    for seg_id, py_idx in node_mapping.items():
        pred_class = predictions[py_idx].item()
        if pred_class in [2, 3]: # Tumor (2) and Cyst (3)
            tumor_pred_vol[segments_3d == seg_id] = pred_class
            
    best_z_slice, vlm_ct_input, vlm_path_mask = apply_vote_mi(
        tumor_pred_vol, 
        isolated_ct, 
        pathology_labels=[2, 3]
    )

    # Normalize slice for VLM
    ct_normalized = (vlm_ct_input - (-50)) / (300 - (-50))
    ct_normalized = np.clip(ct_normalized, 0, 1)
    
    slice_uint8 = (ct_normalized * 255).astype(np.uint8)
    slice_rotated = np.rot90(slice_uint8)
    
    # Base RGB Image
    base_rgb = np.stack([slice_rotated] * 3, axis=-1).astype(np.float32)
    
    # Color mapping for Kidney: 2: Red (Tumor), 3: Blue (Cyst)
    LABEL_COLORS = {
        2: (211, 47, 47), # Red
        3: (33, 150, 243) # Blue
    }
    alpha = 0.5
    overlay = base_rgb.copy()
    
    vlm_path_mask_rotated = np.rot90(vlm_path_mask)
    for label, color in LABEL_COLORS.items():
        mask = vlm_path_mask_rotated == label
        if mask.any():
            r, g, b = color
            overlay[mask, 0] = overlay[mask, 0] * (1 - alpha) + r * alpha
            overlay[mask, 1] = overlay[mask, 1] * (1 - alpha) + g * alpha
            overlay[mask, 2] = overlay[mask, 2] * (1 - alpha) + b * alpha
            
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    
    # --- GNN Explainer ---
    print("🫘 [Kidney] Running GNN Explainer...")
    explanations = []
    
    # Find pathological nodes (Tumor or Cyst)
    tumor_nodes_idx = torch.where((predictions == 2) | (predictions == 3))[0]
    
    class_map = {0: 'Background', 1: 'Healthy Kidney', 2: 'Kidney Tumor', 3: 'Kidney Cyst'}
    color_map_dict = {0: '#A0A0A0', 1: '#4CAF50', 2: '#D32F2F', 3: '#2196F3'}

    if tumor_nodes_idx.numel() > 0:
        gnnexplainer_algorithm = GNNExplainer(epochs=200, lr=0.01, edge_mask_type="object")
        model_config = ModelConfig(mode="multiclass_classification", task_level="node", return_type="log_probs")
        
        explainer = Explainer(
            model=model,
            algorithm=gnnexplainer_algorithm,
            explanation_type="model",
            model_config=model_config,
            edge_mask_type="object",
            node_mask_type="attributes"
        )
        
        # Attach labels to graph_data for plotting
        graph_data.y = predictions
        
        for node_idx in tumor_nodes_idx[:3]:
            try:
                explanation = explainer(graph_data.x, graph_data.edge_index, index=node_idx.item())
                
                label_int = predictions[node_idx].item()
                node_type_name = class_map.get(label_int, f"Class {label_int}")
                
                graph_fig = generate_explanation_graph(
                    explanation, graph_data, node_idx.item(), node_type_name, color_map_dict, class_map, threshold=0.1
                )
                
                explanations.append({
                    'node_idx': node_idx.item(),
                    'prediction': label_int,
                    'edge_mask': explanation.edge_mask,
                    'explanation': explanation,
                    'graph_fig': graph_fig
                })
            except Exception as e:
                print(f"Could not explain node {node_idx}: {e}")
                continue

    # --- Classification Summary ---
    node_counts = predictions.cpu().unique(return_counts=True)
    summary_lines = ["**GNN Classification Summary (by Supervoxel Count):**"]
    pathology_nodes = 0
    total_nodes = graph_data.num_nodes

    for label, count in zip(node_counts[0], node_counts[1]):
        label_int = label.item()
        count_int = count.item()
        class_name = class_map.get(label_int, f'Class {label_int}')
        percentage = (count_int / total_nodes) * 100
        summary_line = f"- {class_name:<20}: {count_int} nodes ({percentage:.2f}%)"
        summary_lines.append(summary_line)
        if label_int in [2, 3]:
            pathology_nodes += count_int
            
    summary_lines.append("---")
    summary_lines.append(f"**Total Pathological Nodes: {pathology_nodes} ({ (pathology_nodes / total_nodes) * 100:.2f}%)**")
    text_summary = "\n".join(summary_lines)

    return text_summary, overlay, explanations, pathology_nodes > 0
