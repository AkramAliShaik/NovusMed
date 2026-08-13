import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.explain import Explainer, GNNExplainer, ModelConfig
import nibabel as nib
import numpy as np
from skimage.segmentation import slic
import time

from shared_utils.graph_utils import build_rag_graph, generate_explanation_graph
from shared_utils.slice_selection import apply_vote_mi

class GCN(torch.nn.Module):
    def __init__(self, num_node_features=5, num_classes=5):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(num_node_features, 32)
        self.conv2 = GCNConv(32, 16)
        self.conv3 = GCNConv(16, num_classes)

        self.bn1 = torch.nn.BatchNorm1d(32)
        self.bn2 = torch.nn.BatchNorm1d(16)

    def forward(self, data):
        # Allow passing Data object or x, edge_index
        if hasattr(data, 'x'):
            x, edge_index = data.x, data.edge_index
        else:
            x, edge_index = data[0], data[1]

        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu(self.bn2(self.conv2(x, edge_index)))
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv3(x, edge_index)
        return F.log_softmax(x, dim=1)
    
    def forward_explainer(self, x, edge_index):
        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu(self.bn2(self.conv2(x, edge_index)))
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv3(x, edge_index)
        return x

class GCNWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, edge_index, **kwargs):
        return self.model.forward_explainer(x, edge_index)

def process_scan_to_graph(flair_path):
    print("🧠 [Brain] Processing NIfTI to Graph...")
    flair_img = nib.load(flair_path)
    flair_data = flair_img.get_fdata().astype(np.float32)

    eps = 1e-8
    flair_norm = (flair_data - flair_data.min()) / (flair_data.max() - flair_data.min() + eps)

    # Brain specific SLIC
    supervoxels = slic(
        flair_norm, n_segments=2000, compactness=0.1,
        start_label=1, channel_axis=None
    )
    
    graph_data, node_mapping = build_rag_graph(
        segments_3d=supervoxels, 
        isolated_ct=flair_norm, 
        gt_cropped=None, 
        is_healthy=False,
        include_size=True # Brain uses 5 features
    )
    
    return graph_data, flair_data, supervoxels, node_mapping

def execute_pipeline(flair_path, model, device):
    """
    Executes the full pipeline for Brain.
    """
    graph_data, flair_data_3d, supervoxels, node_mapping = process_scan_to_graph(flair_path)
    
    print("🧠 [Brain] Running GNN model for segmentation...")
    with torch.no_grad():
        model.eval()
        graph_data = graph_data.to(device)
        out = model(graph_data)
        predictions = out.argmax(dim=1)
        
    # --- VOTE-MI Slice Selection ---
    tumor_pred_vol = np.zeros_like(supervoxels)
    for seg_id, py_idx in node_mapping.items():
        pred_class = predictions[py_idx].item()
        if pred_class in [1, 2, 4]: # Brain tumor classes
            tumor_pred_vol[supervoxels == seg_id] = pred_class
            
    best_z_slice, vlm_ct_input, vlm_path_mask = apply_vote_mi(
        tumor_pred_vol, 
        flair_data_3d, 
        pathology_labels=[1, 2, 4]
    )

    # Normalize slice for VLM
    if vlm_ct_input.max() > vlm_ct_input.min():
        slice_norm = (vlm_ct_input - vlm_ct_input.min()) / (vlm_ct_input.max() - vlm_ct_input.min())
    else:
        slice_norm = vlm_ct_input
    slice_uint8 = (slice_norm * 255).astype(np.uint8)
    slice_rotated = np.rot90(slice_uint8)
    
    # Base RGB Image
    base_rgb = np.stack([slice_uint8] * 3, axis=-1).astype(np.float32)
    
    # Color mapping for Brain: 1: Red (Necrotic), 2: Yellow (Edema), 4: Orange (Enhancing)
    LABEL_COLORS = {
        1: (220, 50, 50),
        2: (255, 220, 0),
        4: (255, 140, 0)
    }
    alpha = 0.45
    overlay = base_rgb.copy()
    
    for label, color in LABEL_COLORS.items():
        mask = vlm_path_mask == label
        if mask.any():
            r, g, b = color
            overlay[mask, 0] = overlay[mask, 0] * (1 - alpha) + r * alpha
            overlay[mask, 1] = overlay[mask, 1] * (1 - alpha) + g * alpha
            overlay[mask, 2] = overlay[mask, 2] * (1 - alpha) + b * alpha
            
    overlay = np.rot90(np.clip(overlay, 0, 255).astype(np.uint8))
    
    # --- GNN Explainer ---
    print("🧠 [Brain] Running GNN Explainer...")
    explanations = []
    tumor_nodes_idx = torch.where((predictions == 1) | (predictions == 2) | (predictions == 4))[0]
    
    class_map = {0: 'Background/Healthy', 1: 'Necrotic Core', 2: 'Edema', 3: 'UNUSED', 4: 'Enhancing Tumor'}
    color_map_dict = {0: '#A0A0A0', 1: '#DC3232', 2: '#FFDC00', 4: '#FF8C00'}

    if tumor_nodes_idx.numel() > 0:
        model_for_explain = GCNWrapper(model).to(device)
        gnnexplainer_algorithm = GNNExplainer(epochs=50, lr=0.01, edge_mask_type="object")
        model_config = ModelConfig(mode="multiclass_classification", task_level="node", return_type="raw")
        
        explainer = Explainer(
            model=model_for_explain,
            algorithm=gnnexplainer_algorithm,
            explanation_type="phenomenon",
            model_config=model_config,
            edge_mask_type="object"
        )
        
        # Attach labels to graph_data for plotting
        graph_data.y = predictions
        
        for node_idx in tumor_nodes_idx[:3]:
            try:
                explanation = explainer(graph_data.x, graph_data.edge_index, index=node_idx.item(), target=predictions)
                
                label_int = predictions[node_idx].item()
                node_type_name = class_map.get(label_int, f"Class {label_int}")
                
                graph_fig = generate_explanation_graph(
                    explanation, graph_data, node_idx.item(), node_type_name, color_map_dict, class_map, threshold=0.3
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
    tumor_nodes = 0
    total_nodes = graph_data.num_nodes

    for label, count in zip(node_counts[0], node_counts[1]):
        label_int = label.item()
        count_int = count.item()
        class_name = class_map.get(label_int, f'Class {label_int}')
        percentage = (count_int / total_nodes) * 100
        summary_line = f"- {class_name:<20}: {count_int} nodes ({percentage:.2f}%)"
        summary_lines.append(summary_line)
        if label_int in [1, 2, 4]:
            tumor_nodes += count_int
            
    summary_lines.append("---")
    summary_lines.append(f"**Total Tumor Nodes (1, 2, 4): {tumor_nodes} ({ (tumor_nodes / total_nodes) * 100:.2f}%)**")
    text_summary = "\n".join(summary_lines)

    return text_summary, overlay, explanations, tumor_nodes > 0
