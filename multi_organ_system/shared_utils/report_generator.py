import io
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, Image as RLImage
from PIL import Image

def generate_pdf_report(organ_name, summary, explanations, image_np, scan_filename="Unknown", class_map=None, tumor_labels=None, severity_map=None, color_map=None):
    """
    Generates a medical-style PDF report for a diagnosed tumor scan.
    Returns the PDF as bytes.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('Title', parent=styles['Title'], fontSize=20, textColor=colors.HexColor('#1a3c5e'), spaceAfter=6)
    subtitle_style = ParagraphStyle('Subtitle', parent=styles['Normal'], fontSize=11, textColor=colors.HexColor('#4a4a4a'), spaceAfter=4)
    section_style = ParagraphStyle('Section', parent=styles['Heading2'], fontSize=13, textColor=colors.HexColor('#1a3c5e'), spaceBefore=14, spaceAfter=6, borderPad=2)
    body_style = ParagraphStyle('Body', parent=styles['Normal'], fontSize=10, leading=14, spaceAfter=4)
    warning_style = ParagraphStyle('Warning', parent=styles['Normal'], fontSize=9, textColor=colors.HexColor('#7a0000'), leading=12)

    story = []

    # --- Header ---
    story.append(Paragraph(f"🧠 Neuro-Insight GNN Analysis Report: {organ_name}", title_style))
    story.append(Paragraph(f"Automated {organ_name} Pathology Segmentation via Graph Neural Network", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#1a3c5e'), spaceAfter=10))

    # --- Report Metadata ---
    report_date = datetime.now().strftime("%B %d, %Y  %H:%M")
    meta_data = [
        ["Report Date:", report_date, "Scan File:", scan_filename],
        ["Analysis Model:", "GCN (Multi-layer)", "Explainability:", "GNNExplainer"],
        ["Modality:", "3D Medical Scan", "Report Status:", "AUTOMATED — NOT FOR CLINICAL USE"],
    ]
    meta_table = Table(meta_data, colWidths=[3.5*cm, 6*cm, 3.5*cm, 6*cm])
    meta_table.setStyle(TableStyle([
        ('FONTNAME', (0,0), (-1,-1), 'Helvetica'),
        ('FONTNAME', (0,0), (0,-1), 'Helvetica-Bold'),
        ('FONTNAME', (2,0), (2,-1), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,-1), 9),
        ('TEXTCOLOR', (3,2), (3,2), colors.HexColor('#7a0000')),
        ('FONTNAME', (3,2), (3,2), 'Helvetica-Bold'),
        ('ROWBACKGROUNDS', (0,0), (-1,-1), [colors.HexColor('#f0f4f8'), colors.white]),
        ('GRID', (0,0), (-1,-1), 0.3, colors.HexColor('#cccccc')),
        ('PADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 0.4*cm))

    # --- MRI Slice with overlay ---
    story.append(Paragraph("Representative Slice — GNN Segmentation Overlay (VOTE-MI Selected)", section_style))
    
    # Generate colour key text
    if tumor_labels and color_map:
        color_key_parts = []
        for k, v in tumor_labels.items():
            color_hex = color_map.get(k, colors.black).hexval() if hasattr(color_map.get(k), 'hexval') else color_map.get(k)
            # Simplistic mapping of known hex to readable color names for the text description
            color_name = "Colored"
            if "red" in str(color_hex).lower() or color_hex == '#8b0000' or color_hex == '#cc0000' or color_hex == '#d32f2f': color_name = "Red"
            if "blue" in str(color_hex).lower() or color_hex == '#2196f3': color_name = "Blue"
            if "yellow" in str(color_hex).lower() or color_hex == '#b8860b' or color_hex == '#ffd700': color_name = "Yellow/Gold"
            color_key_parts.append(f"• {color_name} = {v}")
        story.append(Paragraph("Colour key: " + "  ".join(color_key_parts), body_style))

    try:
        img_pil = Image.fromarray(image_np)
        if img_pil.mode != 'RGB':
            img_pil = img_pil.convert('RGB')
        img_buffer = io.BytesIO()
        img_pil.save(img_buffer, format='PNG')
        img_buffer.seek(0)
        rl_img = RLImage(img_buffer, width=7*cm, height=7*cm)
        img_table = Table([[rl_img]], colWidths=[17*cm])
        img_table.setStyle(TableStyle([
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#aaaaaa')),
            ('PADDING', (0,0), (-1,-1), 6),
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f8f8f8')),
        ]))
        story.append(img_table)
    except Exception:
        story.append(Paragraph("[Image could not be embedded]", body_style))
    story.append(Spacer(1, 0.3*cm))

    # --- Classification Summary ---
    story.append(Paragraph("GNN Segmentation Classification Summary", section_style))
    story.append(Paragraph(
        "The GNN model classified each supervoxel node in the 3D scan into one of the following tissue categories:",
        body_style
    ))

    # Parse summary lines for counts
    summary_rows = [['Tissue Class', 'Node Count', 'Percentage', 'Clinical Significance']]
    if class_map and tumor_labels and severity_map:
        for line in summary.split('\n'):
            for label_int, label_name in class_map.items():
                if label_name in line or (label_int == 3 and 'UNUSED' in line.upper()):
                    parts = line.replace('-', '').strip().split(':')
                    if len(parts) == 2:
                        right = parts[1].strip()
                        significance = severity_map.get(label_int, 'N/A') if label_int in tumor_labels else 'Normal'
                        summary_rows.append([label_name, right, '', significance])

    # Fallback: parse directly from summary text
    if len(summary_rows) == 1:
        for line in summary.split('\n'):
            if ':' in line and 'nodes' in line:
                summary_rows.append([line.strip(), '', '', ''])

    cls_table = Table(summary_rows, colWidths=[5.5*cm, 4*cm, 3.5*cm, 4*cm])
    cls_table_style = [
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1a3c5e')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,-1), 9),
        ('GRID', (0,0), (-1,-1), 0.3, colors.HexColor('#cccccc')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f0f4f8')]),
        ('PADDING', (0,0), (-1,-1), 5),
        ('ALIGN', (1,0), (-1,-1), 'CENTER'),
    ]
    if tumor_labels and color_map:
        for i, row in enumerate(summary_rows[1:], start=1):
            for label_int, label_name in tumor_labels.items():
                if label_name == row[0] and label_int in color_map:
                    cls_table_style.append(('TEXTCOLOR', (0,i), (0,i), color_map[label_int]))
                    cls_table_style.append(('FONTNAME', (0,i), (0,i), 'Helvetica-Bold'))
                    
    cls_table.setStyle(TableStyle(cls_table_style))
    story.append(cls_table)
    story.append(Spacer(1, 0.3*cm))

    # --- Full Summary Text ---
    story.append(Paragraph("Raw Classification Output", section_style))
    for line in summary.split('\n'):
        clean = line.replace('**', '').strip()
        if clean:
            story.append(Paragraph(clean, body_style))
    story.append(Spacer(1, 0.3*cm))

    # --- GNNExplainer Findings ---
    if explanations:
        story.append(Paragraph("GNNExplainer Node-Level Findings", section_style))
        story.append(Paragraph(
            "The following pathological nodes were selected for explainability analysis. "
            "Edge importance scores indicate which graph connections most influenced the classification.",
            body_style
        ))
        exp_rows = [['Node Index', 'Predicted Class', 'Mean Edge Importance', 'Max Edge Importance', 'Important Edges (>0.3)']]
        for exp in explanations:
            label_int = exp['prediction']
            class_name = class_map.get(label_int, f'Class {label_int}') if class_map else f'Class {label_int}'
            exp_rows.append([
                str(exp['node_idx']),
                class_name,
                f"{exp['edge_mask'].mean():.4f}",
                f"{exp['edge_mask'].max():.4f}",
                str((exp['edge_mask'] > 0.3).sum().item())
            ])
        exp_table = Table(exp_rows, colWidths=[2.5*cm, 4*cm, 3.5*cm, 3.5*cm, 3.5*cm])
        exp_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1a3c5e')),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE', (0,0), (-1,-1), 9),
            ('GRID', (0,0), (-1,-1), 0.3, colors.HexColor('#cccccc')),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f0f4f8')]),
            ('PADDING', (0,0), (-1,-1), 5),
            ('ALIGN', (2,0), (-1,-1), 'CENTER'),
        ]))
        story.append(exp_table)
        story.append(Spacer(1, 0.3*cm))

        # --- GNNExplainer Graph Diagrams ---
        story.append(Paragraph("GNNExplainer Subgraph Visualizations", section_style))
        story.append(Paragraph(
            "Each graph below shows the local subgraph around an explained target node. "
            "Node colors represent predicted tissue class. Edge thickness represents importance score.",
            body_style
        ))
        for exp in explanations:
            if 'graph_fig' in exp and exp['graph_fig'] is not None:
                try:
                    # Save matplotlib figure to bytes
                    fig_buffer = io.BytesIO()
                    exp['graph_fig'].savefig(fig_buffer, format='PNG', dpi=100, bbox_inches='tight')
                    fig_buffer.seek(0)
                    
                    label_int = exp['prediction']
                    class_name = class_map.get(label_int, f'Class {label_int}') if class_map else f'Class {label_int}'
                    
                    story.append(Paragraph(
                        f"Node {exp['node_idx']} — Predicted: {class_name}",
                        body_style
                    ))
                    
                    rl_fig = RLImage(fig_buffer, width=12*cm, height=12*cm)
                    fig_table = Table([[rl_fig]], colWidths=[17*cm])
                    fig_table.setStyle(TableStyle([
                        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#aaaaaa')),
                        ('PADDING', (0,0), (-1,-1), 6),
                        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f8f8f8')),
                    ]))
                    story.append(fig_table)
                    story.append(Spacer(1, 0.3*cm))
                except Exception:
                    story.append(Paragraph(f"[Graph for node {exp['node_idx']} could not be embedded]", body_style))

    # --- Disclaimer ---
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#aaaaaa'), spaceBefore=10, spaceAfter=6))
    story.append(Paragraph(
        "⚠ DISCLAIMER: This report is generated by an automated AI/GNN system and is intended solely for "
        "research and educational purposes. It must NOT be used for clinical diagnosis, treatment planning, "
        "or any medical decision-making. Always consult a qualified radiologist or medical professional.",
        warning_style
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()
