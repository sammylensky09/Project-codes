import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=== GENERATING CUSTOM FLOWCHART FOR CHAPTER 3 ===")

# Create figure and axes
fig, ax = plt.subplots(figsize=(10, 7))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off') # Hide the grid and axes

# Define box aesthetic properties
box_style = "round,pad=0.8"
props = dict(boxstyle=box_style, facecolor='#e6f2ff', edgecolor='#004c99', linewidth=2.5)

# Define the coordinates (x, y) and text for each box
nodes = {
    'A': (5, 8.5, "Phase I: Data Acquisition\n(Polymer & Kinetic Datasets)"),
    'B': (5, 6.5, "Phase II: Feature Engineering\n(RDKit Topological Descriptors & Preprocessing)"),
    'C': (5, 4.5, "Phase III: Model Development\n(Extra Trees & Random Forest Regressors)"),
    'D': (2, 1.5, "Phase IV: Model Interpretability\n(Feature Importance Ranking)"),
    'E': (5, 1.5, "Phase IV: Multi-Target Prediction\n(Tg, Yield, & Mw)"),
    'F': (8, 1.5, "Phase IV: Process Optimization\n(Reactor Grid Search)")
}

# Function to draw arrows
def draw_arrow(start_x, start_y, end_x, end_y):
    ax.annotate('', 
                xy=(end_x, end_y), 
                xytext=(start_x, start_y),
                arrowprops=dict(arrowstyle="->, head_width=0.4, head_length=0.6", 
                                color='#004c99', lw=2.5, shrinkA=25, shrinkB=25))

# Draw the arrows between boxes
draw_arrow(5, 8.5, 5, 6.5) # A to B
draw_arrow(5, 6.5, 5, 4.5) # B to C
draw_arrow(5, 4.5, 2, 1.5) # C to D
draw_arrow(5, 4.5, 5, 1.5) # C to E
draw_arrow(5, 4.5, 8, 1.5) # C to F

# Draw the boxes and text
for key, (x, y, text) in nodes.items():
    ax.text(x, y, text, ha="center", va="center", size=11, weight='bold',
            bbox=props, color='black', linespacing=1.5)

# Add title and save
plt.title("Figure 3.1: Knowledge Discovery Pipeline for Polymer Prediction", 
          fontsize=14, weight='bold', color='#004c99', pad=10)
plt.tight_layout()

filename = 'Fig_3_1_Flowchart.png'
plt.savefig(filename, dpi=300, bbox_inches='tight')
plt.close()

print(f"SUCCESS! Flowchart saved as '{filename}' in your folder.")
