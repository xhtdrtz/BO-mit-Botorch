# Kombiniert 9 einzelne PNG-Plots zu einer 3x3 Figure

from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import re
import sys
from pathlib import Path
from config import output_dir

# ✅ IMPORT config
from config import OUTPUT_DIR

def combine_9_plots_to_3x3(input_dir=None, output_file='3d_contour_panels_3x3_combined.png'):
    if input_dir is None:
        input_dir = output_dir / 'contour_panels'

    # Verzeichnis mit den einzelnen Contour-PNGs
    input_path = Path(input_dir)

    # Suche genau nach den 9 Dateien vom Typ:
    # contour_row0_col0_Concentration Mediator_50.00.png
    png_files = list(input_path.glob('contour_row*.png'))

    if len(png_files) != 9:
        print(f"❌ Fehler: Gefunden {len(png_files)} PNG-Dateien, benötigt 9!")
        print(f"   Dateien in {input_path}:")
        for f in sorted(input_path.glob('*.png')):
            print(f"   - {f.name}")
        return

    print(f"✓ Gefunden 9 PNG-Dateien")

    # Sortiere nach row und col
    def sort_key(filepath):
        match = re.search(r'row(\d+)_col(\d+)', filepath.name)
        if match:
            row, col = int(match.group(1)), int(match.group(2))
            return (row, col)
        return (999, 999)

    png_files = sorted(png_files, key=sort_key)

    print("✓ Dateien in richtiger Reihenfolge sortiert:")
    for f in png_files:
        print(f"   {f.name}")

    # Bilder laden
    images = []
    for f in png_files:
        print(f"  Laden: {f.name}")
        img = Image.open(f)
        images.append(img)

    # ======================================================================
    # Größen normalisieren
    # ======================================================================

    widths = [img.width for img in images]
    heights = [img.height for img in images]

    max_width = max(widths)
    max_height = max(heights)

    print("\nBild-Größen normalisieren:")
    print(f"  Max Breite: {max_width}px, Max Höhe: {max_height}px")

    images_normalized = []
    for img in images:
        if img.width != max_width or img.height != max_height:
            img_resized = img.resize((max_width, max_height), Image.Resampling.LANCZOS)
            images_normalized.append(img_resized)
        else:
            images_normalized.append(img)

    # ======================================================================
    # 3x3 Figure erstellen
    # ======================================================================

    fig = plt.figure(figsize=(22, 18))

    fig.suptitle(
        'BoFire Model: 3D Parameter Space Analysis\n'
        'Prediction Contours (Unified Colorbar Scale)',
        fontsize=24,
        fontweight='bold',
        y=0.98
    )

    for idx, img in enumerate(images_normalized):
        ax = fig.add_subplot(3, 3, idx + 1)
        ax.imshow(img)
        ax.axis('off')

        row = idx // 3
        factor_names = ['Concentration Mediator', 'Amount Platinum', 'pH']
        ax.set_title(f'Row {row}: {factor_names[row]}',
                     fontsize=12, fontweight='bold', pad=5)

    # Gemeinsame Legende
    handles = [
        mpatches.Patch(color='white', label='Viridis Colorscale (Predictions) - UNIFIED'),
        mpatches.Patch(facecolor='none', edgecolor='red', linewidth=2,
                       label='Measured Data (X symbols)')
    ]

    fig.legend(
        handles=handles,
        loc='lower center',
        ncol=2,
        fontsize=14,
        bbox_to_anchor=(0.5, -0.01),
        frameon=True,
        fancybox=True,
        shadow=True
    )

    # Speichern im Parent-Verzeichnis von input_dir
    plt.tight_layout(rect=[0, 0.02, 1, 0.97])
    output_path = input_path.parent / output_file
    fig.savefig(str(output_path), dpi=200, bbox_inches='tight', pad_inches=0.3)
    plt.close()

    print("\n✓ 3x3 Combined Figure gespeichert:")
    print(f"  Datei: {output_path}")
    print(f"  Dateigröße: {output_path.stat().st_size / (1024*1024):.2f} MB")
    print("  DPI: 200 (hochauflösend)")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_dir = sys.argv[1]
    else:
        input_dir = None

    from config import output_dir
    print(f"📁 Input-Verzeichnis: {input_dir or (output_dir / 'contour_panels')}")
    combine_9_plots_to_3x3(input_dir)
