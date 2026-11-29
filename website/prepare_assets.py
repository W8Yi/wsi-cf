"""Rebuild the static site's images and example data from saved repo artifacts.

Run from any directory with a Python environment containing Pillow. Generation
and model inference are not run. Hosting the already exported site needs no Python.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SITE = Path(__file__).resolve().parent
REPO = SITE.parent
ASSETS = SITE / "assets"
HPV = Path("paper_example/showcase_smoothed28")
COAD = Path("paper_outputs/editing_setup_panels/coad_normal_tumor/normal_to_tumor__TCGA-AZ-6599_gx31_gy26")
SLIDE = Path("paper_example/sae_concept_wsi_overlay/slides/TCGA-FF-8047-01Z-00-DX1")


def read_json(path: Path):
    return json.loads((REPO / path).read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    provenance = []

    def export(name: str, source: Path, maximum: int = 1400) -> None:
        source_path = REPO / source
        target = ASSETS / name
        with Image.open(source_path) as image:
            original_size = image.size
            image = image.convert("RGB")
            image.thumbnail((maximum, maximum), Image.Resampling.LANCZOS)
            image.save(target, quality=88, method=6)
            exported_size = image.size
        provenance.append({
            "asset": f"assets/{name}",
            "source": str(source),
            "originalDimensions": original_size,
            "exportedDimensions": exported_size,
            "sourceSha256": digest(source_path),
            "assetSha256": digest(target),
            "processing": "RGB conversion, aspect-preserving Lanczos resize, WebP quality 88",
        })

    export("hpv-source.webp", HPV / "source_region_actual.png")
    export("hpv-counterfactual.webp", HPV / "generated_showcase.png")
    export("coad-source.webp", COAD / "source_global_8x8_raw.png")
    export("coad-counterfactual.webp", COAD / "counterfactual_global_8x8_raw.png")
    export("whole-slide.webp", SLIDE / "sample_thumbnail.png")
    export("concept-overlay.webp", SLIDE / "winner_concept_per_tile_overlay.png")

    # Use repo-relative source names; do not publish machine-specific absolute paths.
    with (REPO / HPV / "14_progressive_stage_prediction_trajectory.csv").open() as handle:
        stage_rows = list(csv.DictReader(handle))
    stages = []
    for row in stage_rows:
        index = int(row["stage"])
        source = HPV / "progressive_stage_canvases" / Path(row["image_path"]).name
        export(f"stage-{index}.webp", source, maximum=1000)
        stages.append({
            "step": index,
            "windowId": row["window_id"] or None,
            "image": f"./assets/stage-{index}.webp",
            "probHpvPositive": float(row["prob_hpv_pos"]),
            "probHpvNegative": float(row["prob_hpv_neg"]),
        })

    classifier = read_json(HPV / "classifier_eval.json")
    selection = read_json(HPV / "selection_progressive_edit_manifest.json")[0]
    coad = read_json(COAD / "panel_manifest.json")
    data = {
        "title": "SCALE: Towards Whole-Slide Counterfactual Explanations in Cancer Histopathology",
        "scope": "Selected saved regional examples, not aggregate or held-out performance estimates.",
        "cases": {
            "hpv": {
                "title": "Steering HPV-associated morphology",
                "description": "A concept-directed intervention changes the prediction of a regional HNSCC classifier from HPV-positive to HPV-negative.",
                "source": "./assets/hpv-source.webp",
                "counterfactual": "./assets/hpv-counterfactual.webp",
                "sourceAlt": "Original HNSCC tissue region",
                "counterfactualAlt": "Saved HPV-directed counterfactual of the HNSCC tissue region",
                "direction": "HPV-positive to HPV-negative",
                "selectedCells": [[cell["gx"], cell["gy"]] for cell in selection["target_cells"]],
                "scores": {
                    "sourceHpvPositive": classifier[0]["prob_hpv_pos"],
                    "counterfactualHpvPositive": classifier[1]["prob_hpv_pos"],
                    "scope": "regional classifier",
                },
                "policy": "configs/edit_policies/original28_flip.json",
                "caveat": "This is a historical regional showcase, not a whole-slide success rate or a held-out performance estimate.",
                "provenanceUrl": "https://github.com/W8Yi/wsi-cf/blob/main/paper_example/showcase_smoothed28/README.md",
            },
            "coad": {
                "title": "A localized normal-to-tumor intervention",
                "description": "A saved colorectal tissue example steers four central feature cells towards a tumor-associated concept, within a larger region of surrounding tissue.",
                "source": "./assets/coad-source.webp",
                "counterfactual": "./assets/coad-counterfactual.webp",
                "sourceAlt": "Original colorectal tissue region in the normal-to-tumor example",
                "counterfactualAlt": "Saved colorectal counterfactual after tumor-concept steering of four selected cells",
                "direction": "Normal to tumor-associated concept",
                "selectedCells": [[cell["gx"], cell["gy"]] for cell in coad["edited_center_cells"]],
                "scores": None,
                "policy": "configs/edit_policies/transition_ablation/09_full_window_regen_center_preserve_outer.json",
                "caveat": "A qualitative regional example. Classifier scores are not reported for this view; visual change alone does not establish a prediction flip or clinical validity.",
                "provenanceUrl": "./assets/provenance.json",
            },
        },
        "stages": stages,
        "dataSources": [str(HPV / "classifier_eval.json"), str(HPV / "selection_progressive_edit_manifest.json"), str(HPV / "14_progressive_stage_prediction_trajectory.csv"), str(COAD / "panel_manifest.json")],
    }
    assert len(stages) == 8 and len(data["cases"]["hpv"]["selectedCells"]) == 28
    assert len(data["cases"]["coad"]["selectedCells"]) == 4
    assert stages[0]["probHpvPositive"] == classifier[0]["prob_hpv_pos"]
    assert stages[-1]["probHpvPositive"] == classifier[1]["prob_hpv_pos"]
    serialized = json.dumps(data, indent=2, ensure_ascii=False)
    (ASSETS / "showcase-data.json").write_text(serialized + "\n")
    (ASSETS / "showcase-data.js").write_text("window.SCALE_SHOWCASE = " + serialized + ";\n")
    (ASSETS / "provenance.json").write_text(json.dumps({"note": "Images exported from saved project artifacts. No tissue generation or retouching was performed for this website.", "assets": provenance, "dataSources": data["dataSources"]}, indent=2) + "\n")

    # A social card assembled from the same unretouched scientific images.
    card = Image.new("RGB", (1200, 630), "#f6f7fb")
    draw = ImageDraw.Draw(card)
    font_dir = Path("/usr/share/fonts/truetype/dejavu")
    def font(size: int, serif: bool = False):
        path = font_dir / ("DejaVuSerif.ttf" if serif else "DejaVuSans.ttf")
        if not path.exists():
            return ImageFont.load_default(size=size)
        return ImageFont.truetype(str(path), size)
    draw.text((55, 75), "SCALE", font=font(98), fill="#202333")
    for i, line in enumerate(["Towards Whole-Slide", "Counterfactual Explanations", "in Cancer Histopathology"]):
        draw.text((59, 220 + i * 48), line, font=font(29, serif=True), fill="#202333")
    draw.rectangle((60, 423, 112, 426), fill="#6943a5")
    draw.text((60, 453), "From where to what if.", font=font(22), fill="#6943a5")
    draw.text((60, 560), "CONCEPT-GROUNDED COMPUTATIONAL PATHOLOGY", font=font(13), fill="#626575")
    with Image.open(ASSETS / "hpv-counterfactual.webp") as im:
        tissue = im.resize((550, 550), Image.Resampling.LANCZOS)
    with Image.open(ASSETS / "hpv-source.webp") as im:
        original = im.resize((550, 550), Image.Resampling.LANCZOS)
        tissue.paste(original.crop((0, 0, 275, 550)), (0, 0))
    card.paste(tissue, (620, 40))
    draw.line((895, 40, 895, 590), fill="white", width=2)
    card.save(ASSETS / "social-preview.jpg", quality=88, optimize=True)
    print(f"Exported {len(provenance)} images and verified 8 saved regional scores.")


if __name__ == "__main__":
    main()
