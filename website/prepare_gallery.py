"""Export the manually curated saved counterfactuals for the SCALE website.

This reads gallery_selection.json, checks source/output geometry, copies recorded
scores only after matching their exact image/manifest reference, and exports
unretouched, aspect-preserving WebP files. No inference is performed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shlex
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
DESTINATION = SITE / "assets/gallery"
REVIEW = ROOT / "artifacts/scale_gallery_review_20261128"
TITLES = {
    "normal_to_tumor": "Normal-to-tumor concept steering",
    "hpv_neg_to_hpv_pos": "HPV-negative to HPV-positive concepts",
    "hpv_pos_to_hpv_neg": "HPV-positive to HPV-negative concepts",
    "luad_to_lusc": "Lung adenocarcinoma to squamous concepts",
    "well_to_p4": "Well-formed glands to pattern 4 concepts",
    "well_to_p5": "Well-formed glands to pattern 5 concepts",
    "p4_to_p5": "Pattern 4 to pattern 5 concepts",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def edit_policy(manifest: dict) -> str | None:
    value = manifest.get("edit_policy")
    if not value:
        command = manifest.get("command", "")
        arguments = shlex.split(command) if isinstance(command, str) else command
        if "--edit-policy" in arguments:
            value = arguments[arguments.index("--edit-policy") + 1]
    if isinstance(value, str):
        try:
            return str(Path(value).relative_to(ROOT))
        except ValueError:
            return value
    return None


def verify_score(item: dict) -> None:
    score = item.get("score")
    if not score:
        return
    with (ROOT / score["dataSource"]).open() as handle:
        rows = list(csv.DictReader(handle))
    if item["scope"] == "whole-slide":
        matches = [row for row in rows if Path(row.get("manifest", "")).resolve() == (ROOT / item["manifest"]).resolve()]
        expected_keys = ("source_target_probability", "edited_target_probability")
    else:
        matches = [row for row in rows if (ROOT / row.get("generated_path", "")).resolve() == (ROOT / item["counterfactual"]).resolve()]
        expected_keys = ("source_lusc_probability", "edited_lusc_probability")
    assert len(matches) == 1, (item["id"], "ambiguous or missing score reference")
    row = matches[0]
    assert float(row[expected_keys[0]]) == score["source"]
    assert float(row[expected_keys[1]]) == score["edited"]
    assert 0 <= score["source"] <= 1 and 0 <= score["edited"] <= 1


def main() -> None:
    selection = json.loads((SITE / "gallery_selection.json").read_text())
    DESTINATION.mkdir(parents=True, exist_ok=True)
    REVIEW.mkdir(parents=True, exist_ok=True)
    examples = []
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    for index, item in enumerate(selection["examples"]):
        verify_score(item)
        manifest = json.loads((ROOT / item["manifest"]).read_text())
        source = ROOT / item["source"]
        generated = ROOT / item["counterfactual"]
        with Image.open(source) as image:
            source_dimensions = image.size
        with Image.open(generated) as image:
            assert image.size == source_dimensions, item["id"]
        if item["scope"] == "whole-slide":
            assert manifest["n_completed_windows"] == manifest["n_planned_windows"]
            source_canvas = [manifest["grid_meta"]["width"], manifest["grid_meta"]["height"]]
        else:
            source_canvas = list(source_dimensions)
        paths = {}
        provenance = {"manifest": item["manifest"], "regionId": item["regionId"], "policy": edit_policy(manifest), "sourceImage": item["source"], "counterfactualImage": item["counterfactual"], "sourceSha256": sha256(source), "counterfactualSha256": sha256(generated), "sourceDimensions": list(source_dimensions), "sourceCanvasDimensions": source_canvas, "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.", "exportedAssets": []}
        pair = Image.new("RGB", (640, 320), "#f6f7fb")
        for side, original_path in [("original", source), ("counterfactual", generated)]:
            path = DESTINATION / f"{item['id']}-{side}.webp"
            with Image.open(original_path) as image:
                image = image.convert("RGB")
                image.thumbnail((1100, 1100), Image.Resampling.LANCZOS)
                image.save(path, quality=88, method=5)
                paths[side] = "./" + str(path.relative_to(SITE))
                provenance["exportedAssets"].append({"path": paths[side], "sha256": sha256(path), "dimensions": list(image.size)})
                image.thumbnail((318, 318), Image.Resampling.LANCZOS)
                x = 0 if side == "original" else 322
                pair.paste(image, (x + (318 - image.width) // 2, (320 - image.height) // 2))
        thumb = DESTINATION / f"{item['id']}-pair.webp"
        pair.save(thumb, quality=86, method=5)
        paths["thumbnail"] = "./" + str(thumb.relative_to(SITE))
        provenance["exportedAssets"].append({"path": paths["thumbnail"], "sha256": sha256(thumb), "dimensions": [640, 320]})
        if item["scope"] == "whole-slide":
            description = "A saved whole-slide progressive edit, displayed as a downsampled overview. Local generation windows share a global canvas."
            evidence = "This exact slide/budget has a matching saved classifier record. The preview may expose grid or commit boundaries; inspect them before selecting a publication figure. This selected example is not an aggregate performance estimate."
        elif item.get("score"):
            description = "A saved lung subtype intervention on one tissue region, with recorded whole-slide scores after generated target-cell features were reinserted into the slide feature bag."
            evidence = "The displayed image is a region; the recorded probability is a whole-slide classifier response. It is not a regional classifier score or an unbiased performance estimate."
        else:
            description = "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries."
            evidence = "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review."
        score = dict(item["score"]) if item.get("score") else None
        if score and "pattern_5_solid_single_necrosis" in score["label"]:
            score["recordedLabel"] = score["label"]
            score["label"] = "P(pattern 5)"
        example = {"id": item["id"], "task": item["task"], "direction": item["direction"], "title": TITLES.get(item["direction"], item["direction"].replace("_", " ")), "scope": item["scope"], "slide": item["slide"], "displaySlide": item["slide"].split(".")[0], "description": description, "evidenceNote": evidence, "dimensions": list(source_dimensions), "fullCanvasDimensions": source_canvas, "selectedCellCount": item["cells"], "score": score, "provenance": provenance, "reviewCandidateId": item["candidateId"], **paths}
        if item.get("budget"):
            example["budget"] = item["budget"]
        examples.append(example)
        if (index + 1) % 10 == 0:
            print(f"Exported and verified {index + 1} examples", flush=True)
    assert len({item["id"] for item in examples}) == len(examples)
    data = {"version": selection["version"], "selectionMethod": selection["selectionMethod"], "counts": dict(Counter(item["scope"] for item in examples)), "examples": examples}
    serialized = json.dumps(data, indent=2, ensure_ascii=False)
    (SITE / "assets/gallery-data.json").write_text(serialized + "\n")
    (SITE / "assets/gallery-data.js").write_text("window.SCALE_GALLERY = " + serialized + ";\n")
    with (REVIEW / "selected_examples.csv").open("w", newline="") as handle:
        fields = ["id", "task", "direction", "scope", "slide", "selectedCellCount", "score_scope", "source_probability", "edited_probability", "source_image", "counterfactual_image", "manifest"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in examples:
            score = item.get("score") or {}
            writer.writerow({**{k: item[k] for k in fields if k in item}, "score_scope": score.get("scope", "qualitative"), "source_probability": score.get("source", ""), "edited_probability": score.get("edited", ""), "source_image": item["provenance"]["sourceImage"], "counterfactual_image": item["provenance"]["counterfactualImage"], "manifest": item["provenance"]["manifest"]})
    # Compact, task-grouped contact sheets for offline visual checking.
    for page, offset in enumerate(range(0, len(examples), 12), start=1):
        items = examples[offset:offset + 12]
        sheet = Image.new("RGB", (1440, 54 + math.ceil(len(items) / 3) * 300), "#f8f9fc")
        draw = ImageDraw.Draw(sheet)
        draw.text((16, 16), f"SCALE selected counterfactuals | review page {page} | original / edited", font=font, fill="#202333")
        for n, item in enumerate(items):
            x = (n % 3) * 480
            y = 54 + (n // 3) * 300
            draw.text((x + 12, y + 4), item["id"], font=font, fill="#513185")
            draw.text((x + 12, y + 27), item["displaySlide"][:48], font=small_font, fill="#5c5667")
            with Image.open(SITE / item["thumbnail"][2:]) as pair:
                pair.thumbnail((460, 230), Image.Resampling.LANCZOS)
                sheet.paste(pair, (x + 10, y + 52))
            score = item.get("score")
            label = f"{score['scope']}: {score['source']*100:.1f}% to {score['edited']*100:.1f}%" if score else "Qualitative | no classifier flip claimed"
            draw.text((x + 12, y + 283), label, font=small_font, fill="#5c5667")
        sheet.save(REVIEW / f"selected-contact-sheet-{page}.jpg", quality=92)
    (REVIEW / "README.md").write_text("# SCALE counterfactual review\n\n40 selected saved examples: 35 regions and 5 whole-slide previews.\n\nOpen website/review.html through the local server or GitHub Pages to compare full pairs and record Keep/Maybe/Skip decisions. Export review choices to share them.\n\nThe four selected-contact-sheet images are quick offline overviews. selected_examples.csv lists exact source paths and matching recorded scores where available. candidate_inventory.json preserves the broader search inventory and shortlist.\n\nSelection is preliminary visual curation, not independent pathology validation. Visible edit boundaries still require review.\n")
    print(f"Prepared {len(examples)} examples: {data['counts']}", flush=True)


if __name__ == "__main__":
    main()
