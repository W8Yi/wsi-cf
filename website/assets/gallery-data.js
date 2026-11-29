window.SCALE_GALLERY = {
  "version": "scale-gallery-20261128-v1",
  "selectionMethod": "Saved output availability, source/generated geometry agreement, tissue and marker-artifact screening, then manual inspection of task-level contact sheets. Diversity across slides and directions was preferred. This is a visual shortlist, not an independent pathology review or performance sample.",
  "counts": {
    "region": 35,
    "whole-slide": 5
  },
  "examples": [
    {
      "id": "lung-luad-to-lusc-01",
      "task": "LUNG",
      "direction": "luad_to_lusc",
      "title": "Lung adenocarcinoma to squamous concepts",
      "scope": "region",
      "slide": "TCGA-44-7672-01Z-00-DX1",
      "displaySlide": "TCGA-44-7672-01Z-00-DX1",
      "description": "A saved lung subtype intervention on one tissue region, with recorded whole-slide scores after generated target-cell features were reinserted into the slide feature bag.",
      "evidenceNote": "The displayed image is a region; the recorded probability is a whole-slide classifier response. It is not a regional classifier score or an unbiased performance estimate.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 64,
      "score": {
        "label": "P(LUSC)",
        "source": 1.8141925465897657e-05,
        "edited": 0.9993568062782288,
        "scope": "Whole-slide classifier",
        "dataSource": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/prediction_shift_by_run.csv",
        "cellCount": 64,
        "note": "Whole-slide score after replacing generated target-cell features; displayed tissue is one edited region."
      },
      "provenance": {
        "manifest": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/generated/cells_64/TCGA-44-7672-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_123__gy_13__to_lusc_concepts__cells_64/run_manifest.json",
        "regionId": "TCGA-44-7672-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_123__gy_13",
        "policy": "configs/edit_policies/showcase_best.json",
        "sourceImage": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/generated/cells_64/TCGA-44-7672-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_123__gy_13__to_lusc_concepts__cells_64/source_region_actual.png",
        "counterfactualImage": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/generated/cells_64/TCGA-44-7672-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_123__gy_13__to_lusc_concepts__cells_64/generated.png",
        "sourceSha256": "e163582b117fc24ddbba972647cd35fe88d09d2c8d791c00de8b807495cafa52",
        "counterfactualSha256": "a375bca7558451c969749e47a21e3a89e4d6a18ef2ccc24395302c674c83da94",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/lung-luad-to-lusc-01-original.webp",
            "sha256": "8a29dae7c76f4e7ab5be087d13a1d61ba4f723a4c7cd81171e96f4a571fcd668",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/lung-luad-to-lusc-01-counterfactual.webp",
            "sha256": "59caa7a6deb5b12eafd5243fb68e67163a435fcdb952e2cebc6b9da85bec4739",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/lung-luad-to-lusc-01-pair.webp",
            "sha256": "b411b063fc8e96886ef509d4274dad29c49b43b5e42b2119b7b4adb7bbb79114",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "LUNG_luad_to_lusc-01",
      "original": "./assets/gallery/lung-luad-to-lusc-01-original.webp",
      "counterfactual": "./assets/gallery/lung-luad-to-lusc-01-counterfactual.webp",
      "thumbnail": "./assets/gallery/lung-luad-to-lusc-01-pair.webp"
    },
    {
      "id": "coad-normal-to-tumor-01",
      "task": "COAD",
      "direction": "normal_to_tumor",
      "title": "Normal-to-tumor concept steering",
      "scope": "region",
      "slide": "TCGA-AZ-6599-11A-01-TS1",
      "displaySlide": "TCGA-AZ-6599-11A-01-TS1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/coad_normal_tumor/normal_to_tumor/TCGA-AZ-6599-11A-01-TS1__normal_to_tumor__mag_20p0__gx_31__gy_26__to_tumor_concepts__top32/run_manifest.json",
        "regionId": "TCGA-AZ-6599-11A-01-TS1__normal_to_tumor__mag_20p0__gx_31__gy_26",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/coad_normal_tumor/normal_to_tumor/TCGA-AZ-6599-11A-01-TS1__normal_to_tumor__mag_20p0__gx_31__gy_26__to_tumor_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/coad_normal_tumor/normal_to_tumor/TCGA-AZ-6599-11A-01-TS1__normal_to_tumor__mag_20p0__gx_31__gy_26__to_tumor_concepts__top32/generated.png",
        "sourceSha256": "3c8824e454d61e7aa5e90a54d5e95298976d75b3793019025c53172441537b40",
        "counterfactualSha256": "9669b8cc786775ca74b2ab4ee363b0300620a21c8e2c530fc409d57209120050",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/coad-normal-to-tumor-01-original.webp",
            "sha256": "5afdcce2ba5239cd986f249ddbcc2477acd5f0bd14133b2a687b43b2612812ba",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/coad-normal-to-tumor-01-counterfactual.webp",
            "sha256": "8c74d1ec28afbde3849f2a1acc597d357b701e52c27b94560291aedf32308a81",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/coad-normal-to-tumor-01-pair.webp",
            "sha256": "b85f66b8010b320cc50388f689e3f6f33def16281d9022950f56cd045727ff1a",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "COAD_normal_to_tumor-01",
      "original": "./assets/gallery/coad-normal-to-tumor-01-original.webp",
      "counterfactual": "./assets/gallery/coad-normal-to-tumor-01-counterfactual.webp",
      "thumbnail": "./assets/gallery/coad-normal-to-tumor-01-pair.webp"
    },
    {
      "id": "hnscc-hpv-neg-to-hpv-pos-06",
      "task": "HNSCC",
      "direction": "hpv_neg_to_hpv_pos",
      "title": "HPV-negative to HPV-positive concepts",
      "scope": "region",
      "slide": "TCGA-CV-6934",
      "displaySlide": "TCGA-CV-6934",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/hnscc_hpv/hpv_neg_to_hpv_pos/TCGA-CV-6934__pathaware2048__mag_20p0__gx_88__gy_48__to_hpv_pos_concepts__top32/run_manifest.json",
        "regionId": "TCGA-CV-6934__pathaware2048__mag_20p0__gx_88__gy_48",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/hnscc_hpv/hpv_neg_to_hpv_pos/TCGA-CV-6934__pathaware2048__mag_20p0__gx_88__gy_48__to_hpv_pos_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/hnscc_hpv/hpv_neg_to_hpv_pos/TCGA-CV-6934__pathaware2048__mag_20p0__gx_88__gy_48__to_hpv_pos_concepts__top32/generated.png",
        "sourceSha256": "b945d7cddd35003b6a51a2e96fb3ab4498c3e770b82d6610481234faf1f2c590",
        "counterfactualSha256": "0f503a4e237fe462ffec57c88d7af1e230fab6c4766db0a5e8d28830e7c17a4d",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-06-original.webp",
            "sha256": "aed2c269a535cf352bc144664da83d4de9596390690b350fd2f439ee186a0335",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-06-counterfactual.webp",
            "sha256": "3edce97bc1ec14c7de088f057f2c94b06eb1acab1ae168e722bb39a8ef7fe480",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-06-pair.webp",
            "sha256": "a7dc95dc825f797699735bdcf70c5b780af710793b1d1e92915163998321ee1b",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "HNSCC_hpv_neg_to_hpv_pos-06",
      "original": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-06-original.webp",
      "counterfactual": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-06-counterfactual.webp",
      "thumbnail": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-06-pair.webp"
    },
    {
      "id": "prad-p4-to-p5-01",
      "task": "PRAD",
      "direction": "p4_to_p5",
      "title": "Pattern 4 to pattern 5 concepts",
      "scope": "region",
      "slide": "TCGA-EJ-7331-01Z-00-DX1",
      "displaySlide": "TCGA-EJ-7331-01Z-00-DX1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/p4_to_p5/TCGA-EJ-7331-01Z-00-DX1__pattern_4_cribriform_poorly_formed_fused_to_pattern_5_solid_single_necrosis__mag_20p0__gx_117__gy_50__to_pattern_5_solid_single_necrosis_concepts__top32/run_manifest.json",
        "regionId": "TCGA-EJ-7331-01Z-00-DX1__pattern_4_cribriform_poorly_formed_fused_to_pattern_5_solid_single_necrosis__mag_20p0__gx_117__gy_50",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/p4_to_p5/TCGA-EJ-7331-01Z-00-DX1__pattern_4_cribriform_poorly_formed_fused_to_pattern_5_solid_single_necrosis__mag_20p0__gx_117__gy_50__to_pattern_5_solid_single_necrosis_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/p4_to_p5/TCGA-EJ-7331-01Z-00-DX1__pattern_4_cribriform_poorly_formed_fused_to_pattern_5_solid_single_necrosis__mag_20p0__gx_117__gy_50__to_pattern_5_solid_single_necrosis_concepts__top32/generated.png",
        "sourceSha256": "ca59e4ccfb233d2d2bab892352d04adb64760af575bef595e17c89ed37aeeb84",
        "counterfactualSha256": "f5c64f8a491f3482021675472fcca35207d09d78239083ab775e66cefc7f7d9e",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/prad-p4-to-p5-01-original.webp",
            "sha256": "577758195280ad560e5d3776e18d5e4e14a986594469a2c5f840ef68462987b3",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-p4-to-p5-01-counterfactual.webp",
            "sha256": "d64aaa687f38e9750d884032a43a2b3c3a33ec0eb05dc36631ee6d327cb7bba1",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-p4-to-p5-01-pair.webp",
            "sha256": "d7e143ab156c99ea82ca39d73901e362f9822f47c08d55e655d3f6939d23befb",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "PRAD_p4_to_p5-01",
      "original": "./assets/gallery/prad-p4-to-p5-01-original.webp",
      "counterfactual": "./assets/gallery/prad-p4-to-p5-01-counterfactual.webp",
      "thumbnail": "./assets/gallery/prad-p4-to-p5-01-pair.webp"
    },
    {
      "id": "kirc-normal-to-tumor-04",
      "task": "KIRC",
      "direction": "normal_to_tumor",
      "title": "Normal-to-tumor concept steering",
      "scope": "region",
      "slide": "TCGA-CZ-5987-11A-01-TS1",
      "displaySlide": "TCGA-CZ-5987-11A-01-TS1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 27,
      "score": null,
      "provenance": {
        "manifest": "artifacts/normal_to_tumor_after_images_showcase_sae_more_cells_less_confident/kirc_normal_tumor/TCGA-CZ-5987-11A-01-TS1__normal_to_tumor__mag_20p0__gx_27__gy_54__to_tumor_concepts/run_manifest.json",
        "regionId": "TCGA-CZ-5987-11A-01-TS1__normal_to_tumor__mag_20p0__gx_27__gy_54",
        "policy": "configs/edit_policies/showcase_best.json",
        "sourceImage": "artifacts/normal_to_tumor_after_images_showcase_sae_more_cells_less_confident/kirc_normal_tumor/TCGA-CZ-5987-11A-01-TS1__normal_to_tumor__mag_20p0__gx_27__gy_54__to_tumor_concepts/source_region_actual.png",
        "counterfactualImage": "artifacts/normal_to_tumor_after_images_showcase_sae_more_cells_less_confident/kirc_normal_tumor/TCGA-CZ-5987-11A-01-TS1__normal_to_tumor__mag_20p0__gx_27__gy_54__to_tumor_concepts/generated.png",
        "sourceSha256": "29110d18e2a1ef09fa7df00639f6da6773234978d4d3c3619e30983ace600e72",
        "counterfactualSha256": "7b1abd350e73780f924ce9041a12c33772c0a996c6404e2584b7359658e2cca2",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/kirc-normal-to-tumor-04-original.webp",
            "sha256": "eb8c84ee3337b0981da16e157fda0696fed576cad2ebf8f71004c6b840916037",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/kirc-normal-to-tumor-04-counterfactual.webp",
            "sha256": "3ccdd91e38a5868b64c49620e7f3c8696fb52106de74161247cac8bff17d76fa",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/kirc-normal-to-tumor-04-pair.webp",
            "sha256": "69d33f087c7fb661c4b010f21fa8b01d477a060db4d2c7f657ec97f7ad40f38e",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "KIRC_normal_to_tumor-04",
      "original": "./assets/gallery/kirc-normal-to-tumor-04-original.webp",
      "counterfactual": "./assets/gallery/kirc-normal-to-tumor-04-counterfactual.webp",
      "thumbnail": "./assets/gallery/kirc-normal-to-tumor-04-pair.webp"
    },
    {
      "id": "brca-normal-to-tumor-02",
      "task": "BRCA",
      "direction": "normal_to_tumor",
      "title": "Normal-to-tumor concept steering",
      "scope": "region",
      "slide": "TCGA-BH-A0AZ-11A-02-TSB",
      "displaySlide": "TCGA-BH-A0AZ-11A-02-TSB",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/brca_normal_tumor/normal_to_tumor/TCGA-BH-A0AZ-11A-02-TSB__normal_to_tumor__mag_20p0__gx_45__gy_68__to_tumor_concepts__top32/run_manifest.json",
        "regionId": "TCGA-BH-A0AZ-11A-02-TSB__normal_to_tumor__mag_20p0__gx_45__gy_68",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/brca_normal_tumor/normal_to_tumor/TCGA-BH-A0AZ-11A-02-TSB__normal_to_tumor__mag_20p0__gx_45__gy_68__to_tumor_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/brca_normal_tumor/normal_to_tumor/TCGA-BH-A0AZ-11A-02-TSB__normal_to_tumor__mag_20p0__gx_45__gy_68__to_tumor_concepts__top32/generated.png",
        "sourceSha256": "dff6a713c58b31e4f4af63f78f79ade02744c2b1b490d5a7519a7a9f3d653234",
        "counterfactualSha256": "dcce68ae852bbd628dbb6177e969b790c85eab3546fc6414a29dee00158c79bc",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/brca-normal-to-tumor-02-original.webp",
            "sha256": "bd3351a37c7617fa6eb015e6f8a9758bc0817ec2a6df03a7563768c7bee18a0e",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/brca-normal-to-tumor-02-counterfactual.webp",
            "sha256": "9202491661fc9699677f1d98895e36527eb05a388b373ca0301f46a55a5116b2",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/brca-normal-to-tumor-02-pair.webp",
            "sha256": "09cf6e0febf00165c879795422eca01c696d2ed679406e1a0652caf977829a9b",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "BRCA_normal_to_tumor-02",
      "original": "./assets/gallery/brca-normal-to-tumor-02-original.webp",
      "counterfactual": "./assets/gallery/brca-normal-to-tumor-02-counterfactual.webp",
      "thumbnail": "./assets/gallery/brca-normal-to-tumor-02-pair.webp"
    },
    {
      "id": "luad-normal-to-tumor-03",
      "task": "LUAD",
      "direction": "normal_to_tumor",
      "title": "Normal-to-tumor concept steering",
      "scope": "region",
      "slide": "TCGA-44-6779-11A-01-TS1",
      "displaySlide": "TCGA-44-6779-11A-01-TS1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 16,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/visual_perturbation_paper_5slides/generated_ours/luad_normal_tumor/normal_to_tumor/predtrans__TCGA-44-6779-11A-01-TS1__normal_to_tumor__mag_20p0__gx_32__gy_46__normal_to_tumor__attention__cells_016/run_manifest.json",
        "regionId": "TCGA-44-6779-11A-01-TS1__normal_to_tumor__mag_20p0__gx_32__gy_46",
        "policy": "configs/edit_policies/transition_ablation/09_full_window_regen_center_preserve_outer.json",
        "sourceImage": "paper_outputs/visual_perturbation_paper_5slides/generated_ours/luad_normal_tumor/normal_to_tumor/predtrans__TCGA-44-6779-11A-01-TS1__normal_to_tumor__mag_20p0__gx_32__gy_46__normal_to_tumor__attention__cells_016/source_region_actual.png",
        "counterfactualImage": "paper_outputs/visual_perturbation_paper_5slides/generated_ours/luad_normal_tumor/normal_to_tumor/predtrans__TCGA-44-6779-11A-01-TS1__normal_to_tumor__mag_20p0__gx_32__gy_46__normal_to_tumor__attention__cells_016/generated.png",
        "sourceSha256": "1e0e476e41bec7962cc9868e2c4ad2285105064f9906fec7ec9ecd2c139ebfbd",
        "counterfactualSha256": "0644c96f0c8906d3320bbbf5e868aab0a6926ce3c544831bfd09d57319defadb",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/luad-normal-to-tumor-03-original.webp",
            "sha256": "ff3890a87fb6d78b8a77afade7c4fd7c575c06ca09e4c95b570940eb161f1c5e",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/luad-normal-to-tumor-03-counterfactual.webp",
            "sha256": "3bb879a97e3a125a35252c152c9cbc4ab8328783906fb59013a02b27cdc98297",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/luad-normal-to-tumor-03-pair.webp",
            "sha256": "f0e00268e27fe694d1605e1def859a0811bb4dc51c4025db3aaa6f37ca502a27",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "LUAD_normal_to_tumor-03",
      "original": "./assets/gallery/luad-normal-to-tumor-03-original.webp",
      "counterfactual": "./assets/gallery/luad-normal-to-tumor-03-counterfactual.webp",
      "thumbnail": "./assets/gallery/luad-normal-to-tumor-03-pair.webp"
    },
    {
      "id": "wsi-coad-01",
      "task": "COAD",
      "direction": "normal_to_tumor",
      "title": "Normal-to-tumor concept steering",
      "scope": "whole-slide",
      "slide": "TCGA-A6-5659-11A-01-TS1",
      "displaySlide": "TCGA-A6-5659-11A-01-TS1",
      "description": "A saved whole-slide progressive edit, displayed as a downsampled overview. Local generation windows share a global canvas.",
      "evidenceNote": "This exact slide/budget has a matching saved classifier record. The preview may expose grid or commit boundaries; inspect them before selecting a publication figure. This selected example is not an aggregate performance estimate.",
      "dimensions": [
        4096,
        1890
      ],
      "fullCanvasDimensions": [
        26624,
        12288
      ],
      "selectedCellCount": 684,
      "score": {
        "label": "P(tumor)",
        "source": 0.00041268637869507074,
        "edited": 0.9999306201934814,
        "scope": "Whole-slide classifier",
        "dataSource": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/queue_20261028/current_cohort_scores.csv",
        "note": "Recorded score for this exact budget and slide; images show saved downsampled whole-slide previews."
      },
      "provenance": {
        "manifest": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/coad_normal_tumor/slides/TCGA-A6-5659-11A-01-TS1/budgets/frac_1/global_progressive/run_manifest.json",
        "regionId": "TCGA-A6-5659-11A-01-TS1__frac_1",
        "policy": "configs/edit_policies/global_progressive_best.json",
        "sourceImage": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/coad_normal_tumor/slides/TCGA-A6-5659-11A-01-TS1/budgets/frac_1/global_progressive/source_global_whole_slide_preview.png",
        "counterfactualImage": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/coad_normal_tumor/slides/TCGA-A6-5659-11A-01-TS1/budgets/frac_1/global_progressive/generated_global_whole_slide_preview.png",
        "sourceSha256": "22b2cd5f742eff4b1ba6050218b94ee8675ccd8f8efbf5cfb06640dbb0002705",
        "counterfactualSha256": "cab1eb1fb5e06f5b5f62edd0b27678f23ee7d657ca7210b6dae14dc22a74092c",
        "sourceDimensions": [
          4096,
          1890
        ],
        "sourceCanvasDimensions": [
          26624,
          12288
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/wsi-coad-01-original.webp",
            "sha256": "5f39aadccb391fb0ee6df79f7c14040b479fe21ffa9fae6f9961228d9f7b1c06",
            "dimensions": [
              1100,
              508
            ]
          },
          {
            "path": "./assets/gallery/wsi-coad-01-counterfactual.webp",
            "sha256": "ee13ea0a23eff853e7877fdcd5538f01284d42c3b388e9f4cb5cf8e0ccba8cea",
            "dimensions": [
              1100,
              508
            ]
          },
          {
            "path": "./assets/gallery/wsi-coad-01-pair.webp",
            "sha256": "1623bea8d523e8a91ff5671fa58ef11648dc70618a5aab3adf82d9b76d1f3eab",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "WSI_COAD-01",
      "original": "./assets/gallery/wsi-coad-01-original.webp",
      "counterfactual": "./assets/gallery/wsi-coad-01-counterfactual.webp",
      "thumbnail": "./assets/gallery/wsi-coad-01-pair.webp",
      "budget": "frac_1"
    },
    {
      "id": "lung-luad-to-lusc-02",
      "task": "LUNG",
      "direction": "luad_to_lusc",
      "title": "Lung adenocarcinoma to squamous concepts",
      "scope": "region",
      "slide": "TCGA-49-AAR9-01Z-00-DX1",
      "displaySlide": "TCGA-49-AAR9-01Z-00-DX1",
      "description": "A saved lung subtype intervention on one tissue region, with recorded whole-slide scores after generated target-cell features were reinserted into the slide feature bag.",
      "evidenceNote": "The displayed image is a region; the recorded probability is a whole-slide classifier response. It is not a regional classifier score or an unbiased performance estimate.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 64,
      "score": {
        "label": "P(LUSC)",
        "source": 0.001332117710262537,
        "edited": 0.9999951124191284,
        "scope": "Whole-slide classifier",
        "dataSource": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/prediction_shift_by_run.csv",
        "cellCount": 64,
        "note": "Whole-slide score after replacing generated target-cell features; displayed tissue is one edited region."
      },
      "provenance": {
        "manifest": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/generated/cells_64/TCGA-49-AAR9-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_34__gy_38__to_lusc_concepts__cells_64/run_manifest.json",
        "regionId": "TCGA-49-AAR9-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_34__gy_38",
        "policy": "configs/edit_policies/showcase_best.json",
        "sourceImage": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/generated/cells_64/TCGA-49-AAR9-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_34__gy_38__to_lusc_concepts__cells_64/source_region_actual.png",
        "counterfactualImage": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/generated/cells_64/TCGA-49-AAR9-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_34__gy_38__to_lusc_concepts__cells_64/generated.png",
        "sourceSha256": "fd65e4ba1f05f1c4c9115348a6f46397cb19240e78dd72d3d34d8f2554d81c24",
        "counterfactualSha256": "de4489945ef2237e2486fb1e26a5de0bf61a8abb2e50b2d672861e873a01b6c3",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/lung-luad-to-lusc-02-original.webp",
            "sha256": "b75b104237a85c604e19307f14292f49b221aa4cdba876c5de2767fc8b701da0",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/lung-luad-to-lusc-02-counterfactual.webp",
            "sha256": "ea998fd6dae701744ca5f4410cd99f0e69a1f95ce9ed98f3819bcfb6c6b459b3",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/lung-luad-to-lusc-02-pair.webp",
            "sha256": "4aea004745f42b6dd194a06772f888a427c1fca47faad72d39dc1bf1aed612f9",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "LUNG_luad_to_lusc-02",
      "original": "./assets/gallery/lung-luad-to-lusc-02-original.webp",
      "counterfactual": "./assets/gallery/lung-luad-to-lusc-02-counterfactual.webp",
      "thumbnail": "./assets/gallery/lung-luad-to-lusc-02-pair.webp"
    },
    {
      "id": "hnscc-hpv-pos-to-hpv-neg-01",
      "task": "HNSCC",
      "direction": "hpv_pos_to_hpv_neg",
      "title": "HPV-positive to HPV-negative concepts",
      "scope": "region",
      "slide": "TCGA-P3-A5QE-01Z-00-DX1.AC509BDE-864F-4E38-A693-09EE13C666A5_001",
      "displaySlide": "TCGA-P3-A5QE-01Z-00-DX1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/visual_perturbation_paper_5slides/generated_ours/hnscc_hpv/hpv_pos_to_hpv_neg/predtrans__TCGA-P3-A5QE-01Z-00-DX1.AC509BDE-864F-4E38-A693-09EE13C666A5_001__pathaware2048__mag_20p0__gx_56__gy_20__hpv_pos_to_hpv_neg__attention__cells_032/run_manifest.json",
        "regionId": "TCGA-P3-A5QE-01Z-00-DX1.AC509BDE-864F-4E38-A693-09EE13C666A5_001__pathaware2048__mag_20p0__gx_56__gy_20",
        "policy": "configs/edit_policies/transition_ablation/09_full_window_regen_center_preserve_outer.json",
        "sourceImage": "paper_outputs/visual_perturbation_paper_5slides/generated_ours/hnscc_hpv/hpv_pos_to_hpv_neg/predtrans__TCGA-P3-A5QE-01Z-00-DX1.AC509BDE-864F-4E38-A693-09EE13C666A5_001__pathaware2048__mag_20p0__gx_56__gy_20__hpv_pos_to_hpv_neg__attention__cells_032/source_region_actual.png",
        "counterfactualImage": "paper_outputs/visual_perturbation_paper_5slides/generated_ours/hnscc_hpv/hpv_pos_to_hpv_neg/predtrans__TCGA-P3-A5QE-01Z-00-DX1.AC509BDE-864F-4E38-A693-09EE13C666A5_001__pathaware2048__mag_20p0__gx_56__gy_20__hpv_pos_to_hpv_neg__attention__cells_032/generated.png",
        "sourceSha256": "429dd38aa512539fd503339fcade5663f032f60273c00263b6b78f922c4aec84",
        "counterfactualSha256": "5a44adff9719c19cdf65e8e8f326bf4cba2ba4b0af2b37fce83c4a6c5ffb90a7",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-01-original.webp",
            "sha256": "a76e049e2c11aace26488f553e9ab603efd403adff3519b2ce30c23effa76f34",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-01-counterfactual.webp",
            "sha256": "eb6771fcc31b1f6d4ef083c2ae19893715d9429f15c6c4b13d287cb194d734c2",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-01-pair.webp",
            "sha256": "deeb06b03a67847730536532586c90b941dcf6dac8d534b9121446b8144246bf",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "HNSCC_hpv_pos_to_hpv_neg-01",
      "original": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-01-original.webp",
      "counterfactual": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-01-counterfactual.webp",
      "thumbnail": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-01-pair.webp"
    },
    {
      "id": "prad-well-to-p5-04",
      "task": "PRAD",
      "direction": "well_to_p5",
      "title": "Well-formed glands to pattern 5 concepts",
      "scope": "region",
      "slide": "TCGA-V1-A9OT-01Z-00-DX1",
      "displaySlide": "TCGA-V1-A9OT-01Z-00-DX1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/well_to_p5/TCGA-V1-A9OT-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_5_solid_single_necrosis__mag_20p0__gx_175__gy_98__to_pattern_5_solid_single_necrosis_concepts__top32/run_manifest.json",
        "regionId": "TCGA-V1-A9OT-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_5_solid_single_necrosis__mag_20p0__gx_175__gy_98",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/well_to_p5/TCGA-V1-A9OT-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_5_solid_single_necrosis__mag_20p0__gx_175__gy_98__to_pattern_5_solid_single_necrosis_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/well_to_p5/TCGA-V1-A9OT-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_5_solid_single_necrosis__mag_20p0__gx_175__gy_98__to_pattern_5_solid_single_necrosis_concepts__top32/generated.png",
        "sourceSha256": "026a8a32bf6d7686d010d6dbdf710d93b41ed6c2273331dada3778bff795875b",
        "counterfactualSha256": "1bf44aae97928ae5eade5c7b912efc811fc76f32af99f76668073cf377addab1",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/prad-well-to-p5-04-original.webp",
            "sha256": "4d7887482d88233271fa5d8b2c7bc978863d48ece73937106ddbd034a249c306",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-well-to-p5-04-counterfactual.webp",
            "sha256": "4d7f045e546f027394c959c28a144f59a7881bc869171621c51d08c91b938747",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-well-to-p5-04-pair.webp",
            "sha256": "a625911289ca161a25b92fc540836104003121e423157b51d121a3db5772eb89",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "PRAD_well_to_p5-04",
      "original": "./assets/gallery/prad-well-to-p5-04-original.webp",
      "counterfactual": "./assets/gallery/prad-well-to-p5-04-counterfactual.webp",
      "thumbnail": "./assets/gallery/prad-well-to-p5-04-pair.webp"
    },
    {
      "id": "wsi-prad-01",
      "task": "PRAD",
      "direction": "well_to_p5",
      "title": "Well-formed glands to pattern 5 concepts",
      "scope": "whole-slide",
      "slide": "TCGA-HC-7075-01Z-00-DX1",
      "displaySlide": "TCGA-HC-7075-01Z-00-DX1",
      "description": "A saved whole-slide progressive edit, displayed as a downsampled overview. Local generation windows share a global canvas.",
      "evidenceNote": "This exact slide/budget has a matching saved classifier record. The preview may expose grid or commit boundaries; inspect them before selecting a publication figure. This selected example is not an aggregate performance estimate.",
      "dimensions": [
        4096,
        2560
      ],
      "fullCanvasDimensions": [
        16384,
        10240
      ],
      "selectedCellCount": 286,
      "score": {
        "label": "P(pattern 5)",
        "source": 3.655974865068856e-07,
        "edited": 0.8837742805480957,
        "scope": "Whole-slide classifier",
        "dataSource": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/queue_20261028/current_cohort_scores.csv",
        "note": "Recorded score for this exact budget and slide; images show saved downsampled whole-slide previews.",
        "recordedLabel": "P(pattern_5_solid_single_necrosis)"
      },
      "provenance": {
        "manifest": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/prad_morphology_group/well_to_p5/slides/TCGA-HC-7075-01Z-00-DX1/budgets/frac_0p75/global_progressive/run_manifest.json",
        "regionId": "TCGA-HC-7075-01Z-00-DX1__frac_0p75",
        "policy": "configs/edit_policies/global_progressive_best.json",
        "sourceImage": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/prad_morphology_group/well_to_p5/slides/TCGA-HC-7075-01Z-00-DX1/budgets/frac_0p75/global_progressive/source_global_whole_slide_preview.png",
        "counterfactualImage": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/prad_morphology_group/well_to_p5/slides/TCGA-HC-7075-01Z-00-DX1/budgets/frac_0p75/global_progressive/generated_global_whole_slide_preview.png",
        "sourceSha256": "a2c4c6f130402b8eadfec03e8a894098949d148631d3cfef4d60f0746539427b",
        "counterfactualSha256": "b092893457caa428ea929647c44299dacc387351d1590c99ae9bac5e33f9762c",
        "sourceDimensions": [
          4096,
          2560
        ],
        "sourceCanvasDimensions": [
          16384,
          10240
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/wsi-prad-01-original.webp",
            "sha256": "f7ec20676bd7377e3cd6014f13ae8f7d7f0bb3184828c73e8797464c190e9f5d",
            "dimensions": [
              1100,
              688
            ]
          },
          {
            "path": "./assets/gallery/wsi-prad-01-counterfactual.webp",
            "sha256": "d9e38b41644a9a5d2e013e572444988049b2efc0ff191dd47e8bcec77301760a",
            "dimensions": [
              1100,
              688
            ]
          },
          {
            "path": "./assets/gallery/wsi-prad-01-pair.webp",
            "sha256": "bb6da032c83bd720c2a400a4be35bac626011a511abf6609e04dbade9cd00e06",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "WSI_PRAD-01",
      "original": "./assets/gallery/wsi-prad-01-original.webp",
      "counterfactual": "./assets/gallery/wsi-prad-01-counterfactual.webp",
      "thumbnail": "./assets/gallery/wsi-prad-01-pair.webp",
      "budget": "frac_0p75"
    },
    {
      "id": "brca-normal-to-tumor-03",
      "task": "BRCA",
      "direction": "normal_to_tumor",
      "title": "Normal-to-tumor concept steering",
      "scope": "region",
      "slide": "TCGA-BH-A0AZ-11A-02-TSB",
      "displaySlide": "TCGA-BH-A0AZ-11A-02-TSB",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/brca_normal_tumor/normal_to_tumor/TCGA-BH-A0AZ-11A-02-TSB__normal_to_tumor__mag_20p0__gx_45__gy_70__to_tumor_concepts__top32/run_manifest.json",
        "regionId": "TCGA-BH-A0AZ-11A-02-TSB__normal_to_tumor__mag_20p0__gx_45__gy_70",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/brca_normal_tumor/normal_to_tumor/TCGA-BH-A0AZ-11A-02-TSB__normal_to_tumor__mag_20p0__gx_45__gy_70__to_tumor_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/brca_normal_tumor/normal_to_tumor/TCGA-BH-A0AZ-11A-02-TSB__normal_to_tumor__mag_20p0__gx_45__gy_70__to_tumor_concepts__top32/generated.png",
        "sourceSha256": "03c6eb22a03745dad8273249db8e6f5b7a4774adaff1cf43e4bca7358019b482",
        "counterfactualSha256": "1c3a1a41028cb14a29b2643877510b7cd790b749b4644b61a20e5e0df73c4635",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/brca-normal-to-tumor-03-original.webp",
            "sha256": "565bd8517bc619d8d53c1e981e3594c99c62362bd918becb470af2c3cd069e96",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/brca-normal-to-tumor-03-counterfactual.webp",
            "sha256": "9db6d99ca149b06099897fe5884186ec1f4a46b594a7ac9caaee35ef6f98620b",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/brca-normal-to-tumor-03-pair.webp",
            "sha256": "329b5fa8325faeee86a8728ecdf895f36690de0a6354363639e69eba90a49a0f",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "BRCA_normal_to_tumor-03",
      "original": "./assets/gallery/brca-normal-to-tumor-03-original.webp",
      "counterfactual": "./assets/gallery/brca-normal-to-tumor-03-counterfactual.webp",
      "thumbnail": "./assets/gallery/brca-normal-to-tumor-03-pair.webp"
    },
    {
      "id": "brca-normal-to-tumor-07",
      "task": "BRCA",
      "direction": "normal_to_tumor",
      "title": "Normal-to-tumor concept steering",
      "scope": "region",
      "slide": "TCGA-BH-A1F6-11B-08-TSH",
      "displaySlide": "TCGA-BH-A1F6-11B-08-TSH",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 31,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/brca_normal_tumor/normal_to_tumor/TCGA-BH-A1F6-11B-08-TSH__normal_to_tumor__mag_20p0__gx_140__gy_50__to_tumor_concepts__top32/run_manifest.json",
        "regionId": "TCGA-BH-A1F6-11B-08-TSH__normal_to_tumor__mag_20p0__gx_140__gy_50",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/brca_normal_tumor/normal_to_tumor/TCGA-BH-A1F6-11B-08-TSH__normal_to_tumor__mag_20p0__gx_140__gy_50__to_tumor_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/brca_normal_tumor/normal_to_tumor/TCGA-BH-A1F6-11B-08-TSH__normal_to_tumor__mag_20p0__gx_140__gy_50__to_tumor_concepts__top32/generated.png",
        "sourceSha256": "40eac357e7b2fb3d1dd3e57495ffe7364455067c88912fd56034231b52d8b9b8",
        "counterfactualSha256": "d3e3eba997080868b33dd983bef8db70cc25803d54d71fb14a5c12cf7775778a",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/brca-normal-to-tumor-07-original.webp",
            "sha256": "c4f97c791ea20bed0ed9a6bc177d8844b6739c164009ff169b0d110ffe951831",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/brca-normal-to-tumor-07-counterfactual.webp",
            "sha256": "04eed2c224a3bf6ef74d8645047f99a06cd5296034392afb19673271a19ac60f",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/brca-normal-to-tumor-07-pair.webp",
            "sha256": "095f9c100884f6f0299473558859a713f2e2c297d87c06dd01fb2b36eb200606",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "BRCA_normal_to_tumor-07",
      "original": "./assets/gallery/brca-normal-to-tumor-07-original.webp",
      "counterfactual": "./assets/gallery/brca-normal-to-tumor-07-counterfactual.webp",
      "thumbnail": "./assets/gallery/brca-normal-to-tumor-07-pair.webp"
    },
    {
      "id": "brca-normal-to-tumor-08",
      "task": "BRCA",
      "direction": "normal_to_tumor",
      "title": "Normal-to-tumor concept steering",
      "scope": "region",
      "slide": "TCGA-BH-A0DZ-11A-02-TSB",
      "displaySlide": "TCGA-BH-A0DZ-11A-02-TSB",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/brca_normal_tumor/normal_to_tumor/TCGA-BH-A0DZ-11A-02-TSB__normal_to_tumor__mag_20p0__gx_27__gy_23__to_tumor_concepts__top32/run_manifest.json",
        "regionId": "TCGA-BH-A0DZ-11A-02-TSB__normal_to_tumor__mag_20p0__gx_27__gy_23",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/brca_normal_tumor/normal_to_tumor/TCGA-BH-A0DZ-11A-02-TSB__normal_to_tumor__mag_20p0__gx_27__gy_23__to_tumor_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/brca_normal_tumor/normal_to_tumor/TCGA-BH-A0DZ-11A-02-TSB__normal_to_tumor__mag_20p0__gx_27__gy_23__to_tumor_concepts__top32/generated.png",
        "sourceSha256": "e804a1134c883a57a404cb2dcdfa9cbd6bce2e709c3bba882b810f8c178941db",
        "counterfactualSha256": "adcb03519ad086fff1b555462b9c3b1d7b22e78a2bd8e0608e6763f25f3c604c",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/brca-normal-to-tumor-08-original.webp",
            "sha256": "25892502a505bef021e9eca25ec8ddbd2ade4709b28607ebfce177c30aefb569",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/brca-normal-to-tumor-08-counterfactual.webp",
            "sha256": "cfee39793e398aeb8a9d9ba3723febeb51d15694e80ae64fbe831001f3d094d0",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/brca-normal-to-tumor-08-pair.webp",
            "sha256": "6e7e1949b4753ab716be2427765828c2c3a5170d4b4f089519d4b4dbf6bfcd72",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "BRCA_normal_to_tumor-08",
      "original": "./assets/gallery/brca-normal-to-tumor-08-original.webp",
      "counterfactual": "./assets/gallery/brca-normal-to-tumor-08-counterfactual.webp",
      "thumbnail": "./assets/gallery/brca-normal-to-tumor-08-pair.webp"
    },
    {
      "id": "coad-normal-to-tumor-03",
      "task": "COAD",
      "direction": "normal_to_tumor",
      "title": "Normal-to-tumor concept steering",
      "scope": "region",
      "slide": "TCGA-A6-5662-11A-01-TS1",
      "displaySlide": "TCGA-A6-5662-11A-01-TS1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/coad_normal_tumor/normal_to_tumor/TCGA-A6-5662-11A-01-TS1__normal_to_tumor__mag_20p0__gx_34__gy_12__to_tumor_concepts__top32/run_manifest.json",
        "regionId": "TCGA-A6-5662-11A-01-TS1__normal_to_tumor__mag_20p0__gx_34__gy_12",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/coad_normal_tumor/normal_to_tumor/TCGA-A6-5662-11A-01-TS1__normal_to_tumor__mag_20p0__gx_34__gy_12__to_tumor_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/coad_normal_tumor/normal_to_tumor/TCGA-A6-5662-11A-01-TS1__normal_to_tumor__mag_20p0__gx_34__gy_12__to_tumor_concepts__top32/generated.png",
        "sourceSha256": "8e820f61f31c517a9e4b824265b9820aad40475ddaa654a562541b0d6874cbf5",
        "counterfactualSha256": "642527db6fe54097571444eed3efd5f0ed468cffdf158beb3d508759d1556ab4",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/coad-normal-to-tumor-03-original.webp",
            "sha256": "496e45860908c17c5e13a94fcd67c48e70d11979e047d8a9d91752ac1ad57443",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/coad-normal-to-tumor-03-counterfactual.webp",
            "sha256": "ace5500a4155e18a94937f973fe8e9944e54d85fa9f2d5be9198f62f198de801",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/coad-normal-to-tumor-03-pair.webp",
            "sha256": "9b18472a269e941b3d9d20a44fd24e8d2d836acd08103cbcc010fd11481e07a3",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "COAD_normal_to_tumor-03",
      "original": "./assets/gallery/coad-normal-to-tumor-03-original.webp",
      "counterfactual": "./assets/gallery/coad-normal-to-tumor-03-counterfactual.webp",
      "thumbnail": "./assets/gallery/coad-normal-to-tumor-03-pair.webp"
    },
    {
      "id": "coad-normal-to-tumor-04",
      "task": "COAD",
      "direction": "normal_to_tumor",
      "title": "Normal-to-tumor concept steering",
      "scope": "region",
      "slide": "TCGA-A6-5662-11A-01-TS1",
      "displaySlide": "TCGA-A6-5662-11A-01-TS1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 28,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/coad_normal_tumor/normal_to_tumor/TCGA-A6-5662-11A-01-TS1__normal_to_tumor__mag_20p0__gx_29__gy_12__to_tumor_concepts__top32/run_manifest.json",
        "regionId": "TCGA-A6-5662-11A-01-TS1__normal_to_tumor__mag_20p0__gx_29__gy_12",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/coad_normal_tumor/normal_to_tumor/TCGA-A6-5662-11A-01-TS1__normal_to_tumor__mag_20p0__gx_29__gy_12__to_tumor_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/coad_normal_tumor/normal_to_tumor/TCGA-A6-5662-11A-01-TS1__normal_to_tumor__mag_20p0__gx_29__gy_12__to_tumor_concepts__top32/generated.png",
        "sourceSha256": "1569668647bd73782182c2c7452c2afd56fa37f8c8ef9dec591f341eba84fe57",
        "counterfactualSha256": "48f3fb3d52a87531e90479f6226731a7bda0d1938c36956888a1b13c5c4fcf98",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/coad-normal-to-tumor-04-original.webp",
            "sha256": "5d66bab53277f2b085c068d6c66d0548145f44b0be8b0b0e8535e36a513f80fb",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/coad-normal-to-tumor-04-counterfactual.webp",
            "sha256": "49d6a951cc79efef1e7bd6f2a414766e7fed5e5f4140750732fbf54ca921d776",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/coad-normal-to-tumor-04-pair.webp",
            "sha256": "7ff85d0a765e2f810fcd60c2d119af0a8816c5c4168e18eb186eff4038421c84",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "COAD_normal_to_tumor-04",
      "original": "./assets/gallery/coad-normal-to-tumor-04-original.webp",
      "counterfactual": "./assets/gallery/coad-normal-to-tumor-04-counterfactual.webp",
      "thumbnail": "./assets/gallery/coad-normal-to-tumor-04-pair.webp"
    },
    {
      "id": "coad-normal-to-tumor-06",
      "task": "COAD",
      "direction": "normal_to_tumor",
      "title": "Normal-to-tumor concept steering",
      "scope": "region",
      "slide": "TCGA-AZ-6608-11A-01-TS1",
      "displaySlide": "TCGA-AZ-6608-11A-01-TS1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/coad_normal_tumor/normal_to_tumor/TCGA-AZ-6608-11A-01-TS1__normal_to_tumor__mag_20p0__gx_71__gy_33__to_tumor_concepts__top32/run_manifest.json",
        "regionId": "TCGA-AZ-6608-11A-01-TS1__normal_to_tumor__mag_20p0__gx_71__gy_33",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/coad_normal_tumor/normal_to_tumor/TCGA-AZ-6608-11A-01-TS1__normal_to_tumor__mag_20p0__gx_71__gy_33__to_tumor_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/coad_normal_tumor/normal_to_tumor/TCGA-AZ-6608-11A-01-TS1__normal_to_tumor__mag_20p0__gx_71__gy_33__to_tumor_concepts__top32/generated.png",
        "sourceSha256": "6f54221947c3061151eb3afb34b46f81023a540e44bf0a4f38b4e52fd0644bc8",
        "counterfactualSha256": "2afd702aa07d6cd1ca1836de1adde74bc7edc6b9ebd2d067090bd59b8c428527",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/coad-normal-to-tumor-06-original.webp",
            "sha256": "1ebf27b8e625d7ac102e13647ce4476af5c5064f78964b10049b9172fdbe9bc3",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/coad-normal-to-tumor-06-counterfactual.webp",
            "sha256": "c3adaa3b5647a9c8fe0ddce2577b405b176c5b7d51260d6ff11c8e58338359a4",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/coad-normal-to-tumor-06-pair.webp",
            "sha256": "98e25030cace6df60a01ed93bae573b0e8f4709a449d9c4014672c4ac68a4856",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "COAD_normal_to_tumor-06",
      "original": "./assets/gallery/coad-normal-to-tumor-06-original.webp",
      "counterfactual": "./assets/gallery/coad-normal-to-tumor-06-counterfactual.webp",
      "thumbnail": "./assets/gallery/coad-normal-to-tumor-06-pair.webp"
    },
    {
      "id": "coad-normal-to-tumor-09",
      "task": "COAD",
      "direction": "normal_to_tumor",
      "title": "Normal-to-tumor concept steering",
      "scope": "region",
      "slide": "TCGA-AA-A01P-11A-01-BS1",
      "displaySlide": "TCGA-AA-A01P-11A-01-BS1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/coad_normal_tumor/normal_to_tumor/TCGA-AA-A01P-11A-01-BS1__normal_to_tumor__mag_20p0__gx_146__gy_18__to_tumor_concepts__top32/run_manifest.json",
        "regionId": "TCGA-AA-A01P-11A-01-BS1__normal_to_tumor__mag_20p0__gx_146__gy_18",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/coad_normal_tumor/normal_to_tumor/TCGA-AA-A01P-11A-01-BS1__normal_to_tumor__mag_20p0__gx_146__gy_18__to_tumor_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/coad_normal_tumor/normal_to_tumor/TCGA-AA-A01P-11A-01-BS1__normal_to_tumor__mag_20p0__gx_146__gy_18__to_tumor_concepts__top32/generated.png",
        "sourceSha256": "57272878647e2f095f776329e96daf3964a2861515ddf3a95b5cf40bd8650262",
        "counterfactualSha256": "5ae07915b3793e44fa2e05f0886f74e122c63c624722f056ffae8bcffacbf740",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/coad-normal-to-tumor-09-original.webp",
            "sha256": "1f2cee82e3ea16f53df5597e328e34463701831801a3901674d229a6cba3858d",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/coad-normal-to-tumor-09-counterfactual.webp",
            "sha256": "174a6717253b1589153a107b31f4cae6fe871c517c916d0768f1de4c0a493951",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/coad-normal-to-tumor-09-pair.webp",
            "sha256": "2d3b2c8a7a94b617d33b26ef9dfe46dcc38fbae1c6c2ee8e135432cabb68f3df",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "COAD_normal_to_tumor-09",
      "original": "./assets/gallery/coad-normal-to-tumor-09-original.webp",
      "counterfactual": "./assets/gallery/coad-normal-to-tumor-09-counterfactual.webp",
      "thumbnail": "./assets/gallery/coad-normal-to-tumor-09-pair.webp"
    },
    {
      "id": "hnscc-hpv-neg-to-hpv-pos-01",
      "task": "HNSCC",
      "direction": "hpv_neg_to_hpv_pos",
      "title": "HPV-negative to HPV-positive concepts",
      "scope": "region",
      "slide": "TCGA-CN-4736-01Z-00-DX1.883fda2c-82bd-46c1-b220-b9961d8700cc_001_001",
      "displaySlide": "TCGA-CN-4736-01Z-00-DX1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 31,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/hnscc_hpv/hpv_neg_to_hpv_pos/TCGA-CN-4736-01Z-00-DX1.883fda2c-82bd-46c1-b220-b9961d8700cc_001_001__pathaware2048__mag_20p0__gx_8__gy_20__to_hpv_pos_concepts__top32/run_manifest.json",
        "regionId": "TCGA-CN-4736-01Z-00-DX1.883fda2c-82bd-46c1-b220-b9961d8700cc_001_001__pathaware2048__mag_20p0__gx_8__gy_20",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/hnscc_hpv/hpv_neg_to_hpv_pos/TCGA-CN-4736-01Z-00-DX1.883fda2c-82bd-46c1-b220-b9961d8700cc_001_001__pathaware2048__mag_20p0__gx_8__gy_20__to_hpv_pos_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/hnscc_hpv/hpv_neg_to_hpv_pos/TCGA-CN-4736-01Z-00-DX1.883fda2c-82bd-46c1-b220-b9961d8700cc_001_001__pathaware2048__mag_20p0__gx_8__gy_20__to_hpv_pos_concepts__top32/generated.png",
        "sourceSha256": "7092cfcf432ef485d6f9b1ec86cd71f5b31843669dec02f617e835b18fa91668",
        "counterfactualSha256": "70c3ac2f3b4be45535801a06cc4bbf5ee2838979c44c21e51dd200499fe96360",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-01-original.webp",
            "sha256": "89c86e5427d6c3c66665069f7fcb57fc79251b76316247a37940f1cafddb85d5",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-01-counterfactual.webp",
            "sha256": "6a312274f7990f9df2d3997c6a9036b08ddee705ddc15d6c25111b6b68e04429",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-01-pair.webp",
            "sha256": "8ad03c083d8fe4cf11bd42f63a4849d428fbb030e9794616ff7268e1519ecf42",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "HNSCC_hpv_neg_to_hpv_pos-01",
      "original": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-01-original.webp",
      "counterfactual": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-01-counterfactual.webp",
      "thumbnail": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-01-pair.webp"
    },
    {
      "id": "hnscc-hpv-neg-to-hpv-pos-04",
      "task": "HNSCC",
      "direction": "hpv_neg_to_hpv_pos",
      "title": "HPV-negative to HPV-positive concepts",
      "scope": "region",
      "slide": "TCGA-UF-A71A",
      "displaySlide": "TCGA-UF-A71A",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 28,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/hnscc_hpv/hpv_neg_to_hpv_pos/TCGA-UF-A71A__pathaware2048__mag_20p0__gx_88__gy_80__to_hpv_pos_concepts__top32/run_manifest.json",
        "regionId": "TCGA-UF-A71A__pathaware2048__mag_20p0__gx_88__gy_80",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/hnscc_hpv/hpv_neg_to_hpv_pos/TCGA-UF-A71A__pathaware2048__mag_20p0__gx_88__gy_80__to_hpv_pos_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/hnscc_hpv/hpv_neg_to_hpv_pos/TCGA-UF-A71A__pathaware2048__mag_20p0__gx_88__gy_80__to_hpv_pos_concepts__top32/generated.png",
        "sourceSha256": "017859653c36f46cce62f8f82758cf243f30d1a27e1300b486b286f8f5767ae2",
        "counterfactualSha256": "2295f1e733d0ed0a7def6b97078bf6f3d032c32ef55c717b83997d448e2f5910",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-04-original.webp",
            "sha256": "cf8f68f3996150390a45097dfe16c27fd2ce97b78d2a436bc8aeaed3a624e94d",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-04-counterfactual.webp",
            "sha256": "f6a126df6b050852b2c4afd09567745e9c6333e5cdf1995d3d6436c5c50ce50d",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-04-pair.webp",
            "sha256": "4739b50946ed28c94a5903eef2e8550899dbdb5f542e866a3f62ad5024d1bb5c",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "HNSCC_hpv_neg_to_hpv_pos-04",
      "original": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-04-original.webp",
      "counterfactual": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-04-counterfactual.webp",
      "thumbnail": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-04-pair.webp"
    },
    {
      "id": "hnscc-hpv-neg-to-hpv-pos-07",
      "task": "HNSCC",
      "direction": "hpv_neg_to_hpv_pos",
      "title": "HPV-negative to HPV-positive concepts",
      "scope": "region",
      "slide": "TCGA-CN-6998",
      "displaySlide": "TCGA-CN-6998",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 26,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy11_contiguous_chunk_soft_edge_same_cases/hnscc_hpv/hpv_neg_to_hpv_pos/TCGA-CN-6998__pathaware2048__mag_20p0__gx_48__gy_20__to_HPVpos_concepts__contig26_edge0p6/run_manifest.json",
        "regionId": "TCGA-CN-6998__pathaware2048__mag_20p0__gx_48__gy_20",
        "policy": "configs/edit_policies/transition_ablation/11_contiguous_chunk_soft_edge.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy11_contiguous_chunk_soft_edge_same_cases/hnscc_hpv/hpv_neg_to_hpv_pos/TCGA-CN-6998__pathaware2048__mag_20p0__gx_48__gy_20__to_HPVpos_concepts__contig26_edge0p6/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy11_contiguous_chunk_soft_edge_same_cases/hnscc_hpv/hpv_neg_to_hpv_pos/TCGA-CN-6998__pathaware2048__mag_20p0__gx_48__gy_20__to_HPVpos_concepts__contig26_edge0p6/generated.png",
        "sourceSha256": "09cd9a1f93f9ae9b184106486b032bf9a0116d51ec1838419282141a82ce5caf",
        "counterfactualSha256": "9bf4463595754e636978711bea2bbb3fb708e26257ee98b1250b4250e23434de",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-07-original.webp",
            "sha256": "ee8869ff2d038851594eaee66b99e1e278097a17885d1b4ac619c3ecfd451b98",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-07-counterfactual.webp",
            "sha256": "a6eadfd5e44225575abe7be75e519d9f509844977e8662aedc71dda33b3d03d5",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-07-pair.webp",
            "sha256": "cbc510d50086287b824dfcd0278918678871e58df5c233b496cf15ec197a6772",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "HNSCC_hpv_neg_to_hpv_pos-07",
      "original": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-07-original.webp",
      "counterfactual": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-07-counterfactual.webp",
      "thumbnail": "./assets/gallery/hnscc-hpv-neg-to-hpv-pos-07-pair.webp"
    },
    {
      "id": "hnscc-hpv-pos-to-hpv-neg-03",
      "task": "HNSCC",
      "direction": "hpv_pos_to_hpv_neg",
      "title": "HPV-positive to HPV-negative concepts",
      "scope": "region",
      "slide": "TCGA-P3-A5Q5-01Z-00-DX1.A5CDF9E0-2F77-465F-B910-8FA7717F3E16_001",
      "displaySlide": "TCGA-P3-A5Q5-01Z-00-DX1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 29,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/hnscc_hpv/hpv_pos_to_hpv_neg/TCGA-P3-A5Q5-01Z-00-DX1.A5CDF9E0-2F77-465F-B910-8FA7717F3E16_001__pathaware2048__mag_20p0__gx_56__gy_44__to_hpv_neg_concepts__top32/run_manifest.json",
        "regionId": "TCGA-P3-A5Q5-01Z-00-DX1.A5CDF9E0-2F77-465F-B910-8FA7717F3E16_001__pathaware2048__mag_20p0__gx_56__gy_44",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/hnscc_hpv/hpv_pos_to_hpv_neg/TCGA-P3-A5Q5-01Z-00-DX1.A5CDF9E0-2F77-465F-B910-8FA7717F3E16_001__pathaware2048__mag_20p0__gx_56__gy_44__to_hpv_neg_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/hnscc_hpv/hpv_pos_to_hpv_neg/TCGA-P3-A5Q5-01Z-00-DX1.A5CDF9E0-2F77-465F-B910-8FA7717F3E16_001__pathaware2048__mag_20p0__gx_56__gy_44__to_hpv_neg_concepts__top32/generated.png",
        "sourceSha256": "052a7a99b5e39c480a753c6a34c8ca61402adcbef97e40cab6c02b5a51d0eac3",
        "counterfactualSha256": "c30d8b421823504405da468033d0b4194aed4ce5a70e55d69b45a2fef409570b",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-03-original.webp",
            "sha256": "44057a0de2b8e90c4371baeecbc1e5471c96b22eaba2e8d0efc6f566442dc0f9",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-03-counterfactual.webp",
            "sha256": "e8d583a5c2b74706a833543808d9600426e6cfb132b37649b875fe11bee5c8fd",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-03-pair.webp",
            "sha256": "887c25bee6ec718e3a6de5a52a45d0d3c11afc2c7874a20e5ff5f8520ca376a0",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "HNSCC_hpv_pos_to_hpv_neg-03",
      "original": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-03-original.webp",
      "counterfactual": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-03-counterfactual.webp",
      "thumbnail": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-03-pair.webp"
    },
    {
      "id": "hnscc-hpv-pos-to-hpv-neg-04",
      "task": "HNSCC",
      "direction": "hpv_pos_to_hpv_neg",
      "title": "HPV-positive to HPV-negative concepts",
      "scope": "region",
      "slide": "TCGA-P3-A5Q5-01Z-00-DX1.A5CDF9E0-2F77-465F-B910-8FA7717F3E16_001",
      "displaySlide": "TCGA-P3-A5Q5-01Z-00-DX1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 28,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/hnscc_hpv/hpv_pos_to_hpv_neg/TCGA-P3-A5Q5-01Z-00-DX1.A5CDF9E0-2F77-465F-B910-8FA7717F3E16_001__pathaware2048__mag_20p0__gx_12__gy_68__to_hpv_neg_concepts__top32/run_manifest.json",
        "regionId": "TCGA-P3-A5Q5-01Z-00-DX1.A5CDF9E0-2F77-465F-B910-8FA7717F3E16_001__pathaware2048__mag_20p0__gx_12__gy_68",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/hnscc_hpv/hpv_pos_to_hpv_neg/TCGA-P3-A5Q5-01Z-00-DX1.A5CDF9E0-2F77-465F-B910-8FA7717F3E16_001__pathaware2048__mag_20p0__gx_12__gy_68__to_hpv_neg_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/hnscc_hpv/hpv_pos_to_hpv_neg/TCGA-P3-A5Q5-01Z-00-DX1.A5CDF9E0-2F77-465F-B910-8FA7717F3E16_001__pathaware2048__mag_20p0__gx_12__gy_68__to_hpv_neg_concepts__top32/generated.png",
        "sourceSha256": "7b1d24f7847b6b189fd4249daf970cc67685f138b637a18fbfcd2ca4a44c6bec",
        "counterfactualSha256": "aaeecab1802f32a229800dcbc65833e88bb5fb97727d18def0282b384d426714",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-04-original.webp",
            "sha256": "d61402fff3a14b6897cda333dad3be0b39c1716552fda00fcd1b1d6a8dad57ef",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-04-counterfactual.webp",
            "sha256": "7b22148faf62bcf156fab28ba9c53d9db2b9bf8d142be9f67bab5b62599bdc3d",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-04-pair.webp",
            "sha256": "edc0ba1a8be136a2e855545dda14449f5bd6ba7394cefa70936104167f9791cd",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "HNSCC_hpv_pos_to_hpv_neg-04",
      "original": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-04-original.webp",
      "counterfactual": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-04-counterfactual.webp",
      "thumbnail": "./assets/gallery/hnscc-hpv-pos-to-hpv-neg-04-pair.webp"
    },
    {
      "id": "kirc-normal-to-tumor-02",
      "task": "KIRC",
      "direction": "normal_to_tumor",
      "title": "Normal-to-tumor concept steering",
      "scope": "region",
      "slide": "TCGA-B2-3924-11A-01-TS1",
      "displaySlide": "TCGA-B2-3924-11A-01-TS1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/normal_to_tumor_after_images_showcase_sae_soft_commit_halo_a0p35_test/kirc_normal_tumor/TCGA-B2-3924-11A-01-TS1__normal_to_tumor__mag_20p0__gx_78__gy_3__to_tumor_concepts__attn_frac_0p50/run_manifest.json",
        "regionId": "TCGA-B2-3924-11A-01-TS1__normal_to_tumor__mag_20p0__gx_78__gy_3",
        "policy": "configs/edit_policies/showcase_best.json",
        "sourceImage": "paper_outputs/normal_to_tumor_after_images_showcase_sae_soft_commit_halo_a0p35_test/kirc_normal_tumor/TCGA-B2-3924-11A-01-TS1__normal_to_tumor__mag_20p0__gx_78__gy_3__to_tumor_concepts__attn_frac_0p50/source_region_actual.png",
        "counterfactualImage": "paper_outputs/normal_to_tumor_after_images_showcase_sae_soft_commit_halo_a0p35_test/kirc_normal_tumor/TCGA-B2-3924-11A-01-TS1__normal_to_tumor__mag_20p0__gx_78__gy_3__to_tumor_concepts__attn_frac_0p50/generated.png",
        "sourceSha256": "9c8fb10d508e23ac2e660aac32559c22d075b898ef5ce1dbe783eceef746625c",
        "counterfactualSha256": "1061e9302875549f4716fd7b02653b57ebfd210d8b7f71a29124c6ed733b8a4b",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/kirc-normal-to-tumor-02-original.webp",
            "sha256": "57696c71ee696906aeb98416f8e2f6c6c84219d8b71bd11dc8a69ee06222542e",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/kirc-normal-to-tumor-02-counterfactual.webp",
            "sha256": "26c9b0044172d000e2aed44bc690b389184afa53b2935e975d9c6b53d3e57ac5",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/kirc-normal-to-tumor-02-pair.webp",
            "sha256": "6eb41556991573eba80efdc7c0b2c9e8bc4f584d2ae6e12cced3d125b7478395",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "KIRC_normal_to_tumor-02",
      "original": "./assets/gallery/kirc-normal-to-tumor-02-original.webp",
      "counterfactual": "./assets/gallery/kirc-normal-to-tumor-02-counterfactual.webp",
      "thumbnail": "./assets/gallery/kirc-normal-to-tumor-02-pair.webp"
    },
    {
      "id": "luad-normal-to-tumor-01",
      "task": "LUAD",
      "direction": "normal_to_tumor",
      "title": "Normal-to-tumor concept steering",
      "scope": "region",
      "slide": "TCGA-44-4112-11A-02-TSB",
      "displaySlide": "TCGA-44-4112-11A-02-TSB",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 16,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/visual_perturbation_paper_5slides/generated_ours/luad_normal_tumor/normal_to_tumor/predtrans__TCGA-44-4112-11A-02-TSB__normal_to_tumor__mag_20p0__gx_110__gy_6__normal_to_tumor__attention__cells_016/run_manifest.json",
        "regionId": "TCGA-44-4112-11A-02-TSB__normal_to_tumor__mag_20p0__gx_110__gy_6",
        "policy": "configs/edit_policies/transition_ablation/09_full_window_regen_center_preserve_outer.json",
        "sourceImage": "paper_outputs/visual_perturbation_paper_5slides/generated_ours/luad_normal_tumor/normal_to_tumor/predtrans__TCGA-44-4112-11A-02-TSB__normal_to_tumor__mag_20p0__gx_110__gy_6__normal_to_tumor__attention__cells_016/source_region_actual.png",
        "counterfactualImage": "paper_outputs/visual_perturbation_paper_5slides/generated_ours/luad_normal_tumor/normal_to_tumor/predtrans__TCGA-44-4112-11A-02-TSB__normal_to_tumor__mag_20p0__gx_110__gy_6__normal_to_tumor__attention__cells_016/generated.png",
        "sourceSha256": "931da4d0e7cac07baa2f0f9f91a5631ff4fc36c5ce3dd521eac3b023e1bc0f52",
        "counterfactualSha256": "5e5526b65c651db52dabc7011d7cf9bf0c6d2accfc1f33a1451e087664d238f8",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/luad-normal-to-tumor-01-original.webp",
            "sha256": "38465de1310853127e033b51ef20315fab1d67f103b9bad14a8d93304dbc4427",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/luad-normal-to-tumor-01-counterfactual.webp",
            "sha256": "2ac66268a339e2977f7be5b0ee71f1d2a27164347918b17eae01b4cedbb96ee2",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/luad-normal-to-tumor-01-pair.webp",
            "sha256": "74c121cfffc8ae649f051fb898e06534758d7110281d67582a67db5528233362",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "LUAD_normal_to_tumor-01",
      "original": "./assets/gallery/luad-normal-to-tumor-01-original.webp",
      "counterfactual": "./assets/gallery/luad-normal-to-tumor-01-counterfactual.webp",
      "thumbnail": "./assets/gallery/luad-normal-to-tumor-01-pair.webp"
    },
    {
      "id": "lung-luad-to-lusc-03",
      "task": "LUNG",
      "direction": "luad_to_lusc",
      "title": "Lung adenocarcinoma to squamous concepts",
      "scope": "region",
      "slide": "TCGA-38-4625-01Z-00-DX1",
      "displaySlide": "TCGA-38-4625-01Z-00-DX1",
      "description": "A saved lung subtype intervention on one tissue region, with recorded whole-slide scores after generated target-cell features were reinserted into the slide feature bag.",
      "evidenceNote": "The displayed image is a region; the recorded probability is a whole-slide classifier response. It is not a regional classifier score or an unbiased performance estimate.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 64,
      "score": {
        "label": "P(LUSC)",
        "source": 0.0009637209004722536,
        "edited": 0.9952497482299805,
        "scope": "Whole-slide classifier",
        "dataSource": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/prediction_shift_by_run.csv",
        "cellCount": 64,
        "note": "Whole-slide score after replacing generated target-cell features; displayed tissue is one edited region."
      },
      "provenance": {
        "manifest": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/generated/cells_64/TCGA-38-4625-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_16__gy_21__to_lusc_concepts__cells_64/run_manifest.json",
        "regionId": "TCGA-38-4625-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_16__gy_21",
        "policy": "configs/edit_policies/showcase_best.json",
        "sourceImage": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/generated/cells_64/TCGA-38-4625-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_16__gy_21__to_lusc_concepts__cells_64/source_region_actual.png",
        "counterfactualImage": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/generated/cells_64/TCGA-38-4625-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_16__gy_21__to_lusc_concepts__cells_64/generated.png",
        "sourceSha256": "2f8eeddbe4c042edd6b85f7ba991fc59ef797116b19c1c674ebd22e6bb349d5d",
        "counterfactualSha256": "e4aaf7a3613c2a205bec2f522ad113305fb5a75ae19aa6f0c44dff3cee55401c",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/lung-luad-to-lusc-03-original.webp",
            "sha256": "6844fcd2600b29cd5ffd51d99a035e07c145fbb17cdea806661bb84e8123efd3",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/lung-luad-to-lusc-03-counterfactual.webp",
            "sha256": "8d941fd7cc308106953662306fcb525d4ee05b3ce7b1b256c1a1732063238006",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/lung-luad-to-lusc-03-pair.webp",
            "sha256": "d0dc8b4e00c74834bcdcab57d93b0e7bdb71df7f366c3dd555ed5aa79a0b8c7d",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "LUNG_luad_to_lusc-03",
      "original": "./assets/gallery/lung-luad-to-lusc-03-original.webp",
      "counterfactual": "./assets/gallery/lung-luad-to-lusc-03-counterfactual.webp",
      "thumbnail": "./assets/gallery/lung-luad-to-lusc-03-pair.webp"
    },
    {
      "id": "lung-luad-to-lusc-04",
      "task": "LUNG",
      "direction": "luad_to_lusc",
      "title": "Lung adenocarcinoma to squamous concepts",
      "scope": "region",
      "slide": "TCGA-38-4632-01Z-00-DX1",
      "displaySlide": "TCGA-38-4632-01Z-00-DX1",
      "description": "A saved lung subtype intervention on one tissue region, with recorded whole-slide scores after generated target-cell features were reinserted into the slide feature bag.",
      "evidenceNote": "The displayed image is a region; the recorded probability is a whole-slide classifier response. It is not a regional classifier score or an unbiased performance estimate.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 64,
      "score": {
        "label": "P(LUSC)",
        "source": 0.05394408479332924,
        "edited": 0.9984436631202698,
        "scope": "Whole-slide classifier",
        "dataSource": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/prediction_shift_by_run.csv",
        "cellCount": 64,
        "note": "Whole-slide score after replacing generated target-cell features; displayed tissue is one edited region."
      },
      "provenance": {
        "manifest": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/generated/cells_64/TCGA-38-4632-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_29__gy_55__to_lusc_concepts__cells_64/run_manifest.json",
        "regionId": "TCGA-38-4632-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_29__gy_55",
        "policy": "configs/edit_policies/showcase_best.json",
        "sourceImage": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/generated/cells_64/TCGA-38-4632-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_29__gy_55__to_lusc_concepts__cells_64/source_region_actual.png",
        "counterfactualImage": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/generated/cells_64/TCGA-38-4632-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_29__gy_55__to_lusc_concepts__cells_64/generated.png",
        "sourceSha256": "968018a84781ac86f7e0e181832f3fa88e03d8234051667e1e1fb958baff5a95",
        "counterfactualSha256": "d93703df26f976543a5c101d1f7d71338d8531cff79b8544273848cf919df204",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/lung-luad-to-lusc-04-original.webp",
            "sha256": "526200d83038e55dd10e81fd69decc1e50002437093bf22ebadd546203fd3a2f",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/lung-luad-to-lusc-04-counterfactual.webp",
            "sha256": "a8387f02582e4ce78da44695ffa787654bf0e7032c6540b7f0f97cb1ee6166a9",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/lung-luad-to-lusc-04-pair.webp",
            "sha256": "e11e91a27a320945e7e1cc0b572687d34733497d19dc9ed1a7760afe54ea1ac6",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "LUNG_luad_to_lusc-04",
      "original": "./assets/gallery/lung-luad-to-lusc-04-original.webp",
      "counterfactual": "./assets/gallery/lung-luad-to-lusc-04-counterfactual.webp",
      "thumbnail": "./assets/gallery/lung-luad-to-lusc-04-pair.webp"
    },
    {
      "id": "lung-luad-to-lusc-05",
      "task": "LUNG",
      "direction": "luad_to_lusc",
      "title": "Lung adenocarcinoma to squamous concepts",
      "scope": "region",
      "slide": "TCGA-44-3917-01Z-00-DX1",
      "displaySlide": "TCGA-44-3917-01Z-00-DX1",
      "description": "A saved lung subtype intervention on one tissue region, with recorded whole-slide scores after generated target-cell features were reinserted into the slide feature bag.",
      "evidenceNote": "The displayed image is a region; the recorded probability is a whole-slide classifier response. It is not a regional classifier score or an unbiased performance estimate.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 64,
      "score": {
        "label": "P(LUSC)",
        "source": 0.0032165334559977055,
        "edited": 0.9983429908752441,
        "scope": "Whole-slide classifier",
        "dataSource": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/prediction_shift_by_run.csv",
        "cellCount": 64,
        "note": "Whole-slide score after replacing generated target-cell features; displayed tissue is one edited region."
      },
      "provenance": {
        "manifest": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/generated/cells_64/TCGA-44-3917-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_45__gy_8__to_lusc_concepts__cells_64/run_manifest.json",
        "regionId": "TCGA-44-3917-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_45__gy_8",
        "policy": "configs/edit_policies/showcase_best.json",
        "sourceImage": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/generated/cells_64/TCGA-44-3917-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_45__gy_8__to_lusc_concepts__cells_64/source_region_actual.png",
        "counterfactualImage": "artifacts/luad_to_lusc_cell_budget_showcase_best_10slides/generated/cells_64/TCGA-44-3917-01Z-00-DX1__luad_to_lusc__mag_20p0__gx_45__gy_8__to_lusc_concepts__cells_64/generated.png",
        "sourceSha256": "18a4eb04eb564548ee4968bf9e90142c01cb638094e7cb737c29dd72ebf65d53",
        "counterfactualSha256": "cbe13a4e74b8d015e42d38b7e5aa00c1440d4a8984c6ba3bf60212d62c5eb09d",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/lung-luad-to-lusc-05-original.webp",
            "sha256": "cdc535fe2b07eb9eb4e444c1db664daba0177aa743c5f9d7e5f606c821d12e07",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/lung-luad-to-lusc-05-counterfactual.webp",
            "sha256": "c83ab3a5c1b6a6d23d7d28bed7e5dffacc8df4d23816153abe524c85bb998872",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/lung-luad-to-lusc-05-pair.webp",
            "sha256": "7ed2b58f52496ed7b0622dd1d74f002db186671956e75be1197c6c6705b87aa6",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "LUNG_luad_to_lusc-05",
      "original": "./assets/gallery/lung-luad-to-lusc-05-original.webp",
      "counterfactual": "./assets/gallery/lung-luad-to-lusc-05-counterfactual.webp",
      "thumbnail": "./assets/gallery/lung-luad-to-lusc-05-pair.webp"
    },
    {
      "id": "prad-well-to-p4-01",
      "task": "PRAD",
      "direction": "well_to_p4",
      "title": "Well-formed glands to pattern 4 concepts",
      "scope": "region",
      "slide": "TCGA-HC-7075-01Z-00-DX1",
      "displaySlide": "TCGA-HC-7075-01Z-00-DX1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/visual_perturbation_paper_5slides/generated_ours/prad_morphology_group/well_to_p4/predtrans__TCGA-HC-7075-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_4_cribriform_poorly_formed_fused__mag_20p0__gx_37__gy_5__well_to_p4__attention__cells_032/run_manifest.json",
        "regionId": "TCGA-HC-7075-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_4_cribriform_poorly_formed_fused__mag_20p0__gx_37__gy_5",
        "policy": "configs/edit_policies/transition_ablation/09_full_window_regen_center_preserve_outer.json",
        "sourceImage": "paper_outputs/visual_perturbation_paper_5slides/generated_ours/prad_morphology_group/well_to_p4/predtrans__TCGA-HC-7075-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_4_cribriform_poorly_formed_fused__mag_20p0__gx_37__gy_5__well_to_p4__attention__cells_032/source_region_actual.png",
        "counterfactualImage": "paper_outputs/visual_perturbation_paper_5slides/generated_ours/prad_morphology_group/well_to_p4/predtrans__TCGA-HC-7075-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_4_cribriform_poorly_formed_fused__mag_20p0__gx_37__gy_5__well_to_p4__attention__cells_032/generated.png",
        "sourceSha256": "33f00a21e7cefcb83d6a5157bd5d1158e6427fdb4db4757476ae77b651b09657",
        "counterfactualSha256": "66823670c5e638e411e3f43e3d3c19aa9d176d4dfb92be1bbd246b716483e653",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/prad-well-to-p4-01-original.webp",
            "sha256": "b8e3022032165e78c86eeba043217b54d064b696fe9934f084541a633e9925ec",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-well-to-p4-01-counterfactual.webp",
            "sha256": "46514f7da54224a11c75a10562acbd28e44a9428a995dc834b5e96da19804f1b",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-well-to-p4-01-pair.webp",
            "sha256": "3aefef585477deb5f0fa694046eabf963cfec4323f84c92aed43f0b592d8f954",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "PRAD_well_to_p4-01",
      "original": "./assets/gallery/prad-well-to-p4-01-original.webp",
      "counterfactual": "./assets/gallery/prad-well-to-p4-01-counterfactual.webp",
      "thumbnail": "./assets/gallery/prad-well-to-p4-01-pair.webp"
    },
    {
      "id": "prad-well-to-p4-03",
      "task": "PRAD",
      "direction": "well_to_p4",
      "title": "Well-formed glands to pattern 4 concepts",
      "scope": "region",
      "slide": "TCGA-V1-A9OQ-01Z-00-DX1",
      "displaySlide": "TCGA-V1-A9OQ-01Z-00-DX1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/well_to_p4/TCGA-V1-A9OQ-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_4_cribriform_poorly_formed_fused__mag_20p0__gx_81__gy_161__to_pattern_4_cribriform_poorly_formed_fused_concepts__top32/run_manifest.json",
        "regionId": "TCGA-V1-A9OQ-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_4_cribriform_poorly_formed_fused__mag_20p0__gx_81__gy_161",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/well_to_p4/TCGA-V1-A9OQ-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_4_cribriform_poorly_formed_fused__mag_20p0__gx_81__gy_161__to_pattern_4_cribriform_poorly_formed_fused_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/well_to_p4/TCGA-V1-A9OQ-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_4_cribriform_poorly_formed_fused__mag_20p0__gx_81__gy_161__to_pattern_4_cribriform_poorly_formed_fused_concepts__top32/generated.png",
        "sourceSha256": "cd7701db74d2b548689d495eace07b520e67ce05536d178971a6ee366b043273",
        "counterfactualSha256": "afb1fd2b327b1de474c46180eb6a8ae9f5d57207c5c6d5eac800c36683146b86",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/prad-well-to-p4-03-original.webp",
            "sha256": "a2d640a34796eae7024f37ce704070d6d92006b9ab0273bce0cdc2cf9ef9b388",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-well-to-p4-03-counterfactual.webp",
            "sha256": "7dd6cfb7856e89c9498dfd1b3489c2801924098c17e7cff34ccf1500f61e7588",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-well-to-p4-03-pair.webp",
            "sha256": "00268c8ed224e7fca53a4b4726d518d7343a59421d39f380388d7703af0067c3",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "PRAD_well_to_p4-03",
      "original": "./assets/gallery/prad-well-to-p4-03-original.webp",
      "counterfactual": "./assets/gallery/prad-well-to-p4-03-counterfactual.webp",
      "thumbnail": "./assets/gallery/prad-well-to-p4-03-pair.webp"
    },
    {
      "id": "prad-well-to-p4-04",
      "task": "PRAD",
      "direction": "well_to_p4",
      "title": "Well-formed glands to pattern 4 concepts",
      "scope": "region",
      "slide": "TCGA-V1-A9OT-01Z-00-DX1",
      "displaySlide": "TCGA-V1-A9OT-01Z-00-DX1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 30,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy11_contiguous_chunk_soft_edge_same_cases/prad_morphology_group/well_to_p4/TCGA-V1-A9OT-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_4_cribriform_poorly_formed_fused__mag_20p0__gx_174__gy_98__to_pattern_4_concepts__contig30_edge0p6/run_manifest.json",
        "regionId": "TCGA-V1-A9OT-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_4_cribriform_poorly_formed_fused__mag_20p0__gx_174__gy_98",
        "policy": "configs/edit_policies/transition_ablation/11_contiguous_chunk_soft_edge.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy11_contiguous_chunk_soft_edge_same_cases/prad_morphology_group/well_to_p4/TCGA-V1-A9OT-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_4_cribriform_poorly_formed_fused__mag_20p0__gx_174__gy_98__to_pattern_4_concepts__contig30_edge0p6/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy11_contiguous_chunk_soft_edge_same_cases/prad_morphology_group/well_to_p4/TCGA-V1-A9OT-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_4_cribriform_poorly_formed_fused__mag_20p0__gx_174__gy_98__to_pattern_4_concepts__contig30_edge0p6/generated.png",
        "sourceSha256": "516b03d62095537c87bb2af0788c7102ea31dbb6f96e1dc9932b188962fb6410",
        "counterfactualSha256": "ca70257d7608d379307bd1b5d3321d32048f9dcbeb8fc251e41d9e108ce76661",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/prad-well-to-p4-04-original.webp",
            "sha256": "609c37312302136455426b2f1e98581674887befd719cbfe1431d38396f562ab",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-well-to-p4-04-counterfactual.webp",
            "sha256": "98a2d5daf484eb3e01d4dbcd67b77709bff97a0240cb26840a2739a2b1365ce5",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-well-to-p4-04-pair.webp",
            "sha256": "9141ac2b9fe27c963aa2249cb7da617eadd8df3abae42d7d6b4e74152c358ef0",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "PRAD_well_to_p4-04",
      "original": "./assets/gallery/prad-well-to-p4-04-original.webp",
      "counterfactual": "./assets/gallery/prad-well-to-p4-04-counterfactual.webp",
      "thumbnail": "./assets/gallery/prad-well-to-p4-04-pair.webp"
    },
    {
      "id": "prad-well-to-p5-01",
      "task": "PRAD",
      "direction": "well_to_p5",
      "title": "Well-formed glands to pattern 5 concepts",
      "scope": "region",
      "slide": "TCGA-HC-7075-01Z-00-DX1",
      "displaySlide": "TCGA-HC-7075-01Z-00-DX1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/well_to_p5/TCGA-HC-7075-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_5_solid_single_necrosis__mag_20p0__gx_21__gy_6__to_pattern_5_solid_single_necrosis_concepts__top32/run_manifest.json",
        "regionId": "TCGA-HC-7075-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_5_solid_single_necrosis__mag_20p0__gx_21__gy_6",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/well_to_p5/TCGA-HC-7075-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_5_solid_single_necrosis__mag_20p0__gx_21__gy_6__to_pattern_5_solid_single_necrosis_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/well_to_p5/TCGA-HC-7075-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_5_solid_single_necrosis__mag_20p0__gx_21__gy_6__to_pattern_5_solid_single_necrosis_concepts__top32/generated.png",
        "sourceSha256": "98de4294f9b625f02a053a19ab7afff7844f7e2a9962918b0d3e1d510ba24d56",
        "counterfactualSha256": "63938f7805a91a21b15bc3e6c4e47e5c4e5c611c8351d8ee0d05c99e25edab63",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/prad-well-to-p5-01-original.webp",
            "sha256": "5ecfb1d4fd2c2790cad205c2b6d2efa626621c815dd2412cb1c5ec8aa639263e",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-well-to-p5-01-counterfactual.webp",
            "sha256": "e2daa8d7ea81896031513daba9db953bc0d2ecaacf6a03441b5a8823ac921493",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-well-to-p5-01-pair.webp",
            "sha256": "abdf3d176142dc3efd66027b8b330d61acf36b9c22b2de3e2e2e6f80ef2fc620",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "PRAD_well_to_p5-01",
      "original": "./assets/gallery/prad-well-to-p5-01-original.webp",
      "counterfactual": "./assets/gallery/prad-well-to-p5-01-counterfactual.webp",
      "thumbnail": "./assets/gallery/prad-well-to-p5-01-pair.webp"
    },
    {
      "id": "prad-well-to-p5-02",
      "task": "PRAD",
      "direction": "well_to_p5",
      "title": "Well-formed glands to pattern 5 concepts",
      "scope": "region",
      "slide": "TCGA-V1-A9OQ-01Z-00-DX1",
      "displaySlide": "TCGA-V1-A9OQ-01Z-00-DX1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/well_to_p5/TCGA-V1-A9OQ-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_5_solid_single_necrosis__mag_20p0__gx_81__gy_161__to_pattern_5_solid_single_necrosis_concepts__top32/run_manifest.json",
        "regionId": "TCGA-V1-A9OQ-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_5_solid_single_necrosis__mag_20p0__gx_81__gy_161",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/well_to_p5/TCGA-V1-A9OQ-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_5_solid_single_necrosis__mag_20p0__gx_81__gy_161__to_pattern_5_solid_single_necrosis_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/well_to_p5/TCGA-V1-A9OQ-01Z-00-DX1__pattern_1_3_well_formed_to_pattern_5_solid_single_necrosis__mag_20p0__gx_81__gy_161__to_pattern_5_solid_single_necrosis_concepts__top32/generated.png",
        "sourceSha256": "cd7701db74d2b548689d495eace07b520e67ce05536d178971a6ee366b043273",
        "counterfactualSha256": "06b8f7b7ffd552696c68c040b3c77512b2c0f1f6f4806003706701ef490320cf",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/prad-well-to-p5-02-original.webp",
            "sha256": "a2d640a34796eae7024f37ce704070d6d92006b9ab0273bce0cdc2cf9ef9b388",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-well-to-p5-02-counterfactual.webp",
            "sha256": "002e8ddce703a84c94fd9fb3615e2234ab1edd1daf15148d86f51e7a6cdf0c77",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-well-to-p5-02-pair.webp",
            "sha256": "f88819c8694f5e0b4d83e5fc6a5702777088f4b8a96c7728ade9c287eef9922a",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "PRAD_well_to_p5-02",
      "original": "./assets/gallery/prad-well-to-p5-02-original.webp",
      "counterfactual": "./assets/gallery/prad-well-to-p5-02-counterfactual.webp",
      "thumbnail": "./assets/gallery/prad-well-to-p5-02-pair.webp"
    },
    {
      "id": "prad-p4-to-p5-02",
      "task": "PRAD",
      "direction": "p4_to_p5",
      "title": "Pattern 4 to pattern 5 concepts",
      "scope": "region",
      "slide": "TCGA-XK-AAIR-01Z-00-DX1",
      "displaySlide": "TCGA-XK-AAIR-01Z-00-DX1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/p4_to_p5/TCGA-XK-AAIR-01Z-00-DX1__pattern_4_cribriform_poorly_formed_fused_to_pattern_5_solid_single_necrosis__mag_20p0__gx_12__gy_17__to_pattern_5_solid_single_necrosis_concepts__top32/run_manifest.json",
        "regionId": "TCGA-XK-AAIR-01Z-00-DX1__pattern_4_cribriform_poorly_formed_fused_to_pattern_5_solid_single_necrosis__mag_20p0__gx_12__gy_17",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/p4_to_p5/TCGA-XK-AAIR-01Z-00-DX1__pattern_4_cribriform_poorly_formed_fused_to_pattern_5_solid_single_necrosis__mag_20p0__gx_12__gy_17__to_pattern_5_solid_single_necrosis_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/p4_to_p5/TCGA-XK-AAIR-01Z-00-DX1__pattern_4_cribriform_poorly_formed_fused_to_pattern_5_solid_single_necrosis__mag_20p0__gx_12__gy_17__to_pattern_5_solid_single_necrosis_concepts__top32/generated.png",
        "sourceSha256": "221980fc73136850c98f582e65e281f432619f7067dcaaefe37f25575490a334",
        "counterfactualSha256": "ef843f8b5a610be57484f241be720e41e738f53eaf14a1b05d15af87d045d723",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/prad-p4-to-p5-02-original.webp",
            "sha256": "da250012dbda84f6392189e80a652a2d1ba03ceb3e82cdd29252628cabfd7851",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-p4-to-p5-02-counterfactual.webp",
            "sha256": "30dd3ca15e32f8e8604ad6cf6fd9af857ef891bdb9a3605dd2216606c328423d",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-p4-to-p5-02-pair.webp",
            "sha256": "b4e1003ef6e472bd18d71be187b25c64f751beb08910db3d7e51a2d929df6afe",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "PRAD_p4_to_p5-02",
      "original": "./assets/gallery/prad-p4-to-p5-02-original.webp",
      "counterfactual": "./assets/gallery/prad-p4-to-p5-02-counterfactual.webp",
      "thumbnail": "./assets/gallery/prad-p4-to-p5-02-pair.webp"
    },
    {
      "id": "prad-p4-to-p5-04",
      "task": "PRAD",
      "direction": "p4_to_p5",
      "title": "Pattern 4 to pattern 5 concepts",
      "scope": "region",
      "slide": "TCGA-EJ-5532-01Z-00-DX1",
      "displaySlide": "TCGA-EJ-5532-01Z-00-DX1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 32,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/p4_to_p5/TCGA-EJ-5532-01Z-00-DX1__pattern_4_cribriform_poorly_formed_fused_to_pattern_5_solid_single_necrosis__mag_20p0__gx_75__gy_112__to_pattern_5_solid_single_necrosis_concepts__top32/run_manifest.json",
        "regionId": "TCGA-EJ-5532-01Z-00-DX1__pattern_4_cribriform_poorly_formed_fused_to_pattern_5_solid_single_necrosis__mag_20p0__gx_75__gy_112",
        "policy": "configs/edit_policies/transition_ablation/10_support_cell_soft_commit.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/p4_to_p5/TCGA-EJ-5532-01Z-00-DX1__pattern_4_cribriform_poorly_formed_fused_to_pattern_5_solid_single_necrosis__mag_20p0__gx_75__gy_112__to_pattern_5_solid_single_necrosis_concepts__top32/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy10_top32_attention/prad_morphology_group/p4_to_p5/TCGA-EJ-5532-01Z-00-DX1__pattern_4_cribriform_poorly_formed_fused_to_pattern_5_solid_single_necrosis__mag_20p0__gx_75__gy_112__to_pattern_5_solid_single_necrosis_concepts__top32/generated.png",
        "sourceSha256": "1a97da885a38618f1f81a60a8d5d7d6461da7d3da88476cc959884f8a9cb0096",
        "counterfactualSha256": "b7553f6a918cd2812a8b66f4d0de4e29f250aaa9d7615fce8f38614536338026",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/prad-p4-to-p5-04-original.webp",
            "sha256": "2d46711a004f21308602f8359da1547a7ce332bae94aa135f3cd9c034bec2d1e",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-p4-to-p5-04-counterfactual.webp",
            "sha256": "4eac283244ecba7a5edf5ba91eec62fccfe0ba9cee56dd2d5d609c612b68fa3c",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-p4-to-p5-04-pair.webp",
            "sha256": "ed1f56c89c08707edec41c88d7f44fef60626393bc280bff2019b8a72166281e",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "PRAD_p4_to_p5-04",
      "original": "./assets/gallery/prad-p4-to-p5-04-original.webp",
      "counterfactual": "./assets/gallery/prad-p4-to-p5-04-counterfactual.webp",
      "thumbnail": "./assets/gallery/prad-p4-to-p5-04-pair.webp"
    },
    {
      "id": "prad-p4-to-p5-07",
      "task": "PRAD",
      "direction": "p4_to_p5",
      "title": "Pattern 4 to pattern 5 concepts",
      "scope": "region",
      "slide": "TCGA-HC-8256-01Z-00-DX1",
      "displaySlide": "TCGA-HC-8256-01Z-00-DX1",
      "description": "A saved concept-directed tissue intervention. Compare local morphology, preservation of surrounding context, and any visible edit boundaries.",
      "evidenceNote": "Qualitative example. No classifier scores are attached to this exact view, so a prediction flip is not claimed. Visual selection is preliminary and is not an independent pathology review.",
      "dimensions": [
        2048,
        2048
      ],
      "fullCanvasDimensions": [
        2048,
        2048
      ],
      "selectedCellCount": 29,
      "score": null,
      "provenance": {
        "manifest": "paper_outputs/counterfactual_comparison_region_sets/policy11_contiguous_chunk_soft_edge_same_cases/prad_morphology_group/p4_to_p5/TCGA-HC-8256-01Z-00-DX1__pattern_4_cribriform_poorly_formed_fused_to_pattern_5_solid_single_necrosis__mag_20p0__gx_89__gy_64__to_pattern_5_concepts__contig29_edge0p6/run_manifest.json",
        "regionId": "TCGA-HC-8256-01Z-00-DX1__pattern_4_cribriform_poorly_formed_fused_to_pattern_5_solid_single_necrosis__mag_20p0__gx_89__gy_64",
        "policy": "configs/edit_policies/transition_ablation/11_contiguous_chunk_soft_edge.json",
        "sourceImage": "paper_outputs/counterfactual_comparison_region_sets/policy11_contiguous_chunk_soft_edge_same_cases/prad_morphology_group/p4_to_p5/TCGA-HC-8256-01Z-00-DX1__pattern_4_cribriform_poorly_formed_fused_to_pattern_5_solid_single_necrosis__mag_20p0__gx_89__gy_64__to_pattern_5_concepts__contig29_edge0p6/source_region_actual.png",
        "counterfactualImage": "paper_outputs/counterfactual_comparison_region_sets/policy11_contiguous_chunk_soft_edge_same_cases/prad_morphology_group/p4_to_p5/TCGA-HC-8256-01Z-00-DX1__pattern_4_cribriform_poorly_formed_fused_to_pattern_5_solid_single_necrosis__mag_20p0__gx_89__gy_64__to_pattern_5_concepts__contig29_edge0p6/generated.png",
        "sourceSha256": "c4e553e8702b1d135b311ab91af54da6ce268907c4441f5a12217052c0a4c758",
        "counterfactualSha256": "274880ccd2d01ffd5d1a02c43993bceca322165d6d74eedd005f29d08c194f1e",
        "sourceDimensions": [
          2048,
          2048
        ],
        "sourceCanvasDimensions": [
          2048,
          2048
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/prad-p4-to-p5-07-original.webp",
            "sha256": "5019a2b6ea7c8eda369d08e85ec196841058abe2c72eecafe38249c62a420d13",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-p4-to-p5-07-counterfactual.webp",
            "sha256": "cf3ec60c01debf424c9e1d22e8d31fc18b4bc90c771c4bcce902ed9de2eb428d",
            "dimensions": [
              1100,
              1100
            ]
          },
          {
            "path": "./assets/gallery/prad-p4-to-p5-07-pair.webp",
            "sha256": "1f13cdaefe8800df17502e2fc8a9a3106623181b5728f9ace4db38eacd52825a",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "PRAD_p4_to_p5-07",
      "original": "./assets/gallery/prad-p4-to-p5-07-original.webp",
      "counterfactual": "./assets/gallery/prad-p4-to-p5-07-counterfactual.webp",
      "thumbnail": "./assets/gallery/prad-p4-to-p5-07-pair.webp"
    },
    {
      "id": "wsi-brca-01",
      "task": "BRCA",
      "direction": "normal_to_tumor",
      "title": "Normal-to-tumor concept steering",
      "scope": "whole-slide",
      "slide": "TCGA-BH-A0DZ-11A-02-BSB",
      "displaySlide": "TCGA-BH-A0DZ-11A-02-BSB",
      "description": "A saved whole-slide progressive edit, displayed as a downsampled overview. Local generation windows share a global canvas.",
      "evidenceNote": "This exact slide/budget has a matching saved classifier record. The preview may expose grid or commit boundaries; inspect them before selecting a publication figure. This selected example is not an aggregate performance estimate.",
      "dimensions": [
        4096,
        1911
      ],
      "fullCanvasDimensions": [
        30720,
        14336
      ],
      "selectedCellCount": 436,
      "score": {
        "label": "P(tumor)",
        "source": 0.0038586431182920933,
        "edited": 0.9528170228004456,
        "scope": "Whole-slide classifier",
        "dataSource": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/queue_20261028/current_cohort_scores.csv",
        "note": "Recorded score for this exact budget and slide; images show saved downsampled whole-slide previews."
      },
      "provenance": {
        "manifest": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/brca_normal_tumor/slides/TCGA-BH-A0DZ-11A-02-BSB/budgets/frac_1/global_progressive/run_manifest.json",
        "regionId": "TCGA-BH-A0DZ-11A-02-BSB__frac_1",
        "policy": "configs/edit_policies/global_progressive_best.json",
        "sourceImage": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/brca_normal_tumor/slides/TCGA-BH-A0DZ-11A-02-BSB/budgets/frac_1/global_progressive/source_global_whole_slide_preview.png",
        "counterfactualImage": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/brca_normal_tumor/slides/TCGA-BH-A0DZ-11A-02-BSB/budgets/frac_1/global_progressive/generated_global_whole_slide_preview.png",
        "sourceSha256": "3a4136b18352e2fe53c398981de5569630ae75b598c31f98afae9dd4d02d870f",
        "counterfactualSha256": "7f5cddbb505eb49f14b0b9364f68ff663a5770d23e6805fedf5019e22034d496",
        "sourceDimensions": [
          4096,
          1911
        ],
        "sourceCanvasDimensions": [
          30720,
          14336
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/wsi-brca-01-original.webp",
            "sha256": "44d30403342c3da4e00296471501d97c3c692cb50c3977302e309fe5e054b844",
            "dimensions": [
              1100,
              513
            ]
          },
          {
            "path": "./assets/gallery/wsi-brca-01-counterfactual.webp",
            "sha256": "cabcc9a59eebb4be0354584ebc3d53dc3ef5aa19194d78ab5b7a353745d1ab08",
            "dimensions": [
              1100,
              513
            ]
          },
          {
            "path": "./assets/gallery/wsi-brca-01-pair.webp",
            "sha256": "d36a6ab6fd2112cdc5de8b8eb1a3f33d75c9849b023b7e31daa9f87cf4ad6a96",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "WSI_BRCA-01",
      "original": "./assets/gallery/wsi-brca-01-original.webp",
      "counterfactual": "./assets/gallery/wsi-brca-01-counterfactual.webp",
      "thumbnail": "./assets/gallery/wsi-brca-01-pair.webp",
      "budget": "frac_1"
    },
    {
      "id": "wsi-kirc-01",
      "task": "KIRC",
      "direction": "normal_to_tumor",
      "title": "Normal-to-tumor concept steering",
      "scope": "whole-slide",
      "slide": "TCGA-A3-3374-11A-01-TS1",
      "displaySlide": "TCGA-A3-3374-11A-01-TS1",
      "description": "A saved whole-slide progressive edit, displayed as a downsampled overview. Local generation windows share a global canvas.",
      "evidenceNote": "This exact slide/budget has a matching saved classifier record. The preview may expose grid or commit boundaries; inspect them before selecting a publication figure. This selected example is not an aggregate performance estimate.",
      "dimensions": [
        3641,
        4096
      ],
      "fullCanvasDimensions": [
        16384,
        18432
      ],
      "selectedCellCount": 586,
      "score": {
        "label": "P(tumor)",
        "source": 3.551971894921735e-05,
        "edited": 0.9999576807022095,
        "scope": "Whole-slide classifier",
        "dataSource": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/queue_20261028/current_cohort_scores.csv",
        "note": "Recorded score for this exact budget and slide; images show saved downsampled whole-slide previews."
      },
      "provenance": {
        "manifest": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/kirc_normal_tumor/slides/TCGA-A3-3374-11A-01-TS1/budgets/frac_1/global_progressive/run_manifest.json",
        "regionId": "TCGA-A3-3374-11A-01-TS1__frac_1",
        "policy": "configs/edit_policies/global_progressive_best.json",
        "sourceImage": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/kirc_normal_tumor/slides/TCGA-A3-3374-11A-01-TS1/budgets/frac_1/global_progressive/source_global_whole_slide_preview.png",
        "counterfactualImage": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/kirc_normal_tumor/slides/TCGA-A3-3374-11A-01-TS1/budgets/frac_1/global_progressive/generated_global_whole_slide_preview.png",
        "sourceSha256": "faaebb4d6b9d7ab25874e1a20a788edceceacc50a5cd413c90a61405ace3b80e",
        "counterfactualSha256": "3279ecd95c6c2986b4e490539140ebd2169f2e0e9ca20fa7828e575422df1361",
        "sourceDimensions": [
          3641,
          4096
        ],
        "sourceCanvasDimensions": [
          16384,
          18432
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/wsi-kirc-01-original.webp",
            "sha256": "69405dd7b75c1c1c239613287ae6392ce48a779434bed7199d5de131d305294f",
            "dimensions": [
              978,
              1100
            ]
          },
          {
            "path": "./assets/gallery/wsi-kirc-01-counterfactual.webp",
            "sha256": "d56bfbfe1eeb95ae7ae56a02ab82ea771df4d2fa2ba1f3ad8585594a19a031d4",
            "dimensions": [
              978,
              1100
            ]
          },
          {
            "path": "./assets/gallery/wsi-kirc-01-pair.webp",
            "sha256": "2d15fbdaa158fc073b995ae665286c5a96188d5c36956c77dc8ae8327d022649",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "WSI_KIRC-01",
      "original": "./assets/gallery/wsi-kirc-01-original.webp",
      "counterfactual": "./assets/gallery/wsi-kirc-01-counterfactual.webp",
      "thumbnail": "./assets/gallery/wsi-kirc-01-pair.webp",
      "budget": "frac_1"
    },
    {
      "id": "wsi-luad-02",
      "task": "LUAD",
      "direction": "normal_to_tumor",
      "title": "Normal-to-tumor concept steering",
      "scope": "whole-slide",
      "slide": "TCGA-44-6779-11A-01-TS1",
      "displaySlide": "TCGA-44-6779-11A-01-TS1",
      "description": "A saved whole-slide progressive edit, displayed as a downsampled overview. Local generation windows share a global canvas.",
      "evidenceNote": "This exact slide/budget has a matching saved classifier record. The preview may expose grid or commit boundaries; inspect them before selecting a publication figure. This selected example is not an aggregate performance estimate.",
      "dimensions": [
        4096,
        2731
      ],
      "fullCanvasDimensions": [
        24576,
        16384
      ],
      "selectedCellCount": 648,
      "score": {
        "label": "P(tumor)",
        "source": 0.008610580116510391,
        "edited": 0.9993701577186584,
        "scope": "Whole-slide classifier",
        "dataSource": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/queue_20261028/current_cohort_scores.csv",
        "note": "Recorded score for this exact budget and slide; images show saved downsampled whole-slide previews."
      },
      "provenance": {
        "manifest": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/luad_normal_tumor/slides/TCGA-44-6779-11A-01-TS1/budgets/frac_0p75/global_progressive/run_manifest.json",
        "regionId": "TCGA-44-6779-11A-01-TS1__frac_0p75",
        "policy": "configs/edit_policies/global_progressive_best.json",
        "sourceImage": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/luad_normal_tumor/slides/TCGA-44-6779-11A-01-TS1/budgets/frac_0p75/global_progressive/source_global_whole_slide_preview.png",
        "counterfactualImage": "paper_outputs/whole_slide_global_progressive_transition_all_tasks_v1/luad_normal_tumor/slides/TCGA-44-6779-11A-01-TS1/budgets/frac_0p75/global_progressive/generated_global_whole_slide_preview.png",
        "sourceSha256": "e0c6850bd1d21c5335e22558f720d60ad27d7029e13005b4d3622177498f046d",
        "counterfactualSha256": "3860fe0f8801fa0504b0baac88080fb2b0390b22d18b4415e335c41772aed92f",
        "sourceDimensions": [
          4096,
          2731
        ],
        "sourceCanvasDimensions": [
          24576,
          16384
        ],
        "processing": "RGB conversion, aspect-preserving Lanczos resizing, WebP quality 88. No retouching or tissue generation.",
        "exportedAssets": [
          {
            "path": "./assets/gallery/wsi-luad-02-original.webp",
            "sha256": "38b3f8bd1d895cf291c2b8cff5d56acce07422a1316f81a099f9f3b8453fff43",
            "dimensions": [
              1100,
              733
            ]
          },
          {
            "path": "./assets/gallery/wsi-luad-02-counterfactual.webp",
            "sha256": "4d369166a7bca28777f103a620de583c5112de9f1352de4999a31e6c0ee8654b",
            "dimensions": [
              1100,
              733
            ]
          },
          {
            "path": "./assets/gallery/wsi-luad-02-pair.webp",
            "sha256": "ed9a2dfb15fc3ccd6157711b75ab182281b5625b51d8a431203286865b91a901",
            "dimensions": [
              640,
              320
            ]
          }
        ]
      },
      "reviewCandidateId": "WSI_LUAD-02",
      "original": "./assets/gallery/wsi-luad-02-original.webp",
      "counterfactual": "./assets/gallery/wsi-luad-02-counterfactual.webp",
      "thumbnail": "./assets/gallery/wsi-luad-02-pair.webp",
      "budget": "frac_0p75"
    }
  ]
};
