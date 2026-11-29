window.SCALE_SHOWCASE = {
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
      "selectedCells": [
        [
          3,
          0
        ],
        [
          4,
          0
        ],
        [
          7,
          0
        ],
        [
          3,
          1
        ],
        [
          4,
          1
        ],
        [
          7,
          1
        ],
        [
          3,
          2
        ],
        [
          4,
          2
        ],
        [
          7,
          2
        ],
        [
          3,
          3
        ],
        [
          4,
          3
        ],
        [
          7,
          3
        ],
        [
          2,
          4
        ],
        [
          3,
          4
        ],
        [
          4,
          4
        ],
        [
          7,
          4
        ],
        [
          1,
          5
        ],
        [
          2,
          5
        ],
        [
          7,
          5
        ],
        [
          1,
          6
        ],
        [
          2,
          6
        ],
        [
          3,
          6
        ],
        [
          7,
          6
        ],
        [
          1,
          7
        ],
        [
          2,
          7
        ],
        [
          3,
          7
        ],
        [
          6,
          7
        ],
        [
          7,
          7
        ]
      ],
      "scores": {
        "sourceHpvPositive": 0.9982323050498962,
        "counterfactualHpvPositive": 0.0453057587146759,
        "scope": "regional classifier"
      },
      "policy": "configs/edit_policies/original28_flip.json",
      "caveat": "This is a historical regional showcase, not a whole-slide success rate or a held-out performance estimate.",
      "provenanceUrl": "https://github.com/W8Yi/wsi-cf/blob/main/paper_example/showcase_smoothed28/README.md"
    },
    "coad": {
      "title": "A localized normal-to-tumor intervention",
      "description": "A saved colorectal tissue example steers four central feature cells towards a tumor-associated concept, within a larger region of surrounding tissue.",
      "source": "./assets/coad-source.webp",
      "counterfactual": "./assets/coad-counterfactual.webp",
      "sourceAlt": "Original colorectal tissue region in the normal-to-tumor example",
      "counterfactualAlt": "Saved colorectal counterfactual after tumor-concept steering of four selected cells",
      "direction": "Normal to tumor-associated concept",
      "selectedCells": [
        [
          4,
          4
        ],
        [
          5,
          4
        ],
        [
          4,
          5
        ],
        [
          5,
          5
        ]
      ],
      "scores": null,
      "policy": "configs/edit_policies/transition_ablation/09_full_window_regen_center_preserve_outer.json",
      "caveat": "A qualitative regional example. Classifier scores are not reported for this view; visual change alone does not establish a prediction flip or clinical validity.",
      "provenanceUrl": "./assets/provenance.json"
    }
  },
  "stages": [
    {
      "step": 0,
      "windowId": null,
      "image": "./assets/stage-0.webp",
      "probHpvPositive": 0.9982323050498962,
      "probHpvNegative": 0.0017676949501037598
    },
    {
      "step": 1,
      "windowId": "r0_c1",
      "image": "./assets/stage-1.webp",
      "probHpvPositive": 0.9952875375747681,
      "probHpvNegative": 0.004712462425231934
    },
    {
      "step": 2,
      "windowId": "r2_c0",
      "image": "./assets/stage-2.webp",
      "probHpvPositive": 0.9861677289009094,
      "probHpvNegative": 0.013832271099090576
    },
    {
      "step": 3,
      "windowId": "r2_c2",
      "image": "./assets/stage-3.webp",
      "probHpvPositive": 0.8644832372665405,
      "probHpvNegative": 0.13551676273345947
    },
    {
      "step": 4,
      "windowId": "r0_c2",
      "image": "./assets/stage-4.webp",
      "probHpvPositive": 0.5453658699989319,
      "probHpvNegative": 0.4546341300010681
    },
    {
      "step": 5,
      "windowId": "r1_c1",
      "image": "./assets/stage-5.webp",
      "probHpvPositive": 0.3351730704307556,
      "probHpvNegative": 0.6648269295692444
    },
    {
      "step": 6,
      "windowId": "r1_c0",
      "image": "./assets/stage-6.webp",
      "probHpvPositive": 0.06939241290092468,
      "probHpvNegative": 0.9306075870990753
    },
    {
      "step": 7,
      "windowId": "r2_c1",
      "image": "./assets/stage-7.webp",
      "probHpvPositive": 0.0453057587146759,
      "probHpvNegative": 0.9546942412853241
    }
  ],
  "dataSources": [
    "paper_example/showcase_smoothed28/classifier_eval.json",
    "paper_example/showcase_smoothed28/selection_progressive_edit_manifest.json",
    "paper_example/showcase_smoothed28/14_progressive_stage_prediction_trajectory.csv",
    "paper_outputs/editing_setup_panels/coad_normal_tumor/normal_to_tumor__TCGA-AZ-6599_gx31_gy26/panel_manifest.json"
  ]
};
