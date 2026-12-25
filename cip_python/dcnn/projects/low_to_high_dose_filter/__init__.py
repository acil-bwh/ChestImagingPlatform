from cip_python._lazy import attach

attach(__name__, {
    ".low_to_high_dose_engine": ["LowDoseToHighDoseEngine"],
    ".low_to_high_dose_filter_dcnn": ["LowToHighDoseFilterDCNN"],
    ".networks.low_to_high_dose_metrics_manager": [
        "LowToHighDoseMetricsManager",
    ],
    ".networks.low_to_high_dose_network": ["LowToHighDoseNetwork"],
})
