from cip_python._lazy import attach

attach(__name__, {
    ".cip_workflow": ["CipWorkflow"],
    ".lung_lobe_segmentation_workflow": ["LungLobeSegmentationWorkflow"],
    ".parenchyma_phenotype_workflow": ["ParenchymaPhenotypesWorkflow"],
    ".vessel_particles_mask_workflow": ["VesselParticlesMaskWorkflow"],
})
