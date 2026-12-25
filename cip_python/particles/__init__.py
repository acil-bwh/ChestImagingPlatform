from cip_python._lazy import attach

attach(__name__, {
    ".airway_particles": ["AirwayParticles"],
    ".chest_particles": ["ChestParticles"],
    ".diaphragm_particles": ["DiaphragmParticles"],
    ".feature_strength_map": ["FeatureStrengthMap"],
    ".fissure_particles": ["FissureParticles"],
    ".multires_airway_particles": ["MultiResAirwayParticles"],
    ".multires_vessel_particles": ["MultiResVesselParticles"],
    ".particle_metrics": ["ParticleMetrics"],
    ".vessel_particles": ["VesselParticles"],
    # Names of other packages that were also available here
    "cip_python.input_output.image_reader_writer": ["ImageReaderWriter"],
    "cip_python.utils.read_nrrds_write_vtk": ["ReadNRRDsWriteVTK"],
})
