from cip_python._lazy import attach

attach(__name__, {
    ".data_operator": ["DataOperatorInterface"],
    ".uniform_affine_2D_transform_DO": [
        "UniformAffineTransform2DDataOperator",
    ],
    ".gaussian_noise_DO": ["GaussianNoiseDataOperator"],
    ".uniform_similarity_3D_transform_with_coords_DO": [
        "UniformSimilarity3DTransformWithCoordsDataOperator",
    ],
    ".rotation_DO": ["RotationDataOperator"],
    ".transpose_2d_DO": ["Transpose2DDataOperator"],
    ".flipping_DO": ["FlippingDataOperator"],
    ".shifting_3D_DO": ["Shifting3DDataOperator"],
    ".shifting_2D_DO": ["Shifting2DDataOperator"],
    ".shear_DO": ["ShearDataOperator"],
    ".invert_intensities_DO": ["InvertIntensitiesDataOperator"],
    ".elastic_2D_transform_DO": ["Elastic2DTransformDataOperator"],
    ".perspective_skew_2D_transform_DO": [
        "PerspectiveSkew2DTransformDataOperator",
    ],
})
