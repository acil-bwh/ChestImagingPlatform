import os
from lxml import etree
import nrrd
import numpy as np
from scipy import ndimage
from ..utils import find_tool, run_tool, ToolError

def compute_image_gradient(input_filename, output_filename):
    """
    compute the gradient of an image using unu tools
    """

    print("computing image gradient with image "+input_filename+"\n")
    run_tool("unu join -i {image} {image} -a 2 | "
             "unu crop -min 0 0 0 -max M M 0 | "
             "unu axinfo -a 0 1 2 -sp 1 -k domain | "
             "unu resample -k dg:0.7,3 -s x1 x1 x1 -i - | "
             "vprobe -i - -k scalar -q gmag -o {out}", echo=True,
             image=input_filename, out=output_filename)


def blur_image(input_filename, sigma, output_filename):
    """
    blur an image using a soecific sigma
    """ 
            

    image, info = nrrd.read(input_filename)
    sizes = ["x1"]*(3 if info['dimension'] == 3 else 2)
    run_tool("unu resample -s {*sizes} -k gauss:{sigma},{sigma} -i {image} "
             "-o {out}", echo=True, sizes=sizes, sigma=sigma,
             image=input_filename, out=output_filename)


def compute_edge_mask(input_mask_name, output_mask_name):
    """
    generates a mask that only takes into account the edge of the existing mask 
    with some dilation
    """


    mask_data, options = nrrd.read(input_mask_name)

    #make the number of iterations proportional to the size of the pecs
    
    dilated_mask = np.array(ndimage.binary_dilation(mask_data, iterations = 10)).astype(int) 
    erdoded_mask = np.array(ndimage.binary_erosion(mask_data, iterations = 5)).astype(int) 
    
    final_array = np.zeros_like(mask_data)
    final_array = np.bitwise_and(dilated_mask, -erdoded_mask+1)
    nrrd.write(output_mask_name,final_array)

def compute_simple_mask(input_mask_name, output_mask_name):
    """
    generates a mask with some dilation of the input mask
    """

    mask_data, options = nrrd.read(input_mask_name)
    print(" reading mask name "+input_mask_name)
    #mask_data = np.array(ndimage.binary_dilation(mask_data, iterations = 10)).astype(np.int) 
    nrrd.write(output_mask_name,mask_data)

def compute_image_similarity(fixed_image, registered_moving_image, image_feature, similarity, mask_label_value, the_smoothing_param, registered_mask = None):
    """
    Compute the similarity value between the fixed and the registered moving image given 
    a specific image feature and a similarity measure. Assume a mask that covers only the region of
    interest (with no dilation).
    """
    
    possible_similarities = ["nc", "mi", "msqr", "gd", "nmi"]
    possible_features = ["intensity", "gradient", "intensity_around_edge", "gradient_around_edge", "smoothed_gradient_around_edge"]
    try:
        possible_similarities.index(similarity)        
    except ValueError:
        print("unknown similarity")        

    """
    prepare the input images depending on image feature
    """
    try:
        possible_similarities.index(similarity)        
    except ValueError:
        print("unknown similarity, should be one of :") 
        print(possible_similarities)
    try:
        possible_features.index(image_feature)        
    except ValueError:
        print("unknown feature")   
    print("pec label to check "+str(mask_label_value))          

    fixed_id = "_".join(fixed_image.split("/")[-1].split("_")[0:5])
    moving_id = "_".join(registered_moving_image.split("/")[-1].split("_")[0:5]) 
    similarity_file = moving_id+"_tmp.xml"         
    mask_for_similarity = moving_id+"_temp_similarity_mask.nrrd"
    
    mask_data, mas_info = nrrd.read(registered_mask)
    mask_data[mask_data == mask_label_value] = 1

    mask_data[mask_data > 1] = 0
    #mask_data2 = np.zeros_like(mask_data)       
    nrrd.write(mask_for_similarity, mask_data)

    if image_feature == "intensity":
        print("Computing similarity based on intensities");
        moving_image_forsimilarity = registered_moving_image
        fixed_image_forsimilarity = fixed_image
        if (the_smoothing_param > 0):
            fixed_image_forsimilarity = moving_id+"_fixed_image_blurred.nrrd"
            moving_image_forsimilarity = moving_id+"_moving_image_blurred.nrrd"
            blur_image(fixed_image, the_smoothing_param, fixed_image_forsimilarity)
            blur_image(registered_moving_image, the_smoothing_param, moving_image_forsimilarity) 
        compute_simple_mask(mask_for_similarity, mask_for_similarity)

    elif image_feature == "gradient":
        print("Computing similarity based on gradient");
        fixed_image_forsimilarity = moving_id+"_fixed_image_gradient.nrrd"
        moving_image_forsimilarity = moving_id+"_moving_image_gradient.nrrd"
        compute_image_gradient(fixed_image, fixed_image_forsimilarity)
        compute_image_gradient(registered_moving_image, moving_image_forsimilarity)
    elif image_feature == "intensity_around_edge":
        print("Computing similarity based on intensities around the edge of the pec");
        try:
            len(registered_mask)        
        except ValueError:
            print("mask cannot be None")
        moving_image_forsimilarity = registered_moving_image
        fixed_image_forsimilarity = fixed_image
        if (the_smoothing_param > 0):
            fixed_image_forsimilarity = moving_id+"_fixed_image_blurred.nrrd"
            moving_image_forsimilarity = moving_id+"_moving_image_blurred.nrrd"
            blur_image(fixed_image, the_smoothing_param, fixed_image_forsimilarity)
            blur_image(registered_moving_image, the_smoothing_param, moving_image_forsimilarity) 
               
        compute_edge_mask(mask_for_similarity, mask_for_similarity)        
    elif image_feature == "gradient_around_edge":
        print("Computing similarity based on gradient around the edge of the pec");
        try:
            len(registered_mask)        
        except ValueError:
            print("mask cannot be None")
        fixed_image_forsimilarity = moving_id+"_fixed_image_gradient.nrrd"
        moving_image_forsimilarity = moving_id+"_moving_image_gradient.nrrd"
        
        compute_image_gradient(fixed_image, fixed_image_forsimilarity)
        compute_image_gradient(registered_moving_image, moving_image_forsimilarity)
        
        
        compute_edge_mask(mask_for_similarity, mask_for_similarity)       
    elif image_feature == "smoothed_gradient_around_edge":
        print("Computing similarity based on blurred gradient around the edge of the pec");
        try:
            len(registered_mask)        
        except ValueError:
            print("mask cannot be None")
        fixed_image_forsimilarity = moving_id+"_fixed_image_gradient.nrrd"
        moving_image_forsimilarity = moving_id+"_moving_image_gradient.nrrd"
                
        blur_image(fixed_image, the_smoothing_param, fixed_image_forsimilarity)
        blur_image(registered_moving_image, the_smoothing_param, moving_image_forsimilarity) 
        compute_image_gradient(fixed_image, fixed_image_forsimilarity)
        compute_image_gradient(registered_moving_image, moving_image_forsimilarity)   
        blur_image(fixed_image_forsimilarity, the_smoothing_param, fixed_image_forsimilarity)
        blur_image(moving_image_forsimilarity, the_smoothing_param, moving_image_forsimilarity)

        mask_for_similarity = moving_id+"_temp_similarity_mask.nrrd"
        compute_edge_mask(mask_for_similarity, mask_for_similarity)        
                                                
    options = []
    if(registered_mask is not None):
        options = ["--fixedLabelMapFileName", mask_for_similarity]

    # A result of a previous execution must not be used if the tool fails
    if os.path.exists(similarity_file):
        os.remove(similarity_file)

    find_tool("GetTransformationSimilarityMetric2D")
    try:
        run_tool("GetTransformationSimilarityMetric2D "
                 "--fixedCTFileName {fixed} --movingCTFileName {moving} "
                 "--outputXMLFile {out} --SimilarityMetric {similarity} "
                 "{*options}", echo=True, fixed=fixed_image_forsimilarity,
                 moving=moving_image_forsimilarity, out=similarity_file,
                 similarity=similarity, options=options)
    except ToolError as error:
        print(error)

    try:
        tree = etree.parse(similarity_file)
        similarity_val = float(tree.find('SimilarityValue').text)
    except IOError:
        print("similarity file not computed")
        similarity_val = 0
        
    return similarity_val