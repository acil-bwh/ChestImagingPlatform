#!/usr/bin/env python3
"""Affine and non-rigid registration between two CT volumes using ANTS."""
import os
import time

from cip_python.utils.tool_runner import run_tool

#TODO:
#Give an option to resample outputs
#Give an option to compute a quality control image
#allow for other similarity measures than MI
#store similarity value


class ANTSRegistration:

    def transform_data(self, reference_im, moving_im, transforms_list, output):
        """Resample the moving image in the space of the reference image

        Parameters
        ----------
        reference_im : str
            Reference image file name

        moving_im : str
            Moving image file name

        transforms_list : list of str
            Names of the transform files. Like in antsApplyTransforms, the last
            one is applied first. Use "[file,1]" for the inverse of an affine
            transform.

        output : str
            File name of the resampled image
        """
        transforms = [arg for tt in transforms_list for arg in ("-t", tt)]
        run_tool("antsApplyTransforms -d 3 -i {moving} -r {reference} "
                 "-n linear -o {output} {*transforms}",
                 moving=moving_im, reference=reference_im, output=output,
                 transforms=transforms)

    def register_images(self, fixed_cid, moving_cid, sigma, rate, tmp_dir,
                        data_dir, rigid=True, affine=True, elastic=True,
                        delete_cache=False, use_lung_mask=True,
                        use_body_mask=True, body_th=0, fast=True,
                        resampled_out=True, generate_tfm=True,
                        pec_registration=False):
        # Set up input, output and temp volumes
        fixed = os.path.join(data_dir,fixed_cid + ".nhdr")
        moving = os.path.join(data_dir,moving_cid + ".nhdr")
        fixed_tmp = os.path.join(tmp_dir,fixed_cid + ".nhdr")
        moving_tmp = os.path.join(tmp_dir,moving_cid + ".nhdr")
        moving_deformed = os.path.join(data_dir,moving_cid + "_to_" + fixed_cid + ".nhdr")
        fixed_deformed = os.path.join(data_dir,fixed_cid + "_to_"+ moving_cid + ".nhdr")
        moving_deformed_tmp = os.path.join(tmp_dir,moving_cid + "_to_" + fixed_cid + ".nhdr")
        fixed_deformed_tmp = os.path.join(tmp_dir,fixed_cid + "_to_"+ moving_cid + ".nhdr")

        deformation_prefix = os.path.join(data_dir,moving_cid + "_to_" + fixed_cid + "_tfm_")
        affine_tfm = deformation_prefix + "0GenericAffine.mat"
        affine_output_tfm = deformation_prefix + "0GenericAffine.tfm"
        affine_output_xml = deformation_prefix + "0GenericAffine.xml"
        elastic_tfm = deformation_prefix + "1Warp.nii.gz"
        elastic_inv_tfm = deformation_prefix + "1InverseWarp.nii.gz"

        fixed_mask = os.path.join(data_dir,fixed_cid + "_partialLungLabelMap.nhdr")
        moving_mask = os.path.join(data_dir,moving_cid + "_partialLungLabelMap.nhdr")
        fixed_mask_tmp = os.path.join(tmp_dir,fixed_cid + "_partialLungLabelMap.nhdr")
        moving_mask_tmp = os.path.join(tmp_dir,moving_cid + "_partialLungLabelMap.nhdr")

        fixed_body_mask_tmp = os.path.join(tmp_dir,fixed_cid + "_bodyMask.nhdr")
        moving_body_mask_tmp = os.path.join(tmp_dir,moving_cid + "_bodyMask.nhdr")

        if pec_registration == True:
            fixed = os.path.join(data_dir,fixed_cid + "_pecSlice.nrrd")
            moving = os.path.join(data_dir,moving_cid + "_pecSlice.nrrd")
            fixed_tmp = os.path.join(tmp_dir,fixed_cid + "_pecSlice.nrrd")
            moving_tmp = os.path.join(tmp_dir,moving_cid + "_pecSlice.nrrd")
            moving_deformed = os.path.join(data_dir,moving_cid + "_to_" + fixed_cid + "_pecSlice.nrrd")
            fixed_deformed = os.path.join(data_dir,fixed_cid + "_to_"+ moving_cid + "_pecSlice.nrrd")
            moving_deformed_tmp = os.path.join(tmp_dir,moving_cid + "_to_" + fixed_cid + "_pecSlice.nrrd")
            fixed_deformed_tmp = os.path.join(tmp_dir,fixed_cid + "_to_"+ moving_cid + "_pecSlice.nrrd")
            affine_output_tfm = deformation_prefix + "0GenericAffine_pec.tfm"
            affine_output_xml = deformation_prefix + "0GenericAffine_pec.xml"

            fixed_body_mask_tmp = os.path.join(tmp_dir,fixed_cid + "_partialLungLabelMap_pecSlice.nrrd")
            moving_body_mask_tmp = os.path.join(tmp_dir,moving_cid + "_partialLungLabelMap_pecSlice.nrrd")

            fixed_mask = os.path.join(data_dir,fixed_cid + "_partialLungLabelMap_pecSlice.nrrd")
            moving_mask = os.path.join(data_dir,moving_cid + "_partialLungLabelMap_pecSlice.nrrd")
            fixed_mask_tmp = os.path.join(tmp_dir,fixed_cid + "_partialLungLabelMap_pecSlice.nrrd")
            moving_mask_tmp = os.path.join(tmp_dir,moving_cid + "_partialLungLabelMap_pecSlice.nrrd")

        #Conditions input images: Gaussian blurring to account for SHARP kernel
        #Compute tissue compartment volume (silly linear mapping)
        for im in [fixed, moving]:
            out = os.path.join(tmp_dir, os.path.basename(im))
            run_tool("unu resample -i {im} -s x1 x1 = -k dgauss:{sigma:f},3 | "
                     "unu resample -s x{r:f} x{r:f} x{r:f} -k tent | "
                     "unu 2op + - 1000 | unu 2op / - 1055 -t float -o {out}",
                     echo=True, im=im, sigma=sigma, r=rate, out=out)

        #Extract lung mask region and dilate result
        if use_lung_mask:
            for im, distance in ((fixed_mask, 10), (moving_mask, 20)):
                out = os.path.join(tmp_dir, os.path.basename(im))
                run_tool("unu 3op in_op 1 {im} 10000 | "
                         "unu resample -s x{r:f} x{r:f} x{r:f} -k cheap -o {out}",
                         echo=True, im=im, r=rate, out=out)
                run_tool("pxdistancetransform -m Maurer -in {out} -out {out}",
                         echo=True, out=out)
                run_tool("unu 2op lt {out} {distance:d} -o {out}",
                         echo=True, out=out, distance=distance)

        if use_body_mask:
            for in_im, out_im in ((fixed_tmp, fixed_body_mask_tmp),
                                  (moving_tmp, moving_body_mask_tmp)):
                run_tool("unu 2op gt {im} {th:f} -t short -o {out}",
                         echo=True, im=in_im, th=(body_th - 1000) / 1055,
                         out=out_im)

        #If pecs, extract pec portion and dilate result, no need to now.

        #Perform Affine registration
        if fast:
            percentage = 0.1
            its = "100x20x0,1e-6,5"
        else:
            percentage = 0.3
            its = "100x50x20,1e-6,5"

        command = ("antsRegistration -d {dimension} -r [{f},{m},0] "
                   "-m mattes[{f},{m},1,32,regular,{percentage:f}] "
                   "-t translation[0.1] -c [{its},1.e-8,20] "
                   "-s 4x2x1vox -f 8x4x2")
        if affine:
            command += (" -m mattes[{f},{m},1,32,regular,{percentage:f}] "
                        "-t affine[0.1] -c [{its},1.e-8,20] "
                        "-s 4x2x1vox -f 8x4x2 -u 1 -z 1")
        if use_body_mask:
            command += " -x [{f_mask},{m_mask}]"
        command += " -o [{prefix}]"
        dimension = 2 if pec_registration else 3
        run_tool(command, echo=True, dimension=dimension, f=fixed_tmp,
                 m=moving_tmp, percentage=percentage, its=its,
                 f_mask=fixed_body_mask_tmp, m_mask=moving_body_mask_tmp,
                 prefix=deformation_prefix)

        #transform to tfm according to cip naming conventions and generate xml file
        if generate_tfm:
            run_tool("ConvertTransformFile {dimension} {mat} {tfm}",
                     dimension=dimension, mat=affine_tfm, tfm=affine_output_tfm)
            self._write_xml(fixed_cid, moving_cid, affine_output_xml)

        if elastic:
            #Perform Diffeomorphic registration
            if fast:
                syn = "100x20x0,1e-5,5"
            else:
                syn = "100x50x40,1e-6,5"

            command = ("antsRegistration -d 3 -r {affine} "
                       "-m cc[{f},{m},0.5,2] -t SyN[.20,3,0] -c [{syn}] "
                       "-s 8x4x2vox -f 8x4x2 -z 1 "
                       "-o [{prefix},{out},{out_inv}]")
            if use_lung_mask:
                command += " -x [{f_mask},{m_mask}]"
            run_tool(command, echo=True, affine=affine_tfm, f=fixed_tmp,
                     m=moving_tmp, syn=syn, prefix=deformation_prefix,
                     out=moving_deformed_tmp, out_inv=fixed_deformed_tmp,
                     f_mask=fixed_mask_tmp, m_mask=moving_mask_tmp)

        #Apply composite transform (if necessary)
        # The previous command already outputs the transformed images composed with both
        # transformations for the tmp images used in the registration. Here we deformed the original ones
        if resampled_out:
            forward = [affine_tfm]
            inverse = ["[" + affine_tfm + ",1]"]
            if elastic:
                forward = [elastic_tfm] + forward
                inverse = inverse + [elastic_inv_tfm]
            self.transform_data(fixed, moving, forward, moving_deformed_tmp)
            self.transform_data(moving, fixed, inverse, fixed_deformed_tmp)

            # Do nrrd gzip compression and type casting for the output images
            for im_in, im_out in ((fixed_deformed_tmp, fixed_deformed),
                                  (moving_deformed_tmp, moving_deformed)):
                run_tool("unu convert -i {im} -t short | "
                         "unu save -f nrrd -e gzip -o {out}",
                         im=im_in, out=im_out)

        if delete_cache:
            print("Cleaning temporary directory...")
            for im in (fixed_tmp, moving_tmp, fixed_mask_tmp, moving_mask_tmp,
                       fixed_body_mask_tmp, moving_body_mask_tmp,
                       fixed_deformed_tmp, moving_deformed_tmp):
                # A detached header (.nhdr) has its data in a second file
                root = os.path.splitext(im)[0]
                for name in (im, root + ".raw", root + ".raw.gz"):
                    if os.path.exists(name):
                        os.remove(name)

    @staticmethod
    def _write_xml(fixed_cid, moving_cid, file_name):
        """Write the description of the registration"""
        from lxml import etree

        registration = etree.Element(
            'Registration', Registration_ID="Registration%d_%s_to_%s" %
            (time.time(), moving_cid, fixed_cid))
        for name, text in (
                ('transformation', 'GenericAffinee'),
                ('movingID', moving_cid),
                ('fixedID', fixed_cid),
                ('SimilarityMeasure', "Mattes mutual information"),
                ('similarityValue', 'NA')):
            etree.SubElement(registration, name).text = text

        with open(file_name, 'wb') as f:
            f.write(b'<?xml version="1.0" encoding="UTF-8" ?>')
            f.write(b'<!DOCTYPE root SYSTEM "RegistrationOutput_v1.dtd">')
            etree.ElementTree(registration).write(f, pretty_print=True)


if __name__ == "__main__":
    from optparse import OptionParser

    parser = OptionParser()

    parser.add_option("-f",dest="fixedCID",help="case ID for fixed image")
    parser.add_option("-m",dest="movingCID",help="case ID for moving image")
    parser.add_option("-s",dest="sigma",help="sigma for initial smoothing [default: %default]", type="float",default=1)
    parser.add_option("-r",dest="rate",help="initial upsampling/downsampling rate [default: %default]", type="float", default=0.5)
    parser.add_option("--tmpDir",dest="tmpDirectory",help="temporary directory" )
    parser.add_option("--dataDir", dest="dataDirectory",help="data directory for the case IDs")
    parser.add_option("-d",dest="delete_cache",help="delete cache in temp directory [default: %default]", action="store_true")
    parser.add_option("-a",dest="affine",help="run affine", action="store_true")
    parser.add_option("-e",dest="elastic",help="run elastic", action="store_true")
    parser.add_option("-b",dest="use_body_mask",help="compute body mask for affine registration step", action="store_true")
    parser.add_option("-l",dest="use_lung_mask",help="employs lung mask for elastic registration step", action="store_true")
    parser.add_option("--bTh", dest="body_th", help="body intesity threshold [default: %default]", type="float", default=0)
    parser.add_option("--fast", dest="fast", help="fast (less accurate) registration", action="store_true")
    parser.add_option("--resampledOut", dest="resampled_out", help="produce resample outputs into the fixed and moving image space", action="store_true")
    parser.add_option("--generate_tfm", dest="generate_tfm", help="generate .tfm transformation file and corresponding xml file", action="store_true")


    (options, args) = parser.parse_args()

    ANTSRegistration().register_images(
        options.fixedCID, options.movingCID, options.sigma, options.rate,
        options.tmpDirectory, options.dataDirectory, affine=options.affine,
        elastic=options.elastic, delete_cache=options.delete_cache,
        use_lung_mask=options.use_lung_mask,
        use_body_mask=options.use_body_mask, body_th=options.body_th,
        fast=options.fast, resampled_out=options.resampled_out,
        generate_tfm=options.generate_tfm)
